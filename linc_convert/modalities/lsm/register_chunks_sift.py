"""Register consecutive chunks with SIFT (translation in z and y), auto-chosen pairs.

Writes, per channel, the same YAML as ``register_chunks`` (``weighted_average`` with
``y_offset``, ``dz`` and ``mean_quality``, plus the per-pair results) so that
``stitch_chunks`` reads it unchanged. x is never registered.

The pairs (chunk k, chunk k + 1) are not chosen by hand: every chunk is scanned for
tissue (as for the CIDRE reference tiles and ``register_channels``) and the pairs
where both chunks have the most tissue are used, spread over the tissue-rich middle.

For a pair, the channel's chunks are cut to the ``splitCrop`` and flipped as the
stitch does, then to the ``stitchingCrop`` in y and trimmed in z. "Slabs" (z-y max
projections over a few x planes, spread along x) are made, and the overlap windows
(``overlap * overlap_factor`` rows at the end of chunk k and the start of chunk k + 1)
are compared with SIFT keypoints + RANSAC (translation only). The matches of the fit
slabs (every other slab) are pooled; the held-out slabs score the result with the NCC
of difference-of-Gaussian images.

Convention (full-resolution pixels, split + flipped chunk frames): a feature at
``(z, y)`` in chunk k + 1 is at ``(z + dz, y + y_offset)`` in chunk k.

Usage::

    linc-convert lsm register_chunks_sift <slice dir> --yaml_path meta.yaml \
        --slice_number 36 --channels 594 --channels 660 --channels 488 \
        --channels 561 --overlap_cam1 300 --overlap_cam2 324 \
        --x_min 7100 --x_max 42300 --out "registration/slice036_{channel}.yaml"
"""

import os
from pathlib import Path
from typing import Any, List, Optional

import cyclopts
import numpy as np
import yaml
from scipy import ndimage as ndi
from skimage.feature import match_template  # pylint: disable=no-name-in-module

from linc_convert.modalities.lsm.cli import lsm
from linc_convert.modalities.lsm.register_channels import (
    _camera_of,
    _chunks_by_number,
    _region,
    load_slabs,
    slab_x_planes,
    tissue_fractions,
)
from linc_convert.modalities.lsm.stitching_utils.io import (
    bright_z_crop,
    open_tile_array,
    write_yaml,
)
from linc_convert.modalities.lsm.stitching_utils.scan_metadata import get_crop
from linc_convert.modalities.lsm.stitching_utils.sift_registration import (
    RegistrationFailed,
    dog_image,
    ncc,
    sift_register,
)
from linc_convert.modalities.lsm.stitching_utils.tile_selection import (
    choose_reference_tiles,
)


def overlap_windows(
    a: np.ndarray, b: np.ndarray, width: int, orientation: str
) -> tuple[np.ndarray, np.ndarray, float]:
    """Cut the overlap windows of two consecutive chunk images.

    Parameters
    ----------
    a, b : numpy.ndarray
        z-y images of chunk k and chunk k + 1 (same size).
    width : int
        Window width in y.
    orientation : {"fwd", "rev"}
        ``fwd``: the end of chunk k overlaps the start of chunk k + 1; ``rev``: the
        start of chunk k overlaps the end of chunk k + 1.

    Returns
    -------
    window_a, window_b : numpy.ndarray
        The windows.
    shift : float
        y position of ``window_a`` minus that of ``window_b`` in their chunks; the
        window translation plus this is the translation of chunk k + 1 into chunk k.
    """
    h = a.shape[1]
    if orientation == "fwd":
        return a[:, h - width :], b[:, :width], float(h - width)
    return a[:, :width], b[:, h - width :], -float(h - width)


def sift_pair(
    a_slabs: list[np.ndarray],
    b_slabs: list[np.ndarray],
    width: int,
    orientation: str,
    epsilon: float,
    iterations: int,
    min_inliers: int,
    y_bounds: Optional[tuple[float, float]] = None,
) -> tuple[Optional[np.ndarray], dict[str, Any]]:
    """Find the translation ``t`` with ``p_A = p_B + t`` (z, y) from SIFT matches.

    Parameters
    ----------
    a_slabs, b_slabs : list of numpy.ndarray
        z-y slabs of chunk k and k + 1 (the slabs used for fitting).
    width : int
        Overlap window width in y.
    orientation : {"fwd", "rev"}
        See ``overlap_windows``.
    epsilon : float
        RANSAC inlier distance in pixels (at most 3 is used).
    iterations : int
        RANSAC iterations.
    min_inliers : int
        Fewest inliers accepted.
    y_bounds : tuple of float, optional
        Allowed range of the chunk's y offset (the returned ``t[1]``); matches that
        imply another offset are dropped.

    Returns
    -------
    t : numpy.ndarray or None
        ``(dz, dy)`` in pixels of the slabs; None if SIFT found no consensus.
    info : dict
        ``orientation``, ``matches``, ``inliers`` and ``rms_px``.
    """
    wins = [overlap_windows(a, b, width, orientation) for a, b in zip(a_slabs, b_slabs)]
    shift = wins[0][2]
    bounds = None
    if y_bounds is not None:
        bounds = ((-np.inf, y_bounds[0] - shift), (np.inf, y_bounds[1] - shift))
    try:
        _, t, info = sift_register(
            [w[0] for w in wins], [w[1] for w in wins], "translation", epsilon,
            iterations, min_inliers, 3.0, translation_bounds=bounds,
        )  # fmt: skip
    except RegistrationFailed as err:
        return None, {"orientation": orientation, "matches": 0, "inliers": 0,
                      "reason": str(err)}  # fmt: skip
    t = np.asarray(t, dtype=float) + np.array([0.0, shift])
    return t, {"orientation": orientation, **info}


def _prep_ncc(img: np.ndarray) -> np.ndarray:
    """Log, difference-of-Gaussians high-pass (sigma 8) and unit variance."""
    a = np.log1p(np.maximum(img, 0).astype(np.float32))
    a = a - ndi.gaussian_filter(a, 8)
    return ndi.gaussian_filter(a, 1.0) / (a.std() + 1e-6)


def ncc_pair(
    a_slabs: list[np.ndarray],
    b_slabs: list[np.ndarray],
    width: int,
    orientation: str,
    template: int,
    dz_max: int,
    y_bounds: Optional[tuple[float, float]] = None,
    peak_ratio: float = 1.25,
    exclude: int = 4,
) -> tuple[Optional[np.ndarray], dict[str, Any]]:
    """Find the translation ``t`` with ``p_A = p_B + t`` (z, y) by cross-correlation.

    A strip of chunk k + 1 (``template`` columns at its start for ``fwd``, at its end
    for ``rev``) is slid over the window of chunk k with a normalised
    cross-correlation of high-passed images. The correlation maps of all slabs are
    averaged, the best peak inside ``y_bounds`` is taken (with a parabola for the
    sub-pixel position) and accepted if most slabs peak at the same place and it
    clearly beats the next best peak.

    Parameters
    ----------
    a_slabs, b_slabs : list of numpy.ndarray
        z-y slabs of chunk k and k + 1.
    width : int
        Overlap window width in y.
    orientation : {"fwd", "rev"}
        See ``overlap_windows``.
    template : int
        Template width in y (pixels of the slabs); at most ``width``.
    dz_max : int
        Largest |dz| searched (pixels of the slabs).
    y_bounds : tuple of float, optional
        Allowed range of the chunk's y offset (the returned ``t[1]``).
    peak_ratio : float, default=1.25
        The peak must be at least this many times higher than the next best peak.
    exclude : int, default=4
        Pixels around the peak (z and y) that do not count as a next best peak.

    Returns
    -------
    t : numpy.ndarray or None
        ``(dz, dy)`` in pixels of the slabs; None if there is no clear peak.
    info : dict
        ``orientation``, ``matches`` (slabs), ``inliers`` (slabs that peak at the
        same place), ``rms_px`` (their spread in y), ``ncc`` (peak of the mean map).
    """
    fail = {"orientation": orientation, "matches": 0, "inliers": 0}
    nz = a_slabs[0].shape[0]
    dzm = int(max(1, min(dz_max, (nz - 24) // 2)))
    tw = int(max(8, min(template, width)))
    maps, shift, tcol = [], 0.0, 0
    for a, b in zip(a_slabs, b_slabs):
        wa, wb, shift = overlap_windows(_prep_ncc(a), _prep_ncc(b), width, orientation)
        tcol = 0 if orientation == "fwd" else width - tw
        maps.append(match_template(wa, wb[dzm : nz - dzm, tcol : tcol + tw]))
    ys = np.arange(maps[0].shape[1]) - tcol + shift
    ok = np.ones(ys.shape, bool)
    if y_bounds is not None:
        ok = (ys >= y_bounds[0]) & (ys <= y_bounds[1])
    if not ok.any():
        return None, {**fail, "reason": "no y offset inside the allowed range"}
    mean = np.mean(maps, axis=0)
    masked = np.where(ok[None, :], mean, -1.0)
    iz, iy = np.unravel_index(masked.argmax(), masked.shape)
    peak = float(masked[iz, iy])
    zz, yy = np.mgrid[: mean.shape[0], : mean.shape[1]]
    far = (np.abs(zz - iz) > exclude) | (np.abs(yy - iy) > exclude)
    other = float(np.where(far & ok[None, :], mean, -1.0).max())
    votes = []
    for r in maps:
        jz, jy = np.unravel_index(np.where(ok[None, :], r, -1.0).argmax(), r.shape)
        if abs(jz - iz) <= 3 and abs(jy - iy) <= 3:
            votes.append(float(jy))
    info = {
        "orientation": orientation,
        "matches": len(maps),
        "inliers": len(votes),
        "rms_px": float(np.std(votes)) if votes else float("nan"),
        "ncc": peak,
    }
    enough = len(votes) >= max(2, (len(maps) + 1) // 2)
    if not enough or peak < 0.15 or peak < peak_ratio * other:
        reason = (
            f"no clear peak (ncc {peak:.2f}, next best {other:.2f}, "
            f"{len(votes)}/{len(maps)} slabs agree)"
        )
        return None, {**info, "reason": reason}

    def vertex(m1: float, m0: float, p1: float) -> float:
        den = m1 - 2 * m0 + p1
        return 0.0 if den >= 0 else float(np.clip(0.5 * (m1 - p1) / den, -0.5, 0.5))

    dz_sub = dy_sub = 0.0
    if 0 < iz < mean.shape[0] - 1:
        dz_sub = vertex(mean[iz - 1, iy], mean[iz, iy], mean[iz + 1, iy])
    if 0 < iy < mean.shape[1] - 1:
        dy_sub = vertex(mean[iz, iy - 1], mean[iz, iy], mean[iz, iy + 1])
    t = np.array([iz + dz_sub - dzm, ys[iy] + dy_sub])
    return t, info


def score_translation(
    a_slabs: list[np.ndarray],
    b_slabs: list[np.ndarray],
    t: np.ndarray,
    margin: int = 8,
) -> float:
    """Score ``p_A = p_B + t`` by the NCC of DoG images over the overlap.

    Parameters
    ----------
    a_slabs, b_slabs : list of numpy.ndarray
        Held-out z-y slabs of chunk k and k + 1.
    t : numpy.ndarray
        ``(dz, dy)`` of chunk k + 1 in chunk k, in pixels.
    margin : int, default=8
        Pixels dropped at the border of the overlap.

    Returns
    -------
    float
        Mean NCC over the slabs (NaN if the overlap is too small).
    """
    vals = []
    for a, b in zip(a_slabs, b_slabs):
        da = dog_image(a)
        db = ndi.shift(dog_image(b), t, order=1, cval=np.nan)  # db(p) = dogB(p - t)
        h, w = a.shape
        z0 = int(np.ceil(max(t[0], 0))) + margin
        z1 = int(np.floor(h + min(t[0], 0))) - margin
        y0 = int(np.ceil(max(t[1], 0))) + margin
        y1 = int(np.floor(w + min(t[1], 0))) - margin
        if z1 - z0 < 20 or y1 - y0 < 20:
            vals.append(np.nan)
            continue
        a_, b_ = da[z0:z1, y0:y1], db[z0:z1, y0:y1]
        ok = np.isfinite(b_)
        vals.append(ncc(a_, b_, ok) if ok.sum() > 400 else np.nan)
    return float(np.nanmean(vals)) if np.any(np.isfinite(vals)) else float("nan")


def robust_average(
    values: list[float], weights: list[float], min_tol: float
) -> tuple[float, np.ndarray]:
    """Weighted mean after dropping values far from the median.

    Parameters
    ----------
    values, weights : list of float
        Values and their weights.
    min_tol : float
        Smallest distance from the median that is kept (pixels).

    Returns
    -------
    mean : float
        Weighted mean of the kept values.
    keep : numpy.ndarray
        Boolean mask of the kept values (within ``max(3 MAD, min_tol)``).
    """
    v, w = np.asarray(values, float), np.asarray(weights, float)
    med = np.median(v)
    tol = max(3 * 1.4826 * np.median(np.abs(v - med)), min_tol)
    keep = np.abs(v - med) <= tol
    return float(np.average(v[keep], weights=w[keep])), keep


def _auto_pairs(
    fractions: dict[int, float],
    count: int,
    min_tissue: float,
    edge_margin: int,
) -> list[int]:
    """Pick the first chunk of the pairs (k, k + 1) with the most tissue.

    A pair is as good as its worse chunk; the pairs are chosen as the CIDRE reference
    tiles are (``choose_reference_tiles``).

    Parameters
    ----------
    fractions : dict of int to float
        Tissue-row fraction of every chunk of the camera.
    count : int
        Number of pairs.
    min_tissue : float
        Minimum tissue-row fraction of both chunks of an eligible pair.
    edge_margin : int
        Eligible pairs skipped at each end of the tissue run.

    Returns
    -------
    list of int
        Sorted first chunk numbers.
    """
    pair_fraction = {
        k: min(f, fractions[k + 1]) for k, f in fractions.items() if k + 1 in fractions
    }
    if not pair_fraction:
        raise ValueError("the camera has fewer than two chunks")
    return choose_reference_tiles(pair_fraction, count, min_tissue, edge_margin)


register_chunks_sift = cyclopts.App(name="register_chunks_sift", help_format="markdown")
lsm.command(register_chunks_sift)


@register_chunks_sift.default
def register_chunks_sift(
    input_path: str,
    *,
    yaml_path: str,
    slice_number: int,
    channels: list[str],
    out: str,
    overlap_cam1: float,
    overlap_cam2: float,
    overlap_factor: float = 1.2,
    chunk_numbers: Optional[list[int]] = None,
    n_pairs: int = 5,
    all_pairs: bool = False,
    min_tissue_fraction: float = 0.85,
    edge_margin: int = 3,
    auto_scan_layer: int = 3,
    background_length: int = 200,
    zy_threshold_multiplier: float = 1.1,
    layer: int = 0,
    orientation: str = "auto",
    x_min: Optional[float] = None,
    x_max: Optional[float] = None,
    n_slabs: int = 64,
    slab_thickness: int = 16,
    z_trim_start: float = 15,
    z_trim_end: float = 15,
    epsilon: float = 3.0,
    iterations: int = 5000,
    min_inliers: int = 10,
    dz_sign: int = 1,
    y_tolerance: float = 1.0,
    remove_static: int = 0,
    y_extent: str = "stitchingCrop",
    pair_method: str = "sift",
    ncc_template: float = 200,
    ncc_dz_max: float = 100,
    ncc_n_slabs: int = 5,
    ncc_slab_thickness: int = 1024,
    ncc_peak_ratio: float = 1.25,
    ncc_peak_exclude: int = 4,
    debug_dir: Optional[str] = None,
    force: bool = False,
) -> None:
    """Register consecutive chunks of every channel with SIFT; one YAML per channel.

    Parameters
    ----------
    input_path : str
        Slice folder with the raw ``*.ome.zarr`` chunks of both cameras.
    yaml_path : str
        Scan metadata YAML.
    slice_number : int
        Physical slice number.
    channels : list of str
        Channels to register.
    out : str
        Output path containing ``{channel}``, e.g. ``reg/slice036_{channel}.yaml``.
    overlap_cam1, overlap_cam2 : float
        Estimated y overlap of consecutive chunks of each camera, in full-resolution
        pixels.
    overlap_factor : float, default=1.2
        The windows are ``overlap * overlap_factor`` rows wide.
    chunk_numbers : list of int, optional
        First chunk of each pair (k is registered with k + 1). If not given, the
        ``n_pairs`` pairs with the most tissue are used.
    all_pairs : bool, default=False
        Register every consecutive pair of chunks (no tissue selection) and write
        ``chunk_positions``, each chunk's own position, for
        ``stitch_chunks --per_chunk_registration``. A pair that fails, or whose held-out
        score is worse than the nominal one, gets the weighted average instead.
    n_pairs : int, default=5
        Pairs picked automatically (spread over the tissue-rich middle).
    min_tissue_fraction : float, default=0.85
        Minimum fraction of a chunk's rows in tissue (both chunks of a pair).
    edge_margin : int, default=3
        Eligible pairs skipped at each end of the tissue run.
    auto_scan_layer : int, default=3
        Pyramid level scanned for tissue.
    background_length : int, default=200
        Trailing x columns (full-resolution pixels) used for the noise floor.
    zy_threshold_multiplier : float, default=1.1
        Tissue signal threshold multiplier.
    layer : int, default=0
        Pyramid level of the registration (0 = full resolution).
    orientation : {"auto", "fwd", "rev"}, default="auto"
        ``fwd``: the end of chunk k overlaps the start of chunk k + 1. ``auto`` tries
        both and keeps the one with more inliers.
    x_min, x_max : float, optional
        x range of the slabs in full-resolution planes (``x_max`` exclusive); default
        the whole chunk.
    n_slabs : int, default=64
        Slabs along x; even ones are fit, odd ones held out.
    slab_thickness : int, default=16
        x planes (of ``layer``) max-projected into one slab.
    z_trim_start, z_trim_end : float, default=15
        z planes (full-resolution pixels) ignored at the start / end of each chunk
        (after the split crop and the flip).
    epsilon : float, default=3.0
        RANSAC inlier distance in pixels (at most 3 is used).
    iterations : int, default=5000
        RANSAC iterations.
    min_inliers : int, default=10
        Fewest inliers accepted for a pair.
    dz_sign : {1, -1}, default=1
        Sign ``dz`` is written with.
    y_tolerance : float, default=1.0
        Allowed deviation of a chunk's y offset from the nominal one (chunk height
        minus the overlap estimate), as a fraction of the overlap estimate; so the
        true overlap may be 0 to 2 x the estimate. Matches outside are dropped, which
        keeps static structure (the same pixel in every chunk) from winning. A
        negative orientation (``rev``) is allowed the mirrored range. 0 or less turns
        it off.
    y_extent : str, default="stitchingCrop"
        Lateral (y) range registered: the ``stitchingCrop`` (what ends up in the stitch)
        or the whole ``splitCrop`` width. The chunks overlap by their width minus the
        strip step, so the wider ``splitCrop`` has more overlap to match; the overlap
        estimates must be given for the range used.
    remove_static : int, default=0
        If > 0, a fixed pattern is estimated as the median (per pixel of the sensor,
        after undoing the brightest-z window offsets) of the slabs of this many chunks
        spread over the slice, and subtracted from every slab before SIFT. Use it when
        SIFT locks on structure that sits at the same pixel in every chunk (the y
        offset comes out near 0).
    pair_method : {"sift", "ncc"}, default="sift"
        How a pair is registered. ``ncc`` slides a strip of chunk k + 1 over chunk k
        with a normalised cross-correlation (``ncc_pair``); it works on a few thick
        slabs (``ncc_n_slabs`` of ``ncc_slab_thickness`` planes) instead of
        ``n_slabs`` of ``slab_thickness``, and does not use ``epsilon``,
        ``iterations`` or ``min_inliers``.
    ncc_template : float, default=200
        Width of the strip (full-resolution pixels), inside the true overlap.
    ncc_dz_max : float, default=100
        Largest |dz| searched (full-resolution pixels).
    ncc_n_slabs : int, default=5
        Slabs along x for ``pair_method="ncc"``.
    ncc_slab_thickness : int, default=1024
        x planes (full resolution) per slab for ``pair_method="ncc"``.
    ncc_peak_ratio : float, default=1.25
        ncc: the correlation peak must beat the next best peak by this factor.
        Lower it (e.g. 1.1) if pairs fail with most slabs agreeing.
    ncc_peak_exclude : int, default=4
        ncc: pixels around the peak (at the registration layer) that are not
        counted as a next best peak; raise it for a broad peak.
    debug_dir : str, optional
        Folder to write the overlap windows of failed pairs to (PNG, the first slab,
        both orientations), to look at what is being matched.
    force : bool, default=False
        Recompute files that already exist.

    Raises
    ------
    ValueError
        If ``out`` has no ``{channel}``, ``orientation`` or ``dz_sign`` is invalid,
        no pair has enough tissue, or a chunk is missing.
    RuntimeError
        If SIFT registers no pair of a channel.
    """
    if "{channel}" not in out:
        raise ValueError("out must contain {channel}")
    if orientation not in ("auto", "fwd", "rev"):
        raise ValueError(f"orientation must be auto, fwd or rev, got {orientation!r}")
    if dz_sign not in (1, -1):
        raise ValueError("dz_sign must be 1 or -1")
    if pair_method not in ("sift", "ncc"):
        raise ValueError(f"pair_method must be sift or ncc, got {pair_method!r}")
    channels = [str(c) for c in channels]
    with open(yaml_path) as fh:
        params = yaml.safe_load(fh)
    todo = [c for c in channels if force or not Path(out.format(channel=c)).exists()]
    for c in channels:
        if c not in todo:
            print(f"{out.format(channel=c)} already exists, skipping (force=True)")
    overlap = {1: overlap_cam1, 2: overlap_cam2}
    f = 2**layer

    for cam in (1, 2):
        cam_channels = [c for c in todo if _camera_of(params, c) == cam]
        if not cam_channels:
            continue
        chunks = _chunks_by_number(input_path, cam)
        report = os.path.join(
            os.path.dirname(out.format(channel=cam_channels[0])) or ".",
            f"slice{int(slice_number):03d}_chunk_pairs_camera{cam}.yaml",
        )
        if chunk_numbers:
            firsts = sorted(chunk_numbers)
        elif all_pairs:
            firsts = sorted(k for k in chunks if k + 1 in chunks)
        else:
            print(f"=== camera {cam}: scanning chunks for tissue ===")
            fractions = tissue_fractions(
                input_path, params, slice_number, cam_channels, auto_scan_layer,
                background_length, zy_threshold_multiplier,
            )  # fmt: skip
            firsts = _auto_pairs(fractions, n_pairs, min_tissue_fraction, edge_margin)
            os.makedirs(os.path.dirname(report) or ".", exist_ok=True)
            write_yaml(
                report,
                {
                    "first_chunks": firsts,
                    "min_tissue": min_tissue_fraction,
                    "edge_margin": edge_margin,
                    "tissue_fraction": {
                        int(k): round(v, 3) for k, v in fractions.items()
                    },
                },
            )
        print(f"=== camera {cam}: chunk pairs {[(k, k + 1) for k in firsts]} ===")
        missing = [k for k in firsts if k not in chunks or k + 1 not in chunks]
        if missing:
            raise ValueError(f"camera {cam} has no chunk k or k + 1 for k in {missing}")
        for channel in cam_channels:
            _register_channel(
                channel, cam, firsts, chunks, params, slice_number, overlap[cam],
                overlap_factor, layer, orientation, x_min, x_max, n_slabs,
                slab_thickness, z_trim_start, z_trim_end, epsilon, iterations,
                min_inliers, dz_sign, Path(out.format(channel=channel)), f,
                None if debug_dir is None else Path(debug_dir), y_tolerance,
                remove_static, y_extent, pair_method, ncc_template, ncc_dz_max,
                ncc_n_slabs, ncc_slab_thickness, ncc_peak_ratio, ncc_peak_exclude,
            )  # fmt: skip


def _chunk_positions(
    pairs: list[dict[str, Any]],
    firsts: List[int],
    y_mean: float,
    dz_mean: float,
    dz_sign: int,
) -> list[dict[str, Any]]:
    """Cumulative (y, dz) of every chunk from its own pair, else the average.

    Parameters
    ----------
    pairs : list of dict
        Pair results (``status``, ``y_offset``, ``dz``, scores).
    firsts : list of int
        First chunk of each consecutive pair.
    y_mean, dz_mean : float
        Weighted averages (``dz_mean`` as written), used for pairs not trusted.
    dz_sign : int
        Sign applied to ``dz`` when it is written.

    Returns
    -------
    list of dict
        ``{"chunk", "y", "dz", "own"}`` for chunks ``firsts[0]`` to
        ``firsts[-1] + 1``; ``own`` is False where the average was used.
    """
    by_first = {p["chunk_a"]: p for p in pairs}
    y, z = 0.0, 0.0
    out = [{"chunk": int(firsts[0]), "y": 0.0, "dz": 0.0, "own": True}]
    for k in firsts:
        p = by_first[k]
        own = (
            p["status"] == "OK"
            and p["y_offset"] > 0
            and p["heldout_ncc"] >= p["nominal_ncc"]
        )
        y += p["y_offset"] if own else y_mean
        z += dz_sign * p["dz"] if own else dz_mean
        out.append({"chunk": int(k + 1), "y": float(y), "dz": float(z), "own": own})
    n_avg = sum(not e["own"] for e in out[1:])
    print(
        f"  per-chunk positions: {len(out) - 1 - n_avg} own, {n_avg} from the average"
    )
    return out


def _z_start(
    path: str, cam: int, channel: str, slice_number: int, params: dict, layer: int
) -> int:
    """Sensor z (at ``layer``) of the first plane of a chunk's (windowed) z crop."""
    crop = get_crop(
        params, cam, slice_number, channel, kind="splitCrop", include_z=True
    )
    z0 = bright_z_crop(path, crop)[0]
    return 0 if z0 is None else int(z0) // 2**layer


def _static_pattern(
    channel: str,
    cam: int,
    chunks: dict[int, str],
    params: dict,
    slice_number: int,
    layer: int,
    x_planes: list[tuple[int, int]],
    count: int,
) -> tuple[list[np.ndarray], int]:
    """Median of the slabs of ``count`` chunks spread over the slice, per sensor pixel.

    Chunks differ in tissue and share the pattern that sits at the same sensor pixel
    (their z windows are put back at their sensor position first).

    Returns
    -------
    patterns : list of numpy.ndarray
        One z-y pattern per slab, over the sensor z range of all chunks.
    z_min : int
        Sensor z (at ``layer``) of the first row of the patterns.
    """
    numbers = sorted(chunks)
    # the first and last chunk are often short or partly empty: spread over the rest
    inner = numbers[1:-1] if len(numbers) > 4 else numbers
    picks = sorted(
        {inner[i] for i in np.linspace(0, len(inner) - 1, count).round().astype(int)}
    )
    starts = {
        n: _z_start(chunks[n], cam, channel, slice_number, params, layer)
        for n in numbers
    }
    print(f"  z window starts (layer {layer}): {starts}", flush=True)
    loaded = []
    for n in picks:
        print(f"  fixed pattern: reading chunk {n}", flush=True)
        try:
            slabs = load_slabs(
                chunks[n], cam, channel, slice_number, params, layer, x_planes
            )
        except ValueError as err:  # e.g. a short end chunk without the later slabs
            print(f"  fixed pattern: chunk {n} skipped ({err})", flush=True)
            continue
        loaded.append((starts[n], slabs))
    if len(loaded) < 3:
        raise RuntimeError(
            f"fixed pattern: only {len(loaded)} chunk(s) could be read; need 3"
        )
    height = loaded[0][1][0].shape[0]
    # every chunk of the slice must fit in the pattern, not only the picked ones
    z_min = min(starts.values())
    z_max = max(starts.values()) + height
    patterns = []
    for i in range(len(x_planes)):
        stack = np.full(
            (len(loaded), z_max - z_min, loaded[0][1][i].shape[1]), np.nan, np.float32
        )
        for j, (z, slabs) in enumerate(loaded):
            stack[j, z - z_min : z - z_min + height] = slabs[i]
        with np.errstate(all="ignore"):
            med = np.nanmedian(stack, axis=0)
        patterns.append(np.nan_to_num(med).astype(np.float32))
    print(f"  fixed pattern: median of chunks {picks} (sensor z from {z_min})")
    return patterns, z_min


def _dump_windows(
    folder: Path, channel: str, k: int, a: np.ndarray, b: np.ndarray, width: int
) -> None:
    """Write both orientations' overlap windows of one slab as a PNG (a | b)."""
    from skimage.io import imsave

    def img(x: np.ndarray) -> np.ndarray:
        lo, hi = np.percentile(x, [0.5, 99.8])
        return (255 * np.clip((x - lo) / max(hi - lo, 1e-6), 0, 1)).astype(np.uint8)

    folder.mkdir(parents=True, exist_ok=True)
    for ori in ("fwd", "rev"):
        wa, wb, _ = overlap_windows(a, b, width, ori)
        gap = np.full((wa.shape[0], 8), 255, np.uint8)
        imsave(
            folder / f"{channel}_pair{k:03d}_{ori}.png",
            np.hstack([img(wa), gap, img(wb)]),
            check_contrast=False,
        )


def _register_channel(
    channel: str,
    cam: int,
    firsts: List[int],
    chunks: dict[int, str],
    params: dict,
    slice_number: int,
    overlap: float,
    overlap_factor: float,
    layer: int,
    orientation: str,
    x_min: Optional[float],
    x_max: Optional[float],
    n_slabs: int,
    slab_thickness: int,
    z_trim_start: float,
    z_trim_end: float,
    epsilon: float,
    iterations: int,
    min_inliers: int,
    dz_sign: int,
    target: Path,
    f: int,
    debug_dir: Optional[Path] = None,
    y_tolerance: float = 0.0,
    remove_static: int = 0,
    y_extent: str = "stitchingCrop",
    pair_method: str = "sift",
    ncc_template: float = 200,
    ncc_dz_max: float = 100,
    ncc_n_slabs: int = 5,
    ncc_slab_thickness: int = 1024,
    ncc_peak_ratio: float = 1.25,
    ncc_peak_exclude: int = 4,
) -> None:
    """Register the chunk pairs of one channel and write its YAML (see the command)."""
    print(f"=== channel {channel} (camera {cam}) ===")
    nx = open_tile_array(chunks[firsts[0]], layer).shape[2]
    use_ncc = pair_method == "ncc"
    if use_ncc:
        x_planes = slab_x_planes(
            nx, layer, x_min, x_max, ncc_n_slabs, max(1, int(ncc_slab_thickness // f))
        )
    else:
        x_planes = slab_x_planes(nx, layer, x_min, x_max, n_slabs, slab_thickness)
    cache: dict[int, list[np.ndarray]] = {}
    static = None
    if remove_static > 0:
        static = _static_pattern(
            channel, cam, chunks, params, slice_number, layer, x_planes, remove_static
        )

    def region(n: int) -> list[np.ndarray]:
        if n not in cache:
            slabs = load_slabs(
                chunks[n], cam, channel, slice_number, params, layer, x_planes
            )
            if static is not None:
                z_start = _z_start(chunks[n], cam, channel, slice_number, params, layer)
                slabs = [
                    np.maximum(sl - st[z_start - static[1] :][: sl.shape[0]], 0)
                    for sl, st in zip(slabs, static[0])
                ]
            shape = slabs[0].shape
            z0, z1, y0, y1 = _region(
                params, slice_number, [channel], shape, layer, z_trim_start,
                z_trim_end,
            )  # fmt: skip
            if y_extent == "splitCrop":
                y0, y1 = 0, shape[1]
            cache[n] = [s[z0:z1, y0:y1] for s in slabs]
        return cache[n]

    pairs: list[dict[str, Any]] = []
    for k in firsts:
        for stale in [n for n in cache if n not in (k, k + 1)]:
            del cache[stale]
        a_all, b_all = region(k), region(k + 1)
        height = a_all[0].shape[1]
        width = min(height, int(round(overlap * overlap_factor / f)))
        if k == firsts[0]:
            print(
                f"  chunk size (z, y) {a_all[0].shape} at layer {layer}; window "
                f"{width} rows; nominal y_offset {height - overlap / f:.0f} "
                f"(= height - overlap {overlap / f:.0f})",
                flush=True,
            )
        a_fit, b_fit = (a_all, b_all) if use_ncc else (a_all[0::2], b_all[0::2])
        a_ev, b_ev = (a_all, b_all) if use_ncc else (a_all[1::2], b_all[1::2])
        best: tuple[Optional[np.ndarray], dict[str, Any]] = (None, {})
        tried: list[str] = []
        for ori in ("fwd", "rev") if orientation == "auto" else (orientation,):
            y_bounds = None
            if y_tolerance > 0:
                nominal_y = (height - overlap / f) * (1 if ori == "fwd" else -1)
                tol = y_tolerance * overlap / f
                y_bounds = (nominal_y - tol, nominal_y + tol)
            if use_ncc:
                t, info = ncc_pair(
                    a_fit, b_fit, width, ori, max(8, int(round(ncc_template / f))),
                    int(round(ncc_dz_max / f)), y_bounds, ncc_peak_ratio,
                    int(ncc_peak_exclude),
                )  # fmt: skip
            else:
                t, info = sift_pair(
                    a_fit, b_fit, width, ori, epsilon, iterations, min_inliers, y_bounds
                )
            tried.append(f"{ori}: {info.get('reason', 'ok')}")
            if t is not None and (
                best[0] is None
                or (info["inliers"], info.get("ncc", 0))
                > (best[1]["inliers"], best[1].get("ncc", 0))
            ):
                best = (t, info)
            elif best[0] is None:
                best = (None, info)
        t, info = best
        nominal = np.array([0.0, height - overlap / f])
        entry: dict[str, Any] = {
            "chunk_a": int(k),
            "chunk_b": int(k + 1),
            "status": "OK" if t is not None else "FAILED",
            "info": info,
            "nominal_ncc": score_translation(a_ev, b_ev, nominal),
        }
        if t is not None:
            entry.update(
                dz=float(t[0] * f),
                y_offset=float(t[1] * f),
                heldout_ncc=score_translation(a_ev, b_ev, t),
            )
            print(
                f"  {k:3d} -> {k + 1:3d} [{info['orientation']}] dz {entry['dz']:+8.2f}"
                f"  y_offset {entry['y_offset']:8.2f}  ({info['inliers']}/"
                f"{info['matches']} inliers, rms {info['rms_px']:.2f} px)  held-out "
                f"ncc {entry['heldout_ncc']:.3f} (nominal {entry['nominal_ncc']:.3f})",
                flush=True,
            )
        else:
            print(f"  {k:3d} -> {k + 1:3d} FAILED: {'; '.join(tried)}")
            if debug_dir is not None:
                _dump_windows(debug_dir, channel, k, a_fit[0], b_fit[0], width)
        pairs.append(entry)

    ok = [p for p in pairs if p["status"] == "OK"]
    if not ok:
        raise RuntimeError(
            f"channel {channel}: {pair_method} registered none of the pairs"
        )
    w = [p["info"]["inliers"] for p in ok]
    y_mean, keep_y = robust_average([p["y_offset"] for p in ok], w, 2.0)
    dz_mean, keep_z = robust_average([p["dz"] for p in ok], w, 1.0)
    keep = keep_y & keep_z
    used = [p for p, kp in zip(ok, keep) if kp]
    quality = float(np.nanmean([p["heldout_ncc"] for p in used]))
    if y_mean <= 0:
        print(
            f"  WARNING: y_offset {y_mean:.2f} <= 0: chunk k + 1 lies at smaller y "
            "than chunk k; stitch_chunks needs y_offset > 0"
        )
    print(
        f"  weighted average over {keep.sum()}/{len(ok)} pairs: y_offset "
        f"{y_mean:.3f}, dz {dz_mean:.3f} (written {dz_sign * dz_mean:.3f}), "
        f"mean held-out ncc {quality:.4f}"
    )
    positions = None
    if len(firsts) > 1 and list(firsts) == list(range(firsts[0], firsts[-1] + 1)):
        positions = _chunk_positions(pairs, firsts, y_mean, dz_sign * dz_mean, dz_sign)
    write_yaml(
        target,
        {
            "slice": int(slice_number),
            "channel": channel,
            "camera": int(cam),
            "layer": int(layer),
            "units": "full-resolution pixels",
            "convention": "(z, y) in chunk k+1 = (z + dz, y + y_offset) in chunk k, "
            "split + flipped frames",
            "weighted_average": {
                "dz": float(dz_sign * dz_mean),
                "y_offset": float(y_mean),
                "mean_quality": quality,
            },
            **({"chunk_positions": positions} if positions else {}),
            "pairs": [
                {
                    "chunk_a": p["chunk_a"],
                    "chunk_b": p["chunk_b"],
                    "status": p["status"],
                    "dz": p.get("dz"),
                    "y_offset": p.get("y_offset"),
                    "inliers": p["info"].get("inliers", 0),
                    "heldout_ncc": p.get("heldout_ncc"),
                    "nominal_ncc": p["nominal_ncc"],
                    "used": bool(p in used),
                }
                for p in pairs
            ],
            "settings": {
                "method": pair_method,
                "model": "translation",
                "orientation": orientation,
                "overlap": float(overlap),
                "overlap_factor": float(overlap_factor),
                "n_slabs": int(n_slabs),
                "slab_thickness": int(slab_thickness),
                "x_min": x_min,
                "x_max": x_max,
                "z_trim_start": float(z_trim_start),
                "z_trim_end": float(z_trim_end),
                "dz_sign": int(dz_sign),
            },
        },
    )