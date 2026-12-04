"""Register each channel to a reference channel (488) in z-y with SIFT.

Note: channel registration is tested on one chunk of one slice (M2); the stitch that
applies it (``stitch_chunks --channel_registration``) is still in development.

Writes one YAML per channel in the format ``stitch_chunks --channel_registration``
reads: ``affine``, a 4 x 4 matrix in (z, y, x) order, channel -> reference, in
full-resolution voxels, in the split, flipped chunk frames. x is not registered (the
x row and column are the identity).

For a chunk number, the channel and the reference are cut to their ``splitCrop`` and
flipped as the stitch does. "Slabs" are made from them: z-y images, each a max
projection over a few x planes, spread along x. They alternate between FIT slabs and
HELD-OUT slabs. SIFT keypoints are matched on the fit slabs, the matches of all slabs
are pooled, and one RANSAC + least-squares fit gives the transform of the chunk
(default model: a small rotation, a scale per axis and a translation). The held-out
slabs score it. Several chunks are averaged, weighted by that score.

Usage::

    linc-convert lsm register_channels <slice dir> --yaml_path meta.yaml \
        --slice_number 131 --channels 594 --channels 660 --channels 561 \
        --chunk_numbers 14 --x_min 7100 --x_max 42300 \
        --out "registration/slice131_{channel}.yaml"
"""

import os
from pathlib import Path
from typing import Any, Dict, List, Optional

import cyclopts
import dask
import numpy as np
import yaml

from linc_convert.modalities.lsm.cli import lsm
from linc_convert.modalities.lsm.create_corrections import _level_settings
from linc_convert.modalities.lsm.register_chunks import chunk_number
from linc_convert.modalities.lsm.stitching_utils.io import (
    crop_and_flip,
    discover_tile_paths,
    open_tile_array,
    write_yaml,
)
from linc_convert.modalities.lsm.stitching_utils.scan_metadata import (
    get_channel_names,
    get_crop,
    get_vertical_flip,
)
from linc_convert.modalities.lsm.stitching_utils.sift_registration import (
    MODELS,
    RegistrationFailed,
    decompose,
    heldout_ncc,
    sift_register,
    to_full_resolution,
)
from linc_convert.modalities.lsm.stitching_utils.tile_selection import (
    available_layer,
    choose_reference_tiles,
    tissue_row_fraction,
)


def _camera_of(params: dict, channel: str) -> int:
    """Camera (1 or 2) that records ``channel``."""
    for camera in (1, 2):
        if channel in [str(c) for c in get_channel_names(params, camera)]:
            return camera
    raise ValueError(f"channel {channel} is not in the channel layout of either camera")


def _chunks_by_number(input_path: str, camera: int) -> dict[int, str]:
    """Map the chunk numbers of a camera to their folders."""
    return {chunk_number(p): p for p in discover_tile_paths(input_path, camera)}


def load_slabs(
    path: str,
    camera: int,
    channel: str,
    slice_number: int,
    params: dict[str, Any],
    layer: int,
    x_planes: list[tuple[int, int]],
) -> list[np.ndarray]:
    """Cut a chunk to the channel's ``splitCrop``, flip it and make its slabs.

    Parameters
    ----------
    path : str
        Chunk folder.
    camera : int
        Camera of the channel.
    channel : str
        Channel name.
    slice_number : int
        Physical slice number (selects the crop definitions).
    params : dict
        Scan metadata.
    layer : int
        Pyramid level.
    x_planes : list of tuple of int
        ``(first, last + 1)`` x planes of every slab at ``layer``.

    Returns
    -------
    list of numpy.ndarray
        float32 z-y images (max over the x planes), in the split, flipped frame.
    """
    arr = open_tile_array(path, layer)
    crop = get_crop(
        params, camera, slice_number, channel, kind="splitCrop", include_z=True
    )
    vol = crop_and_flip(
        arr, crop, get_vertical_flip(params, camera), layer, path
    )
    slabs = [vol[:, :, lo:hi].max(axis=2) for lo, hi in x_planes]
    return [np.asarray(s, dtype=np.float32) for s in dask.compute(*slabs)]


def _region(
    params: dict,
    slice_number: int,
    channels: List[str],
    shape: tuple,
    layer: int,
    z_trim_start: float,
    z_trim_end: float,
) -> tuple[int, int, int, int]:
    """Return the (z0, z1, y0, y1) every channel shares in its split frame.

    z loses the trimmed planes at both ends; y is the intersection of the stitching
    crops (the part of each channel that ends up in the stitch).
    """
    f = 2**layer
    z0, z1 = int(np.ceil(z_trim_start / f)), shape[0] - int(np.ceil(z_trim_end / f))
    y0, y1 = 0, shape[1]
    for ch in channels:
        cam = _camera_of(params, ch)
        split = get_crop(params, cam, slice_number, ch, "splitCrop", True)
        stitch = get_crop(params, cam, slice_number, ch, "stitchingCrop", True)
        y0 = max(y0, int(round((stitch[2] - split[2]) / f)))
        y1 = min(y1, int(round((stitch[3] - split[2]) / f)))
    if z1 <= z0 or y1 <= y0:
        raise ValueError(f"empty registration region z {z0}:{z1}, y {y0}:{y1}")
    return z0, z1, y0, y1


def tissue_fractions(
    input_path: str,
    params: dict,
    slice_number: int,
    channels: List[str],
    scan_layer: int,
    background_length: int,
    zy_threshold_multiplier: float,
    camera_thresholds: Optional[Dict[int, float]] = None,
) -> Dict[int, float]:
    """Tissue-row fraction of every chunk: the lowest over ``channels``.

    Parameters
    ----------
    input_path : str
        Slice folder.
    params : dict
        Scan metadata.
    slice_number : int
        Physical slice number.
    channels : list of str
        Channels a chunk must have tissue in (they may sit on both cameras).
    scan_layer : int
        Pyramid level to scan (the highest that exists, up to this one).
    background_length : int
        Trailing x columns (full-resolution pixels) used for the noise floor.
    zy_threshold_multiplier : float
        Signal threshold multiplier.
    camera_thresholds : dict of int to float, optional
        Threshold multiplier of a camera, instead of ``zy_threshold_multiplier``.

    Returns
    -------
    dict of int to float
        Fraction of the rows of each chunk in tissue, by chunk number.
    """
    fractions: Dict[int, float] = {}
    for channel in channels:
        cam = _camera_of(params, channel)
        crop = get_crop(params, cam, slice_number, channel, "stitchingCrop", True)
        flip = get_vertical_flip(params, cam)
        chunks = _chunks_by_number(input_path, cam)
        layer = available_layer(next(iter(chunks.values())), scan_layer)
        bg_len, x_stride = _level_settings(background_length, layer)
        mult = (camera_thresholds or {}).get(cam, zy_threshold_multiplier)
        for n, path in sorted(chunks.items()):
            tile = open_tile_array(path, layer, chunks=(128, 128, 128))
            frac = tissue_row_fraction(
                crop_and_flip(tile, crop, flip, layer, path), bg_len, mult, x_stride
            )
            fractions[n] = min(fractions.get(n, 1.0), frac)
            print(f"  chunk {n}, channel {channel}: {frac:.0%} of rows in tissue",
                  flush=True)  # fmt: skip
    return fractions


def _auto_chunks(
    input_path: str,
    params: dict,
    slice_number: int,
    channels: List[str],
    count: int,
    min_tissue: float,
    edge_margin: int,
    scan_layer: int,
    background_length: int,
    zy_threshold_multiplier: float,
    report_path: str,
    camera_thresholds: Optional[Dict[int, float]] = None,
) -> List[int]:
    """Pick the chunks with the most tissue in every channel (both cameras).

    A chunk's score is the lowest tissue-row fraction over ``channels``; the chunks
    are then chosen as for the CIDRE reference tiles (``choose_reference_tiles``).

    Parameters
    ----------
    input_path : str
        Slice folder.
    params : dict
        Scan metadata.
    slice_number : int
        Physical slice number.
    channels : list of str
        Every channel involved (reference included).
    count : int
        Number of chunks to pick.
    min_tissue : float
        Minimum tissue-row fraction of an eligible chunk.
    edge_margin : int
        Eligible chunks skipped at each end of the tissue run.
    scan_layer : int
        Pyramid level to scan (the highest that exists, up to this one).
    background_length : int
        Trailing x columns (full-resolution pixels) used for the noise floor.
    zy_threshold_multiplier : float
        Signal threshold multiplier.
    report_path : str
        YAML file that records the tissue fractions and the pick.
    camera_thresholds : dict of int to float, optional
        Threshold multiplier of a camera, instead of ``zy_threshold_multiplier``.

    Returns
    -------
    list of int
        Chosen chunk numbers, sorted.
    """
    fractions = tissue_fractions(
        input_path, params, slice_number, channels, scan_layer, background_length,
        zy_threshold_multiplier, camera_thresholds,
    )  # fmt: skip
    chosen = choose_reference_tiles(fractions, count, min_tissue, edge_margin)
    print(f"[auto chunks] chunks for channel registration: {chosen}")
    os.makedirs(os.path.dirname(report_path) or ".", exist_ok=True)
    write_yaml(
        report_path,
        {
            "chunks": chosen,
            "scan_layer": scan_layer,
            "min_tissue": min_tissue,
            "edge_margin": edge_margin,
            "tissue_fraction": {int(k): round(v, 3) for k, v in fractions.items()},
        },
    )
    return chosen


def slab_x_planes(
    nx: int,
    layer: int,
    x_min: Optional[float],
    x_max: Optional[float],
    n_slabs: int,
    slab_thickness: int,
) -> list[tuple[int, int]]:
    """Return the ``(first, last + 1)`` x planes of slabs spread over an x range.

    Parameters
    ----------
    nx : int
        Number of x planes of the chunk at ``layer``.
    layer : int
        Pyramid level.
    x_min, x_max : float, optional
        x range in full-resolution planes (``x_max`` exclusive); default all of x.
    n_slabs : int
        Number of slabs.
    slab_thickness : int
        x planes (of ``layer``) in each slab.

    Returns
    -------
    list of tuple of int
        x plane range of every slab at ``layer``.

    Raises
    ------
    ValueError
        If the x range is shorter than one slab.
    """
    f = 2**layer
    lo = 0 if x_min is None else int(np.ceil(x_min / f))
    hi = nx if x_max is None else min(nx, int(x_max // f))
    if hi - lo < slab_thickness:
        raise ValueError(f"x range {lo}:{hi} (layer {layer}) is shorter than one slab")
    half = slab_thickness // 2
    centres = np.linspace(lo + half, hi - slab_thickness + half, n_slabs)
    starts = np.maximum(np.round(centres).astype(int) - half, 0)
    return [(int(s), int(s) + slab_thickness) for s in starts]


register_channels = cyclopts.App(name="register_channels", help_format="markdown")
lsm.command(register_channels)


@register_channels.default
def register_channels(
    input_path: str,
    *,
    yaml_path: str,
    slice_number: int,
    channels: list[str],
    out: str,
    reference_channel: str = "488",
    chunk_numbers: Optional[list[int]] = None,
    n_chunks: int = 5,
    min_tissue_fraction: float = 0.85,
    edge_margin: int = 3,
    auto_scan_layer: int = 3,
    background_length: int = 200,
    zy_threshold_multiplier: float = 1.1,
    zy_threshold_cam1: Optional[float] = None,
    zy_threshold_cam2: Optional[float] = None,
    layer: int = 0,
    model: str = "scale_rotation",
    max_rotation_deg: float = 3.0,
    x_min: Optional[float] = None,
    x_max: Optional[float] = None,
    n_slabs: int = 64,
    slab_thickness: int = 16,
    z_trim_start: float = 15,
    z_trim_end: float = 15,
    epsilon: float = 5.0,
    iterations: int = 10000,
    min_inliers: int = 10,
    force: bool = False,
) -> None:
    """Register each channel to the reference channel and write one YAML per channel.

    Parameters
    ----------
    input_path : str
        Slice folder with the raw ``*.ome.zarr`` chunks of both cameras.
    yaml_path : str
        Scan metadata YAML.
    slice_number : int
        Physical slice number.
    channels : list of str
        Channels to register (the reference may be listed; it gets the identity).
    out : str
        Output path containing ``{channel}``, e.g. ``reg/slice131_{channel}.yaml``.
    reference_channel : str, default="488"
        Channel everything is registered to.
    chunk_numbers : list of int, optional
        Chunk numbers (1 = chunk-0001) compared; the same number is read from both
        cameras. Results are averaged, weighted by the held-out score. If not
        given, the ``n_chunks`` chunks with the most tissue are used.
    n_chunks : int, default=5
        Chunks picked automatically (spread over the tissue-rich middle).
    min_tissue_fraction : float, default=0.85
        Minimum fraction of a chunk's rows in tissue (in every channel) for it to be
        eligible.
    edge_margin : int, default=3
        Eligible chunks skipped at each end of the tissue run.
    auto_scan_layer : int, default=3
        Pyramid level scanned for tissue.
    background_length : int, default=200
        Trailing x columns (full-resolution pixels) used for the noise floor.
    zy_threshold_multiplier : float, default=1.1
        Tissue signal threshold multiplier.
    zy_threshold_cam1, zy_threshold_cam2 : float, optional
        Multiplier for one camera (dim channels need a lower one); default
        ``zy_threshold_multiplier``.
    layer : int, default=0
        Pyramid level (0 = full resolution).
    model : str, default="scale_rotation"
        translation | rigid | similarity | scale_translation | scale_rotation |
        affine. ``scale_rotation`` is a small rotation, a scale per axis and a
        translation.
    max_rotation_deg : float, default=3.0
        Largest rotation RANSAC accepts.
    x_min, x_max : float, optional
        x range of the slabs in full-resolution planes (``x_max`` exclusive);
        default the whole chunk.
    n_slabs : int, default=64
        Slabs along x; even ones are fit, odd ones held out.
    slab_thickness : int, default=16
        x planes (of ``layer``) max-projected into one slab.
    z_trim_start, z_trim_end : float, default=15
        z planes (full-resolution pixels) ignored at the start / end of the chunk
        (after the split crop and the flip).
    epsilon : float, default=5.0
        RANSAC inlier distance in pixels (at most 3 is used).
    iterations : int, default=10000
        RANSAC iterations.
    min_inliers : int, default=10
        Fewest inliers accepted.
    force : bool, default=False
        Recompute files that already exist.

    Raises
    ------
    ValueError
        If ``out`` has no ``{channel}``, ``model`` is unknown, no chunk has enough
        tissue, or a channel or chunk is missing.
    RuntimeError
        If SIFT finds no transform on any chunk of a channel (chunks that fail
        are skipped with a warning).
    """
    if "{channel}" not in out:
        raise ValueError("out must contain {channel}")
    if model not in MODELS:
        raise ValueError(f"model must be one of {MODELS}, got {model!r}")
    reference_channel = str(reference_channel)
    channels = [str(c) for c in channels]
    with open(yaml_path) as fh:
        params = yaml.safe_load(fh)
    ref_cam = _camera_of(params, reference_channel)
    ref_chunks = _chunks_by_number(input_path, ref_cam)
    todo = [
        c for c in channels
        if c != reference_channel
        and (force or not Path(out.format(channel=c)).exists())
    ]  # fmt: skip
    if not chunk_numbers and todo:
        chunk_numbers = _auto_chunks(
            input_path, params, slice_number, [reference_channel, *todo], n_chunks,
            min_tissue_fraction, edge_margin, auto_scan_layer, background_length,
            zy_threshold_multiplier,
            os.path.join(
                os.path.dirname(out.format(channel=channels[0])) or ".",
                f"slice{int(slice_number):03d}_chunks.yaml",
            ),
            {
                cam: val
                for cam, val in ((1, zy_threshold_cam1), (2, zy_threshold_cam2))
                if val is not None
            },
        )  # fmt: skip

    for channel in channels:
        target = Path(out.format(channel=channel))
        if target.exists() and not force:
            print(f"{target} already exists, skipping (force=True to recompute)")
            continue
        print(f"=== channel {channel} -> {reference_channel} ===")
        results: list[dict[str, Any]] = []
        skipped: list[dict[str, Any]] = []
        if channel == reference_channel:
            affine = np.eye(4)
        else:
            cam = _camera_of(params, channel)
            chunks = _chunks_by_number(input_path, cam)
            for n in chunk_numbers or []:
                if n not in chunks or n not in ref_chunks:
                    raise ValueError(
                        f"chunk {n} is missing for camera {cam} or "
                        f"camera {ref_cam} in {input_path}"
                    )
                try:
                    results.append(
                        _register_chunk(
                            n, ref_chunks[n], chunks[n], ref_cam, cam,
                            reference_channel, channel, slice_number, params, layer,
                            model, max_rotation_deg, x_min, x_max, n_slabs,
                            slab_thickness, z_trim_start, z_trim_end, epsilon,
                            iterations, min_inliers,
                        )
                    )  # fmt: skip
                except RuntimeError as err:
                    print(f"  WARNING: skipping chunk {n}: {err}", flush=True)
                    skipped.append({"chunk": int(n), "reason": str(err)})
            if not results:
                raise RuntimeError(
                    f"channel {channel}: SIFT failed on every chunk "
                    f"({[s['chunk'] for s in skipped]}); try other chunks, a larger "
                    "min_tissue_fraction or max_rotation_deg"
                )
            quality = np.array([r["quality"] for r in results], dtype=float)
            w = np.where(np.isfinite(quality) & (quality > 0), quality, 0.0)
            if w.sum() == 0:
                print("  WARNING: no chunk has a positive score; plain average")
                w = np.ones_like(quality)
            affine = sum(wi * r["affine"] for wi, r in zip(w, results)) / w.sum()
            print(f"  weighted average over {len(results)} chunk(s):")
            print(np.array2string(affine, precision=4, suppress_small=True))
        write_yaml(
            target,
            {
                "slice": int(slice_number),
                "channel": channel,
                "reference_channel": reference_channel,
                "units": "full-resolution voxels, (z, y, x), split + flipped chunk "
                "frames, channel -> reference",
                "affine": [[float(v) for v in row] for row in affine],
                "layer": int(layer),
                "skipped_chunks": skipped if channel != reference_channel else [],
                "chunks": [
                    {
                        "chunk": int(r["chunk"]),
                        "affine": [[float(v) for v in row] for row in r["affine"]],
                        "heldout_ncc_dog": r["quality"],
                        "identity_ncc_dog": r["identity"],
                        "matches": r["info"]["matches"],
                        "inliers": r["info"]["inliers"],
                        "rms_px": r["info"]["rms_px"],
                    }
                    for r in results
                ],
                "settings": {
                    "method": "sift",
                    "model": model,
                    "frame": "split, flipped chunk",
                    "axes": "z,y",
                    "n_slabs": int(n_slabs),
                    "slab_thickness": int(slab_thickness),
                    "x_min": x_min,
                    "x_max": x_max,
                    "z_trim_start": float(z_trim_start),
                    "z_trim_end": float(z_trim_end),
                    "max_rotation_deg": float(max_rotation_deg),
                },
            },
        )


def _register_chunk(
    n: int,
    ref_path: str,
    mov_path: str,
    ref_cam: int,
    cam: int,
    ref_channel: str,
    channel: str,
    slice_number: int,
    params: dict,
    layer: int,
    model: str,
    max_rotation_deg: float,
    x_min: Optional[float],
    x_max: Optional[float],
    n_slabs: int,
    slab_thickness: int,
    z_trim_start: float,
    z_trim_end: float,
    epsilon: float,
    iterations: int,
    min_inliers: int,
) -> dict[str, Any]:
    """Register the channel to the reference on chunk ``n`` (see ``register_channels``).

    Returns
    -------
    dict
        ``chunk``, ``affine`` (4 x 4, full-resolution voxels), ``quality`` (held-out
        NCC of the difference-of-Gaussian images), ``identity`` (the same without
        the transform) and ``info`` (matches, inliers, rms_px).
    """
    nx = open_tile_array(ref_path, layer).shape[2]
    x_planes = slab_x_planes(nx, layer, x_min, x_max, n_slabs, slab_thickness)
    ref = load_slabs(
        ref_path, ref_cam, ref_channel, slice_number, params, layer, x_planes
    )
    mov = load_slabs(mov_path, cam, channel, slice_number, params, layer, x_planes)
    shape = (
        min(ref[0].shape[0], mov[0].shape[0]),
        min(ref[0].shape[1], mov[0].shape[1]),
    )
    z0, z1, y0, y1 = _region(
        params, slice_number, [ref_channel, channel], shape, layer, z_trim_start,
        z_trim_end,
    )  # fmt: skip
    ref = [s[z0:z1, y0:y1] for s in ref]
    mov = [s[z0:z1, y0:y1] for s in mov]
    fit_idx, test_idx = range(0, len(ref), 2), range(1, len(ref), 2)
    try:
        matrix, t, info = sift_register(
            [ref[i] for i in fit_idx], [mov[i] for i in fit_idx], model, epsilon,
            iterations, min_inliers, max_rotation_deg,
        )  # fmt: skip
    except RegistrationFailed as err:
        raise RuntimeError(f"chunk {n}, channel {channel}: {err}") from err
    test_ref, test_mov = [ref[i] for i in test_idx], [mov[i] for i in test_idx]
    quality = heldout_ncc(matrix, t, test_ref, test_mov)
    identity = heldout_ncc(np.eye(2), np.zeros(2), test_ref, test_mov)
    t_full = to_full_resolution(matrix, t, np.array([z0, y0], dtype=float), layer)
    affine = np.eye(4)
    affine[:2, :2], affine[:2, 3] = matrix, t_full
    theta, sz, sy, _ = decompose(matrix)
    print(
        f"  chunk {n}: held-out ncc_dog {quality:.4f} (identity {identity:.4f}); "
        f"rotation {np.rad2deg(theta):+.4f} deg, scale z {sz:.5f} y {sy:.5f}, "
        f"translation (z,y) = ({t_full[0]:+.2f}, {t_full[1]:+.2f}) full-res px; "
        f"{info['inliers']}/{info['matches']} inliers, rms {info['rms_px']:.2f} px"
    )
    return {
        "chunk": n,
        "affine": affine,
        "quality": float(quality),
        "identity": float(identity),
        "info": info,
    }