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

from pathlib import Path
from typing import Any, List, Optional

import cyclopts
import dask
import numpy as np
import yaml

from linc_convert.modalities.lsm.cli import lsm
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
    vol = crop_and_flip(arr, crop, get_vertical_flip(params, camera), layer)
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
    chunk_numbers: list[int],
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
    chunk_numbers : list of int
        Chunk numbers (1 = chunk-0001) compared; the same number is read from both
        cameras. Results are averaged, weighted by the held-out score.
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
        If ``out`` has no ``{channel}``, no chunks are given, ``model`` is unknown,
        or a channel or chunk is missing.
    RuntimeError
        If SIFT finds no transform for a channel.
    """
    if "{channel}" not in out:
        raise ValueError("out must contain {channel}")
    if not chunk_numbers:
        raise ValueError("give at least one chunk number")
    if model not in MODELS:
        raise ValueError(f"model must be one of {MODELS}, got {model!r}")
    reference_channel = str(reference_channel)
    channels = [str(c) for c in channels]
    with open(yaml_path) as fh:
        params = yaml.safe_load(fh)
    ref_cam = _camera_of(params, reference_channel)
    ref_chunks = _chunks_by_number(input_path, ref_cam)

    for channel in channels:
        target = Path(out.format(channel=channel))
        if target.exists() and not force:
            print(f"{target} already exists, skipping (force=True to recompute)")
            continue
        print(f"=== channel {channel} -> {reference_channel} ===")
        results: list[dict[str, Any]] = []
        if channel == reference_channel:
            affine = np.eye(4)
        else:
            cam = _camera_of(params, channel)
            chunks = _chunks_by_number(input_path, cam)
            for n in chunk_numbers:
                if n not in chunks or n not in ref_chunks:
                    raise ValueError(
                        f"chunk {n} is missing for camera {cam} or "
                        f"camera {ref_cam} in {input_path}"
                    )
                results.append(
                    _register_chunk(
                        n, ref_chunks[n], chunks[n], ref_cam, cam, reference_channel,
                        channel, slice_number, params, layer, model, max_rotation_deg,
                        x_min, x_max, n_slabs, slab_thickness, z_trim_start,
                        z_trim_end, epsilon, iterations, min_inliers,
                    )
                )  # fmt: skip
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
    f = 2**layer
    nx = open_tile_array(ref_path, layer).shape[2]
    lo = 0 if x_min is None else int(np.ceil(x_min / f))
    hi = nx if x_max is None else min(nx, int(x_max // f))
    if hi - lo < slab_thickness:
        raise ValueError(f"x range {lo}:{hi} (layer {layer}) is shorter than one slab")
    half = slab_thickness // 2
    centres = np.linspace(lo + half, hi - slab_thickness + half, n_slabs)
    starts = np.round(centres).astype(int) - half
    x_planes = [(int(s), int(s) + slab_thickness) for s in np.maximum(starts, 0)]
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