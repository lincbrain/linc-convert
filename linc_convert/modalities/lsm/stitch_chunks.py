"""Stitch the chunks of one slice into a blended OME-Zarr mosaic along y.

Needs ``linc_convert`` only for its zarr output and config (``ZarrConfig``,
``GeneralConfig``, ``ZarrPythonGroup``); the helpers are in ``stitching_utils``.

    stitch_chunks(
        input_path="…/strips_raw/sample-slice060", yaml_path="LSM_metadata.yaml",
        camera_id=1, slice_number=60,
        coords_path="…/registration_{channel}.yaml",  # from register_chunks
        corrections_dir="…/60_corrections",       # written by create_corrections
        voxel_size=[1.0, 1.0, 1.0],
        general_config=GeneralConfig(out="…/stitched"), zarr_config=ZarrConfig(...))

For each channel of the camera and each chunk:

1. Crop with the channel's ``stitchingCrop`` (y, and z if defined) and flip z
   if the camera's ``verticalFlip`` is set.
2. Correction: ``(vol - noise).clip(0) * scaler`` using
   ``{corrections_dir}/{ch}/{ch}_alt_zy_noise.tiff`` and ``..._alt_zy_scaler.tiff``,
   cast to uint16.
3. Skew correction: shear x as a function of z (``x += shear_x * z``; the chunk is
   shifted so x starts at 0) from the skew angle and raw voxel sizes in the
   metadata YAML, and optionally z as a function of y (``z += shear_z * y``, from
   register_chunks' ``dz`` when ``dz_as_shear_z`` is set). The chunk grows so
   nothing is cut off. Alternatively ``dz_as_offset`` shifts chunk ``i`` rigidly
   by ``round(i * dz)`` in z (no shear).
4. Join the overlap with the previous chunk: ``"step"`` (default) cuts at the
   midpoint of the overlap; ``"cosine"`` or ``"linear"`` blend it (times
   1/scaler confidence).

Optionally (``channel_registration``; in development, does not work yet) every
channel is registered to a reference channel in the same resample as the skew.

Chunk positions come from the register_chunks YAML: chunk ``i`` starts at
``round(i * weighted_average.y_offset)`` (full-resolution pixels, in the
stitching-cropped frame). All chunks start at z = 0 unless ``dz_as_offset`` is set
(chunk ``i`` at ``round(i * dz)``). ``weighted_average.dz`` is ignored unless
``dz_as_shear_z`` (``shear_z = -dz / y_offset``) or ``dz_as_offset`` is set.

Output: ``{general_config.out}/{channel}`` (OME-Zarr with a pyramid, written with
``space_scale=voxel_size``). The mosaic is written in bands, one band being one row
of shards: each band is the lazy join of the mosaic rows it covers, so every shard
is written exactly once. ``parallel_bands`` bands run at the same time.

``layer`` stitches a lower pyramid level (each level halves every axis) for fast
test runs; use the same ``layer`` for ``create_corrections`` and
``register_chunks``. ``min_y``/``max_y`` and ``min_x``/``max_x`` restrict the output
to a window of the mosaic (full-resolution pixels, half-open, scaled to ``layer``);
z is never cropped.

Projections (default on): contrast projections over z are written as 2-D float32
OME-Zarr images ``{out}/projections/slice{NNN}_{channel}_{kind}.ome.zarr`` (see the
``projections`` module and the ``projection_*`` options). Existing files are not
recomputed.

Checkpoints: after each band is written, ``{out}/{channel}.stitch_checkpoint.json``
is updated. Running again with the same inputs resumes after the last finished
band; a finished channel is skipped. Changed inputs, or ``restart=True``, start
over.
"""

import json
import os
import shutil
from dataclasses import dataclass, replace
from typing import Any, Dict, List, Optional, Tuple, Union

import cyclopts
import dask.array as da
import numpy as np
import yaml
from dask.distributed import progress

from linc_convert.modalities.lsm.cli import lsm
from linc_convert.modalities.lsm.stitching_utils.blending import (
    RAMP_SHAPES,
    blend_overlap,
    sheared_weights,
)
from linc_convert.modalities.lsm.stitching_utils.channel_registration import (
    ChannelRegistration,
    describe,
    load_channel_registration,
    reference_origin,
    register_tile,
    registered_weights,
    scale_translation,
)
from linc_convert.modalities.lsm.stitching_utils.corrections import (
    apply_corrections,
    load_corrections,
    shear_volume,
    sheared_shape,
)
from linc_convert.modalities.lsm.register_chunks import chunk_number
from linc_convert.modalities.lsm.stitching_utils.io import (
    atomic_write,
    bright_z_reg_size,
    bright_z_size,
    channel_reg_whole_z,
    corrections_whole_z,
    crop_and_flip,
    discover_tile_paths,
    level_range,
    open_tile_array,
    start_dask,
    window_offset,
    window_rows,
)
from linc_convert.modalities.lsm.stitching_utils.projections import (
    parse_kinds,
    write_projections,
)
from linc_convert.modalities.lsm.stitching_utils.registration import (
    load_tile_positions,
)
from linc_convert.modalities.lsm.stitching_utils.scan_metadata import (
    Crop,
    get_channel_names,
    get_crops,
    get_skew_shear,
    get_vertical_flip,
)
from linc_convert.utils.io.zarr.drivers.zarr_python import ZarrPythonGroup
from linc_convert.utils.zarr_config import GeneralConfig, ZarrConfig, autoconfig

# --------------------------------------------------------------------------
# One channel
# --------------------------------------------------------------------------


@dataclass
class RegisteredChannel:
    """A channel that is registered to the reference channel while it is stitched.

    ``reg`` is the registration (layer units, with the origin of the reference
    stitching crop in the reference's split frame); ``ref_shape`` is the shape
    (Z, Y, X) of the reference's stitching-cropped chunk, i.e. the geometry every
    channel is stitched in.
    """

    reg: ChannelRegistration
    ref_shape: Tuple[int, int, int]
    # chunk number -> row (at the layer) of the reference's brightest window in its
    # split frame; set when the registration was made on the whole split crop
    ref_window_rows: Optional[Dict[int, int]] = None


def _resolve_tile_paths(
    input_path: str, camera_id: int, coords_path: str, all_chunks: bool = False
) -> List[str]:
    """Chunk folders of the camera: those listed in ``coords_path``, or all."""
    with open(coords_path) as f:
        listed = (yaml.safe_load(f) or {}).get("chunks")
    if all_chunks or not listed:
        return discover_tile_paths(input_path, camera_id)
    tile_paths = [
        os.path.join(input_path, os.path.basename(str(c).rstrip("/"))) for c in listed
    ]
    missing = [p for p in tile_paths if not os.path.isdir(p)]
    if missing:
        raise FileNotFoundError(
            f"Chunk(s) listed in {coords_path} not found in {input_path}: {missing[:3]}"
        )
    return tile_paths


# Target dask block (z, y, x) of the raw chunks, rounded down to a multiple of the
# stored chunks: few large blocks keep the task graph small at full resolution.
# y is never split: with a z shear the nearest-neighbour shear of dask-image is off
# by one voxel in z at some rows next to every y block edge.
DASK_BLOCK = (128, 1 << 30, 512)


def _checkpoint_path(out_dir: str) -> str:
    """Checkpoint file of a channel, next to its output folder."""
    return out_dir.rstrip("/") + ".stitch_checkpoint.json"


def _canonical(value: Any) -> Any:
    """Round floats (and nested floats) to 9 decimals, so that checkpoints
    compare equal despite last-digit differences, e.g. ``tan`` on another CPU."""
    if isinstance(value, float):
        return round(value, 9)
    if isinstance(value, dict):
        return {k: _canonical(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_canonical(v) for v in value]
    return value


def _read_checkpoint(path: str, signature: dict) -> Optional[dict]:
    """Return the checkpoint if it exists and belongs to this exact stitch."""
    if not os.path.exists(path):
        return None
    try:
        with open(path) as f:
            state = json.load(f)
    except (OSError, ValueError):
        return None
    old = state.get("signature")
    if _canonical(old) != _canonical(signature):
        old = old if isinstance(old, dict) else {}
        keys = set(old) | set(signature)
        diff = sorted(
            k for k in keys if _canonical(old.get(k)) != _canonical(signature.get(k))
        )
        print(
            "  checkpoint was made with different inputs "
            f"({', '.join(diff) or 'signature'} changed); starting over"
        )
        return None
    return state


def _write_checkpoint(
    path: str, signature: dict, last_band: int, band_rows: int, done: bool = False
) -> None:
    """Record that bands ``0..last_band`` are completely written."""
    text = json.dumps(
        {
            "signature": signature,
            "last_band": last_band,
            "done": done,
            "band_rows": band_rows,
        }
    )
    atomic_write(path, lambda tmp: tmp.write_text(text))


def _aligned_rechunk(
    arr: da.Array, start: Tuple[int, ...], grid: Tuple[int, ...]
) -> da.Array:
    """Rechunk so block edges fall on the output array's chunk/shard grid.

    ``arr`` is written to the output starting at index ``start`` (per axis).
    Blocks are cut at the multiples of ``grid`` in *output* coordinates, so
    each block is a whole shard (or chunk) except for the pieces at the two
    ends of the region. Writing a block that is not aligned would make zarr
    read, modify and rewrite the shards it straddles.

    Parameters
    ----------
    arr : dask.array.Array
        Data to be stored.
    start : tuple of int
        Index in the output array of ``arr``'s first element, per axis.
    grid : tuple of int
        Shard shape (or chunk shape if there are no shards) of the output.

    Returns
    -------
    dask.array.Array
        ``arr`` rechunked along the grid.
    """
    chunks = {}
    for axis, (first, step) in enumerate(zip(start, grid)):
        pos, end, sizes = first, first + arr.shape[axis], []
        while pos < end:
            nxt = min((pos // step + 1) * step, end)
            sizes.append(nxt - pos)
            pos = nxt
        chunks[axis] = tuple(sizes)
    return arr.rechunk(chunks)


def _clip_range(
    bounds: Tuple[Optional[int], Optional[int]], size: int, axis: str
) -> Tuple[int, int]:
    """Clip optional ``(lo, hi)`` bounds to ``[0, size)``.

    Raises
    ------
    ValueError
        If nothing of the axis is left.
    """
    lo = 0 if bounds[0] is None else int(bounds[0])
    hi = size if bounds[1] is None else int(bounds[1])
    lo, hi = max(lo, 0), min(hi, size)
    if hi <= lo:
        raise ValueError(
            f"the {axis} range {tuple(bounds)} leaves nothing of the "
            f"mosaic ({axis} size {size} at this layer)"
        )
    return lo, hi


def _layout(
    coords: str,
    tile_paths: List[str],
    channel: str,
    dz_as_shear_z: bool,
    layer: int = 0,
    dz_as_offset: bool = False,
    per_chunk: bool = False,
) -> Tuple[List[int], List[int], float]:
    """Y positions, z origins and z shear of the chunks of one channel.

    Chunk ``i`` starts at ``round(i * y_offset)``. By default all z origins are
    0; with ``dz_as_offset`` chunk ``i`` starts at z = ``round(i * dz)`` (the
    chunks are rigidly shifted, not sheared), and with ``dz_as_shear_z`` ``dz``
    becomes ``shear_z = -dz / y_offset``. The registration YAML is in
    full-resolution pixels; on ``layer`` the positions are divided by
    ``2 ** layer`` (``shear_z`` is a ratio and does not change).

    Parameters
    ----------
    coords : str
        ``register_chunks`` YAML of the channel.
    tile_paths : list of str
        Chunk folders of the channel.
    channel : str
        Channel name (for messages).
    dz_as_shear_z : bool
        Apply ``dz`` as a z shear.
    layer : int, default=0
        Pyramid level.
    dz_as_offset : bool, default=False
        Apply ``dz`` as a z offset between consecutive chunks.
    per_chunk : bool, default=False
        Use each chunk's own ``chunk_positions`` (from ``register_chunks_sift
        --all_pairs``) instead of ``i * y_offset`` and ``i * dz``. With
        ``dz_as_shear_z`` the z shear is the fitted slope of their z against y.

    Returns
    -------
    positions_y, positions_z : list of int
        In pixels of ``layer``.
    shear_z : float
    """
    n = len(tile_paths)
    positions_y, dz = load_tile_positions(coords, n)
    shear_z = 0.0
    if per_chunk:
        with open(coords) as f:
            listed = (yaml.safe_load(f) or {}).get("chunk_positions")
        if not listed:
            raise KeyError(
                f"{coords} has no chunk_positions: run register_chunks_sift with "
                "--all_pairs"
            )
        table = {int(e["chunk"]): e for e in listed}
        numbers = [chunk_number(p) for p in tile_paths]
        gone = [c for c in numbers if c not in table]
        if gone:
            raise ValueError(f"{coords} has no position for chunks {gone}")
        y0, z0 = table[numbers[0]]["y"], table[numbers[0]]["dz"]
        scale = 2**layer
        positions_y = [int(round((table[c]["y"] - y0) / scale)) for c in numbers]
        positions_z = (
            [int(round((table[c]["dz"] - z0) / scale)) for c in numbers]
            if dz_as_offset and not dz_as_shear_z
            else [0] * n
        )
        if dz_as_shear_z:
            # one z tilt for the whole mosaic: slope of the chunks' z against y
            ys = np.array([table[c]["y"] - y0 for c in numbers], dtype=float)
            zs = np.array([table[c]["dz"] - z0 for c in numbers], dtype=float)
            slope = float(np.polyfit(ys, zs, 1)[0]) if n > 1 else 0.0
            shear_z = -slope
            print(
                f"channel {channel}: z drift {slope:.6f} px per y px over {n} "
                f"chunks -> shear_z = {shear_z:.6f}"
            )
        n_avg = sum(not table[c]["own"] for c in numbers[1:])
        print(
            f"channel {channel}: per-chunk positions ({n_avg} of {n - 1} steps from "
            "the average)"
        )
        return positions_y, positions_z, shear_z
    if dz_as_shear_z:
        with open(coords) as f:
            y_offset = float(yaml.safe_load(f)["weighted_average"]["y_offset"])
        shear_z = -dz / y_offset
        print(
            f"channel {channel}: dz = {dz:.3f} px over y_offset "
            f"{y_offset:.2f} px -> shear_z = {shear_z:.6f}"
        )
    elif abs(dz) > 0.5 and not dz_as_offset:
        print(
            f"channel {channel}: NOTE dz = {dz:.2f} px is not applied "
            "(dz_as_shear_z=False, dz_as_offset=False)"
        )
    scale = 2**layer
    positions_z = [0] * n
    if dz_as_offset:
        positions_z = [int(round(i * dz / scale)) for i in range(n)]
        print(
            f"channel {channel}: dz = {dz:.3f} px applied as a z offset of "
            f"{dz / scale:.3f} px (layer {layer}) per chunk"
        )
    return [int(round(y / scale)) for y in positions_y], positions_z, shear_z


def _parse_sigma_um(text: Union[str, float]) -> Tuple[float, float, float]:
    """``"Z,Y,X"`` (or one number) in micrometres -> three non-negative floats."""
    try:
        v = [float(t) for t in str(text).split(",")]
    except ValueError:
        v = []
    if len(v) == 1:
        v = v * 3
    if len(v) != 3 or any(x < 0 for x in v):
        raise ValueError(
            "projection_highpass_um must be one number or 'Z,Y,X' "
            f"(micrometres, >= 0), got {text!r}"
        )
    return v[0], v[1], v[2]


def corrected_tile(
    vol: da.Array, noise: np.ndarray, scaler: np.ndarray, shear_x: float, shear_z: float
) -> da.Array:
    """Lazily correct and shear a whole chunk.

    Parameters
    ----------
    vol : dask.array.Array
        Cropped, flipped raw chunk, shape (Z, Y, X).
    noise : numpy.ndarray
        Background map, shape (Z, Y).
    scaler : numpy.ndarray
        Multiplier map, shape (Z, Y).
    shear_x : float
        x shift per z step (>= 0).
    shear_z : float
        z shift per y step; negative values shift z towards smaller values with
        increasing y, and the chunk is padded so that z starts at 0.

    Returns
    -------
    dask.array.Array
        uint16 array of shape ``sheared_shape(vol.shape, ...)``; computing it
        runs ``(vol - noise).clip(0) * scaler``, then the shear (nearest
        neighbour). Nothing is read until it is computed.
    """
    corrected = apply_corrections(vol, noise, scaler)
    if shear_z >= 0:
        return shear_volume(corrected, shear_x, shear_z)
    # negative z shear: shear x first (it needs the original z), then flip z,
    # shear by |shear_z| and flip back
    corrected = shear_volume(corrected, shear_x, 0.0)
    return shear_volume(corrected[::-1], 0.0, -shear_z)[::-1]


def _weights(scaler: np.ndarray, shear_z: float, z_out: int) -> np.ndarray:
    """``sheared_weights`` that also accepts a negative ``shear_z``."""
    if shear_z >= 0:
        return sheared_weights(scaler, shear_z, z_out)
    return sheared_weights(scaler[::-1], -shear_z, z_out)[::-1]


def _stitch_bands(
    first_band: int,
    n: int,
    sy: int,
    z_out: int,
    mosaic: Tuple[int, int, int],
    window: Tuple[int, int, int, int],
    grid: Tuple[int, ...],
    target: object,
    client: object,
    positions_y: List[int],
    z_origin: List[int],
    tile_paths: List[str],
    open_tile,
    raw_shape: Tuple[int, int, int],
    chunk_maps,
    shear_x: float,
    shear_z: float,
    ckpt: str,
    signature: dict,
    parallel_bands: int,
    build_tile=None,
    ramp: str = "cosine",
) -> None:
    """Write the mosaic band by band, a band being one row of shards.

    Every band is the lazy join (along y) of the mosaic rows it covers: for each
    chunk its blended overlap with the previous chunk and its own rows (a gap
    between chunks is zeros). It is cut along the shard grid and stored in one
    ``da.store``, so every shard is written once. Up to ``parallel_bands`` bands
    run at the same time; the checkpoint records the last band of the finished
    prefix.

    Parameters
    ----------
    first_band : int
        Band to start from (earlier ones are already written).
    n : int
        Number of chunks.
    sy : int
        Chunk height in y.
    z_out : int
        Chunk depth in z after the shear.
    mosaic : tuple of int
        Full mosaic shape (Z, Y, X).
    window : tuple of int
        ``(y0, y1, x0, x1)`` part of the mosaic that is written.
    grid : tuple of int
        Shard (or chunk) shape of the output.
    target : object
        Zarr array to store into.
    client : object
        Dask client.
    positions_y, z_origin : list of int
        y start and z origin of every chunk in the mosaic.
    tile_paths : list of str
        Chunk folders.
    open_tile : callable
        ``path -> dask array`` of a chunk as stitched.
    raw_shape : tuple of int
        Expected chunk shape (Z, Y, X).
    chunk_maps : callable
        ``index -> (noise, scaler, weights)`` of a chunk.
    shear_x, shear_z : float
        Shears of the skew correction.
    ckpt : str
        Checkpoint path.
    signature : dict
        Checkpoint signature.
    parallel_bands : int
        Bands in flight at the same time.
    build_tile : callable, optional
        ``index -> (data, weights)`` replacing the default chunk builder (used
        for channel registration).
    ramp : str, default="cosine"
        Blend ramp shape.
    """
    y0, y1, x0, x1 = window
    gy = int(grid[1])
    n_bands = -(-(y1 - y0) // gy)

    # which rows come from where: (first row, end row, kind, chunk, overlap_prev)
    segments = []
    for k in range(n):
        ystart = positions_y[k]
        overlap_prev = max(sy - (ystart - positions_y[k - 1]), 0) if k > 0 else 0
        overlap_next = max(sy - (positions_y[k + 1] - ystart), 0) if k < n - 1 else 0
        if overlap_prev + overlap_next > sy:
            raise ValueError(
                f"chunk {k}: overlaps ({overlap_prev} + "
                f"{overlap_next}) exceed the chunk height {sy}"
            )
        for kind, a, b in (
            ("blend", ystart, ystart + overlap_prev),
            ("own", ystart + overlap_prev, ystart + sy - overlap_next),
        ):
            a, b = max(a, y0), min(b, y1)
            if b > a:
                segments.append((a, b, kind, k, overlap_prev))

    tiles: dict = {}

    def tile(k: int) -> Tuple[da.Array, np.ndarray]:
        """Corrected, sheared chunk ``k`` (lazy) and its blend weights."""
        if k not in tiles:
            if build_tile is not None:
                tiles[k] = build_tile(k)
                return tiles[k]
            raw = open_tile(tile_paths[k])
            if raw.shape != raw_shape:
                raise ValueError(
                    f"{os.path.basename(tile_paths[k])} has shape "
                    f"{raw.shape}, expected {raw_shape}"
                )
            noise, scaler, weights = chunk_maps(k)
            tiles[k] = (corrected_tile(raw, noise, scaler, shear_x, shear_z), weights)
        return tiles[k]

    def zeros(rows: int) -> da.Array:
        return da.zeros(
            (mosaic[0], rows, x1 - x0),
            dtype=np.uint16,
            chunks=(mosaic[0], rows, x1 - x0),
        )

    def band_array(band: int) -> Tuple[da.Array, str]:
        lo, hi = y0 + band * gy, min(y0 + (band + 1) * gy, y1)
        pieces, row, used = [], lo, []
        for a, b, kind, k, overlap_prev in segments:
            a, b = max(a, lo), min(b, hi)
            if b <= a:
                continue
            if a > row:
                pieces.append(zeros(a - row))
            ystart, zstart = positions_y[k], z_origin[k]
            cur, cur_w = tile(k)
            if kind == "blend":
                prev, prev_w = tile(k - 1)
                blended = blend_overlap(
                    prev,
                    cur,
                    prev_w,
                    cur_w,
                    z_origin[k - 1],
                    zstart,
                    mosaic[0],
                    overlap_prev,
                    ramp,
                )
                pieces.append(blended[:, a - ystart : b - ystart, x0:x1])
            else:
                own = cur[:, a - ystart : b - ystart, x0:x1]
                if zstart > 0 or zstart + z_out < mosaic[0]:
                    # same z extent as the other pieces; nothing else lies in
                    # these rows, so the padding is zeros, as in the empty output
                    own = da.pad(
                        own, ((zstart, mosaic[0] - zstart - z_out), (0, 0), (0, 0))
                    )
                pieces.append(own)
            row = b
            if k not in used:
                used.append(k)
        if row < hi:
            pieces.append(zeros(hi - row))
        data = pieces[0] if len(pieces) == 1 else da.concatenate(pieces, axis=1)
        label = f"chunks {min(used) + 1}..{max(used) + 1}" if used else "no chunk"
        return data, label

    pending: List[Tuple[int, list]] = []

    def finish_oldest() -> None:
        band, futures = pending.pop(0)
        print(f"  waiting for band {band + 1}/{n_bands}", flush=True)
        progress(futures, notebook=False, interval="10s")
        for fut in futures:
            fut.result()
        print(flush=True)
        _write_checkpoint(ckpt, signature, band, gy)

    for band in range(first_band, n_bands):
        data, label = band_array(band)
        start = band * gy
        data = _aligned_rechunk(data, (0, start, 0), grid)
        region = (
            slice(0, mosaic[0]),
            slice(start, start + data.shape[1]),
            slice(0, x1 - x0),
        )
        stores = da.store([data], [target], regions=[region], lock=True, compute=False)
        futures = client.compute(
            list(stores) if isinstance(stores, (list, tuple)) else [stores]
        )
        print(
            f"band {band + 1}/{n_bands}: rows {start}:{start + data.shape[1]} from "
            f"{label} ({len(pending)} other band(s) in flight)",
            flush=True,
        )
        pending.append((band, futures))
        while len(pending) >= max(1, int(parallel_bands)):
            finish_oldest()
    while pending:
        finish_oldest()


def stitch_channel(
    tile_paths: List[str],
    channel: str,
    crop: Crop,
    vertical_flip: bool,
    shear_x: float,
    shear_z: float,
    positions_y: List[int],
    positions_z: List[int],
    corrections_dir: str,
    out_dir: str,
    voxel_size: List[float],
    zarr_config: ZarrConfig,
    layer: int = 0,
    y_range: Tuple[Optional[int], Optional[int]] = (None, None),
    x_range: Tuple[Optional[int], Optional[int]] = (None, None),
    memory_gb: int = 128,
    parallel_bands: int = 2,
    x_tolerance: int = 64,
    registered: Optional[RegisteredChannel] = None,
    blend_ramp: str = "cosine",
) -> None:
    """Stitch all chunks of one channel into an OME-Zarr mosaic, lazily.

    Parameters
    ----------
    tile_paths : list of str
        Chunk ``.ome.zarr`` folders in acquisition order.
    channel : str
        Channel name.
    crop : tuple
        ``(z_start, z_end, y_start, y_end)`` stitching crop. With ``registered``:
        the channel's split crop (y range, z None = all z).
    vertical_flip : bool
        Flip each chunk along z.
    shear_x : float
        x shift per z step (>= 0).
    shear_z : float
        z shift per y step (may be negative).
    positions_y : list of int
        y start of every chunk in the mosaic, increasing.
    positions_z : list of int
        z origin of every *sheared* chunk in the mosaic (their minimum is
        moved to 0). This is the final placement, shear included.
    corrections_dir : str
        Folder with the ``create_corrections`` output.
    out_dir : str
        Output ``.ome.zarr`` folder of this channel.
    voxel_size : list of float
        Voxel size in z, y, x order (already reversed).
    zarr_config : ZarrConfig
        Zarr storage configuration.
    layer : int, default=0
        Pyramid level of the raw chunks to stitch (0 = full resolution). The
        crop is scaled to it; ``positions_y``/``positions_z``, the corrections
        and ``voxel_size`` must already be for this level.
    y_range, x_range : tuple of int or None
        ``(lo, hi)`` window of the mosaic to write, in pixels of ``layer``
        (``hi`` exclusive; None leaves that side open). Values are clipped to
        the mosaic. Only the window is written; the output array has its size.
    memory_gb : int, default=128
        Memory for this process and its dask workers together (see ``start_dask``).
    parallel_bands : int, default=2
        How many bands are computed and written at the same time.
    x_tolerance : int, default=64
        A chunk whose x length differs from the first chunk's by at most this many
        full-resolution pixels (and whose z and y agree) is zero-padded or cut to
        the first chunk's length, with a warning. 0 requires identical shapes.
        Not used with ``registered``.
    blend_ramp : {"cosine", "linear", "step"}, default="cosine"
        Shape of the blend across each overlap (see ``blending.ramp_weights``).
    registered : RegisteredChannel, optional
        Register the channel to the reference channel (in development): chunks
        are split, flipped, corrected with this channel's ``splitCrop`` maps and
        resampled once by the registration combined with the skew shears.

    Notes
    -----
    Progress is checkpointed after every band in
    ``{out_dir}.stitch_checkpoint.json`` and resumed from there.

    Raises
    ------
    ValueError
        If the position lists do not match the tiles, ``shear_x`` is negative,
        chunk positions do not increase, chunk shapes differ, the overlaps with
        the previous and next chunk exceed the chunk height, or a y or x range
        leaves nothing of the mosaic.
    FileNotFoundError
        If a correction file is missing.
    """
    n = len(tile_paths)
    if not (len(positions_y) == len(positions_z) == n):
        raise ValueError(
            f"{n} tiles but {len(positions_y)} y positions and "
            f"{len(positions_z)} z positions"
        )
    steps = np.diff(positions_y)
    if n > 1 and steps.min() <= 0:
        raise ValueError("chunk positions must increase")

    def open_tile_exact(path: str) -> da.Array:
        return crop_and_flip(
            open_tile_array(path, layer, block=DASK_BLOCK),
            crop,
            vertical_flip,
            layer,
            path,
        )

    raw_shape = open_tile_exact(tile_paths[0]).shape
    split_shape = raw_shape
    if registered is not None:
        raw_shape = registered.ref_shape  # the geometry of the reference channel
    x_tol = max(1, int(x_tolerance) >> layer) if x_tolerance > 0 else 0
    warned_x: set = set()

    def open_tile(path: str) -> da.Array:
        """Chunk as stitched; its x length is matched to the first chunk's if the
        difference is within ``x_tol`` (z and y must agree).
        """
        arr = open_tile_exact(path)
        dx = arr.shape[2] - raw_shape[2]
        if dx != 0 and arr.shape[:2] == raw_shape[:2] and abs(dx) <= x_tol:
            if path not in warned_x:
                warned_x.add(path)
                print(
                    f"  WARNING: {os.path.basename(path)} has x length "
                    f"{arr.shape[2]}, the first chunk {raw_shape[2]}: "
                    + (
                        "zeros added at the end of x"
                        if dx < 0
                        else "the last x columns are cut"
                    ),
                    flush=True,
                )
            if dx < 0:
                arr = da.pad(
                    arr, ((0, 0), (0, 0), (0, -dx)), mode="constant", constant_values=0
                )
            else:
                arr = arr[:, :, : raw_shape[2]]
        return arr

    sz, sy, sx = raw_shape
    z_out, _, x_out = sheared_shape(raw_shape, shear_x, abs(shear_z))

    def reg_for(index: int) -> ChannelRegistration:
        """Channel registration of one chunk (moved to its windows if needed).

        A registration made on the whole split crop maps frame to frame; with the
        chunks cut to their windows (rows ``o_mov`` of this channel's frame, ``o_ref``
        of the reference's) the translation becomes ``t - o_ref e_z + A e_z o_mov``.
        """
        reg = registered.reg
        if registered.ref_window_rows is None or bright_z_size() is None:
            return reg
        o_mov = window_rows(tile_paths[index], crop, vertical_flip, layer, 1).start
        o_ref = registered.ref_window_rows[chunk_number(tile_paths[index])]
        ez = np.array([1.0, 0.0, 0.0])
        shift = -o_ref * ez + reg.matrix @ ez * o_mov
        return replace(reg, translation=reg.translation + shift)

    def chunk_maps(index: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Noise map, scaler map and blend confidence of one chunk."""
        noise, scaler = load_corrections(corrections_dir, channel)
        if corrections_whole_z() and bright_z_size() is not None:
            # maps of the whole z crop: keep the rows of this chunk's window
            n_rows = split_shape[0] if registered is not None else sz
            rows = window_rows(tile_paths[index], crop, vertical_flip, layer, n_rows)
            start = rows.start
            if start < 0 or rows.stop > scaler.shape[0]:
                raise ValueError(
                    f"corrections for channel {channel} have {scaler.shape[0]} z "
                    f"rows, the window of chunk {index} is rows {start}:"
                    f"{rows.stop}; make them on the whole z crop "
                    f"(without LINC_LSM_BRIGHT_Z) at layer {layer}"
                )
            noise = noise[rows]
            scaler = scaler[rows]
        if registered is not None:
            if noise.shape != split_shape[:2] or scaler.shape != split_shape[:2]:
                raise ValueError(
                    f"corrections for channel {channel} have shape {noise.shape}, "
                    f"but the split chunks at layer {layer} are (Z, Y)="
                    f"{split_shape[:2]}; run create_corrections with "
                    f"layer={layer} and crop_kind=splitCrop"
                )
            return (
                noise,
                scaler,
                registered_weights(
                    sheared_weights(scaler, 0.0, scaler.shape[0]),
                    reg_for(index),
                    shear_x,
                    shear_z,
                    raw_shape,
                    (z_out, sy, x_out),
                ),
            )
        if noise.shape != (sz, sy) or scaler.shape != (sz, sy):
            raise ValueError(
                f"corrections for channel {channel} have shape {noise.shape}, "
                f"but chunks at layer {layer} are (Z, Y)=({sz}, {sy}); run "
                f"create_corrections with layer={layer}"
            )
        return noise, scaler, _weights(scaler, shear_z, z_out)

    def build_registered(index: int) -> Tuple[da.Array, np.ndarray]:
        """Registered, sheared chunk ``index`` (lazy) and its blend weights."""
        raw = open_tile_exact(tile_paths[index])
        if raw.shape[:2] != split_shape[:2]:
            raise ValueError(
                f"{os.path.basename(tile_paths[index])} has shape "
                f"{raw.shape}, expected (Z, Y) = {split_shape[:2]}"
            )
        noise, scaler, weights = chunk_maps(index)
        data = register_tile(
            apply_corrections(raw, noise, scaler),
            reg_for(index),
            shear_x,
            shear_z,
            raw_shape,
            (z_out, sy, x_out),
            (min(z_out, DASK_BLOCK[0]), sy, min(x_out, DASK_BLOCK[2])),
        )
        return data, weights

    if n > 1 and steps.max() > sy:
        print(
            f"  WARNING: gap between chunks ({steps.max()} > chunk height {sy}); "
            "the gap is left empty"
        )

    z_origin = [int(z) - int(min(positions_z)) for z in positions_z]
    mosaic = (z_out + max(z_origin), positions_y[-1] + sy, x_out)
    y0, y1 = _clip_range(y_range, mosaic[1], "y")
    x0, x1 = _clip_range(x_range, mosaic[2], "x")
    fullshape = (mosaic[0], y1 - y0, x1 - x0)
    windowed = fullshape != mosaic
    print(
        f"channel {channel}: {n} chunks, chunk (Z,Y,X)={raw_shape}, mosaic {mosaic}"
        + (f"; writing y {y0}:{y1}, x {x0}:{x1} -> {fullshape}" if windowed else "")
    )

    signature = {
        "tiles": [os.path.basename(p) for p in tile_paths],
        "positions_y": [int(y) for y in positions_y],
        "z_origin": z_origin,
        "shape": list(fullshape),
        "shear": [float(shear_x), float(shear_z)],
        # kept so checkpoints of earlier runs stay valid
        "per_chunk_corrections": False,
        "mode": "bands",
    }
    if registered is not None:
        signature["registration"] = {
            "matrix": registered.reg.matrix.round(9).tolist(),
            "translation": registered.reg.translation.round(6).tolist(),
            "origin": [round(float(v), 6) for v in registered.reg.origin],
            "order": int(registered.reg.order),
            "ref_shape": list(raw_shape),
            "split_shape": list(split_shape),
        }
        if registered.ref_window_rows is not None:  # keeps earlier checkpoints valid
            signature["registration"]["whole_z_windows"] = True
        print(
            f"channel {channel}: {describe(registered.reg)}; split chunk "
            f"{split_shape} -> reference geometry {raw_shape}"
        )
    if windowed:
        signature["window"] = [y0, y1, x0, x1]
    if blend_ramp != "linear":  # keeps checkpoints of earlier linear runs
        signature["blend_ramp"] = blend_ramp
    ckpt = _checkpoint_path(out_dir)
    state = _read_checkpoint(ckpt, signature)
    if state is not None and not os.path.isdir(out_dir):
        state = None
    if state is not None and state["done"]:
        print(f"channel {channel}: already stitched (checkpoint {ckpt}); skipping")
        return

    group = array = None
    if state is not None:
        group = ZarrPythonGroup.open(out_dir, mode="r+")
        array = group["0"]
        if state.get("band_rows") != int((array.shards or array.chunks)[1]):
            print("  the shard height changed since the checkpoint; starting over")
            state, group, array = None, None, None

    if state is None:
        # fresh start: discard any partial output of an unfinished earlier run
        shutil.rmtree(out_dir, ignore_errors=True)
        if os.path.exists(ckpt):
            os.remove(ckpt)
        group = ZarrPythonGroup.from_config(out_dir, zarr_config)
        array = group.create_array(
            "0", shape=fullshape, zarr_config=zarr_config, dtype=np.uint16
        )
        start = 0
    else:
        start = int(state["last_band"]) + 1
        print(
            f"channel {channel}: resuming after band {start - 1} "
            f"({start} band(s) written)"
        )

    # dask pickles the store target to its workers; hand them the plain zarr
    # array (a wrapper with a recursive __getattr__ cannot be unpickled)
    target = getattr(array, "_array", array)

    grid = tuple(int(g) for g in (array.shards or array.chunks))
    block = [min(g, n) for g, n in zip(grid, fullshape)]
    block_gib = float(np.prod(block)) * 2 / 2**30  # uint16
    # a store task holds the block and the pieces it is merged from, plus the
    # float32 working copy of the raw chunk pieces and of the blended overlap rows
    task_gb = 4.0 * block_gib + 0.5
    client = start_dask(
        memory_gb, task_gb=task_gb, reserve_gb=max(2.0, 0.1 * memory_gb)
    )
    try:
        _stitch_bands(
            start,
            n,
            sy,
            z_out,
            mosaic,
            (y0, y1, x0, x1),
            grid,
            target,
            client,
            positions_y,
            z_origin,
            tile_paths,
            open_tile,
            raw_shape,
            chunk_maps,
            shear_x,
            shear_z,
            ckpt,
            signature,
            parallel_bands,
            build_registered if registered is not None else None,
            blend_ramp,
        )
        group.generate_pyramid(levels=zarr_config.levels)
        group.write_ome_metadata(axes=["z", "y", "x"], space_scale=voxel_size)
        _write_checkpoint(
            ckpt, signature, -(-(y1 - y0) // grid[1]) - 1, grid[1], done=True
        )
    finally:
        client.close()


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------

stitch_chunks = cyclopts.App(name="stitch_chunks", help_format="markdown")
lsm.command(stitch_chunks)


@stitch_chunks.default
@autoconfig
def stitch_chunks(
    input_path: str,
    yaml_path: str,
    camera_id: int,
    slice_number: int,
    coords_path: str,
    corrections_dir: str,
    *,
    voxel_size: List[float] = [1, 1, 1],
    memory_gb: int = 128,
    all_chunks: bool = False,
    dz_as_shear_z: bool = False,
    dz_as_offset: bool = False,
    per_chunk_registration: bool = False,
    restart: bool = False,
    parallel_bands: int = 2,
    x_tolerance: int = 64,
    projections: bool = True,
    projections_dir: Optional[str] = None,
    projection_z_crop: str = "0,0",
    projection_z_range: str = "",
    projection_kinds: str = "max,min",
    projection_fraction: float = 0.1,
    projection_highpass_um: str = "10,20,20",
    blend_ramp: str = "step",
    channel_registration: Optional[str] = None,
    reference_channel: str = "488",
    reference_camera_id: int = 2,
    registration_order: int = 1,
    layer: int = 0,
    min_x: Optional[int] = None,
    max_x: Optional[int] = None,
    min_y: Optional[int] = None,
    max_y: Optional[int] = None,
    general_config: Optional[GeneralConfig] = None,
    zarr_config: Optional[ZarrConfig] = None,
) -> None:
    """Stitch the chunks of one slice and camera into blended OME-Zarr mosaics.

    Parameters
    ----------
    input_path : str
        Folder with the chunk ``*.ome.zarr`` folders. If the register_chunks
        YAML lists ``chunks`` (and ``all_chunks`` is False), only those
        (matched by file name) are stitched, in that order; otherwise all
        chunks of the camera, sorted.
    yaml_path : str
        Scan metadata YAML (crop definitions, flip, skew).
    camera_id : int
        Camera to stitch (1 or 2). Every channel of the camera is written.
    slice_number : int
        Physical slice number (selects the config epoch).
    coords_path : str
        YAML written by ``register_chunks``. May contain ``{channel}``, which is
        replaced by each channel's name, so that every channel uses its own
        registration (e.g. ``registration/slice060_{channel}.yaml``).
    corrections_dir : str
        Folder written by ``create_corrections``.
    voxel_size : list of float
        Voxel size in x, y, z (microns) for the output metadata.
    memory_gb : int, default=128
        Total memory, in GB, that this process and its dask workers may use
        together (a tenth, at least 2 GB, is kept for this process). Worker
        threads are reduced if tasks writing one shard could not all fit, so
        a smaller shard size allows more threads.
    parallel_bands : int, default=2
        How many bands (rows of shards) are computed and written at the same time.
    x_tolerance : int, default=64
        A chunk whose x length differs from the first chunk's by at most this many
        full-resolution pixels (and whose z and y lengths agree) is padded with zeros
        at the end of x, or cut, to the first chunk's length, with a warning
        (e.g. 45198 instead of 45204 columns). 0 requires identical shapes.
    all_chunks : bool, default=False
        Stitch every chunk of the camera (sorted), ignoring the ``chunks`` list
        in the register_chunks YAML. Use it when the registration was run on a
        subset of the chunks; positions are still ``round(i * y_offset)``.
    dz_as_shear_z : bool, default=False
        If False, ``weighted_average.dz`` from register_chunks is not applied.
        If True, it is applied as a z shear of every chunk instead of as
        offsets between chunks: ``shear_z = -dz / y_offset`` (z shift per y
        step), with all chunk z offsets left at 0. A chunk's rows then move
        in z by ``dz`` over one chunk step, which removes the z drift measured
        between neighbouring chunks.
    dz_as_offset : bool, default=False
        If True, ``weighted_average.dz`` is applied as a rigid z offset between
        consecutive chunks: chunk ``i`` starts at z = ``round(i * dz)`` and is
        not sheared. The mosaic grows in z to hold the shifted chunks. Cannot
        be combined with ``dz_as_shear_z``.
    per_chunk_registration : bool, default=False
        Place every chunk by its own registration (``chunk_positions`` of the YAML
        written by ``register_chunks_sift --all_pairs``) instead of ``i * y_offset``
        and ``i * dz``. Use with ``dz_as_offset``.
    restart : bool, default=False
        Ignore any checkpoints and rewrite every channel from scratch.
    projections : bool, default=True
        After a channel is stitched, write its maximum and minimum intensity
        projection over z as TIFFs (see the module docstring). Projections that
        already exist are skipped, also when the stitch itself was already done.
    projections_dir : str, optional
        Where the projection TIFFs go; default ``{out}/projections``.
    projection_kinds : str, default="max,min"
        Comma separated projections to write (see the ``projections`` module):
        ``max`` = mean of the brightest ``projection_fraction`` of a z column minus
        its median, ``min`` = median minus the mean of the dimmest
        ``projection_fraction``, ``minrel`` = ``min`` on the relative deviation
        ``(v - background) / background``; computed on the 3-D high-pass filtered
        volume. Each is a 2-D OME-Zarr ``slice{NNN}_{channel}_{kind}.ome.zarr``.
    projection_fraction : float, default=0.1
        Share of the voxels of a z column that the extreme mean uses.
    projection_highpass_um : str, default="10,20,20"
        Sigma of the 3-D Gaussian high-pass filter applied before the projections,
        in micrometres, as ``"Z,Y,X"`` (or one number for all axes); ``"0"`` = no
        filter. An axis whose sigma is below 0.3 voxel is not filtered.
    projection_z_crop : str, default="0,0"
        ``"START,END"``: z planes (full-resolution pixels) left out at the start
        and end of z for the projections only. Existing projection TIFFs are not
        recomputed, so delete them to apply a new crop.
    projection_z_range : str, default=""
        ``"START,STOP"``: z planes (full-resolution pixels, STOP exclusive) kept
        for the projections only; replaces ``projection_z_crop`` when set. At
        pyramid level ``layer`` the planes are ``START/2**layer`` to
        ``STOP/2**layer`` of the stitched volume (e.g. 600,1000 = planes 150-249
        at layer 2).
    blend_ramp : {"cosine", "linear", "step"}, default="step"
        Mix of the two chunks across an overlap: ``step`` (no blend: previous
        chunk up to the midpoint of the overlap, then the new one), a raised
        cosine, or linear. Resuming with another ramp starts again.
    channel_registration : str, optional
        In development, does not work yet. Register every channel to
        ``reference_channel`` while stitching. Path with ``{channel}`` of YAML
        files giving the channel -> reference registration in (z, y, x) order and
        full-resolution voxels: ``affine`` (4 x 4), or ``matrix`` (3 x 3) and
        ``translation`` (3). Each channel is split with its ``splitCrop``, flipped,
        corrected with its own maps (``create_corrections --crop_kind splitCrop``)
        and resampled once into the reference channel's stitching crop. Chunk
        positions and output size are the reference channel's: ``coords_path`` is
        read for ``reference_channel`` and all chunks are stitched.
    reference_channel : str, default="488"
        Channel the others are registered to; it keeps its place (identity).
    reference_camera_id : int, default=2
        Camera of ``reference_channel``.
    registration_order : int, default=1
        Interpolation order (0 nearest, 1 linear) of the registered data. A
        registration that is only an integer translation (the reference channel)
        always uses nearest neighbour, which is exact.
    layer : int, default=0
        Pyramid level of the raw chunks to stitch (0 = full resolution), for
        quick low-resolution test runs. Everything is scaled to the level: the
        registration positions (``/ 2**layer``), the output voxel size
        (``* 2**layer``) and the crops. ``corrections_dir`` must come from
        ``create_corrections`` with the same ``layer``, and ``out`` should be
        a different folder from the full-resolution output.
    min_x, max_x, min_y, max_y : int, optional
        Write only this window of the mosaic: pixels ``min <= index < max`` in
        full-resolution units of the mosaic frame (the same units as the
        register_chunks offsets; divided by ``2**layer`` for a lower ``layer``).
        Leave a bound out to keep that side open. y is the stitching axis; x is
        the x of the sheared mosaic. The output array is only as large as the
        window, chunks that lie outside the y range are not read, and the data
        equal the same slice of the full mosaic. The output's origin is not
        recorded in the metadata, and a different window starts a new stitch
        (checkpoints include the window). z is not cropped.
    general_config : GeneralConfig
        Output configuration; ``out`` is the output folder.
    zarr_config : ZarrConfig
        Zarr storage configuration (chunking, pyramid levels, ...).

    Raises
    ------
    ValueError
        If ``general_config.out`` is not set, no chunks are found, or the
        chunks and the register_chunks result disagree, a bound is negative,
        ``min`` is not below ``max``, or the window leaves nothing of the mosaic.
    FileNotFoundError
        If a listed chunk or a correction file is missing.
    """
    if general_config is None or not getattr(general_config, "out", None):
        raise ValueError("general_config.out (the output folder) is required")
    voxel_size = [float(v) * 2**layer for v in reversed(voxel_size)]
    for name, lo, hi in (("x", min_x, max_x), ("y", min_y, max_y)):
        if (lo is not None and lo < 0) or (hi is not None and hi < 0):
            raise ValueError(f"min_{name} and max_{name} must be >= 0")
        if lo is not None and hi is not None and hi <= lo:
            raise ValueError(
                f"max_{name} ({hi}) must be greater than min_{name} ({lo})"
            )

    projection_kinds = ",".join(parse_kinds(projection_kinds))
    highpass_um = _parse_sigma_um(projection_highpass_um)
    if "minrel" in projection_kinds.split(",") and not any(highpass_um):
        raise ValueError("the 'minrel' projection needs projection_highpass_um > 0")
    if not 0 < projection_fraction <= 1:
        raise ValueError(
            f"projection_fraction must be in (0, 1], got {projection_fraction}"
        )
    if dz_as_shear_z and dz_as_offset:
        raise ValueError("use either dz_as_shear_z or dz_as_offset, not both")
    if blend_ramp not in RAMP_SHAPES:
        raise ValueError(f"blend_ramp must be one of {RAMP_SHAPES}, got {blend_ramp!r}")

    def at_layer(value: Optional[int]) -> Optional[int]:
        return None if value is None else int(round(value / 2**layer))

    y_range = (at_layer(min_y), at_layer(max_y))
    x_range = (at_layer(min_x), at_layer(max_x))

    try:
        crop_start_full, crop_end_full = (
            float(v) for v in str(projection_z_crop).split(",")
        )
        if crop_start_full < 0 or crop_end_full < 0:
            raise ValueError
    except ValueError:
        raise ValueError(
            f"projection_z_crop must be 'START,END' with two numbers "
            f">= 0 (full-res px), got {projection_z_crop!r}"
        ) from None
    crop_start = int(-(-crop_start_full // (2**layer)))
    crop_end = int(-(-crop_end_full // (2**layer)))

    with open(yaml_path) as f:
        scan_parameters = yaml.safe_load(f)
    crops = get_crops(scan_parameters, camera_id, slice_number)
    flip = get_vertical_flip(scan_parameters, camera_id)
    shear_x = get_skew_shear(scan_parameters)
    channels = get_channel_names(scan_parameters, camera_id)

    registered: dict = {}
    split_crops: dict = {}
    if channel_registration:
        if registration_order not in (0, 1):
            raise ValueError("registration_order must be 0 or 1")
        ref_stitch = get_crops(scan_parameters, reference_camera_id, slice_number)[
            reference_channel
        ]
        ref_split = get_crops(
            scan_parameters,
            reference_camera_id,
            slice_number,
            kind="splitCrop",
            include_z=True,
        )[reference_channel]
        ref_flip = get_vertical_flip(scan_parameters, reference_camera_id)
        ref_tiles = discover_tile_paths(input_path, reference_camera_id)
        ref_arr = open_tile_array(ref_tiles[0], layer)
        if bright_z_size() is not None:
            # chunks are cropped to their brightest z window inside the split crop,
            # so the stitching crop is that same window (no z offset between them)
            ref_stitch = (ref_split[0], ref_split[1], ref_stitch[2], ref_stitch[3])
        ref_shape = crop_and_flip(
            ref_arr, ref_stitch, ref_flip, layer, ref_tiles[0]
        ).shape
        ref_z = (
            level_range(ref_stitch[:2], ref_arr.shape[0], layer)
            if ref_stitch[0] is not None and ref_stitch[1] is not None
            else (None, None)
        )
        ref_split_z = (
            level_range(ref_split[:2], ref_arr.shape[0], layer)
            if ref_split[0] is not None and ref_split[1] is not None
            else (None, None)
        )
        origin = reference_origin(
            level_range(ref_split[2:], ref_arr.shape[1], layer),
            level_range(ref_stitch[2:], ref_arr.shape[1], layer),
            ref_z,
            ref_arr.shape[0],
            ref_flip,
            ref_split_z,
        )
        print(
            f"registering to channel {reference_channel} (camera "
            f"{reference_camera_id}): geometry {ref_shape}, crop corner in its "
            f"split frame (z, y, x) = {origin}"
        )
        split_crops = get_crops(
            scan_parameters, camera_id, slice_number, kind="splitCrop", include_z=True
        )
        ref_rows = None
        if channel_reg_whole_z() and bright_z_size() is not None:
            # registrations on the whole split crop: where each reference chunk's
            # window sits in its frame (the stitch moves the affines to the windows)
            ref_rows = {
                chunk_number(p): window_offset(
                    p, ref_split, ref_split[:2], ref_flip, bright_z_size()
                ) // 2**layer
                for p in ref_tiles
            }
            print("  channel registrations on the whole z crop, moved to the windows")
        for channel in channels:
            if channel == reference_channel and camera_id == reference_camera_id:
                matrix, translation = np.eye(3), np.zeros(3)
            else:
                matrix, translation = load_channel_registration(
                    channel_registration.format(channel=channel)
                )
            registered[channel] = RegisteredChannel(
                ChannelRegistration(
                    matrix,
                    scale_translation(translation, layer),
                    origin,
                    registration_order,
                ),
                ref_shape,
                ref_rows,
            )
        all_chunks = True  # the reference camera's chunk list does not apply
    for channel in channels:
        if channel not in crops:
            raise KeyError(f"No stitchingCrop for channel '{channel}'")
        layout_channel = reference_channel if channel_registration else channel
        if not os.path.exists(coords_path.format(channel=layout_channel)):
            raise FileNotFoundError(
                f"No register_chunks result for channel '{layout_channel}': "
                f"{coords_path.format(channel=layout_channel)}"
            )

    for channel in channels:
        if restart:
            ckpt = _checkpoint_path(os.path.join(general_config.out, channel))
            if os.path.exists(ckpt):
                os.remove(ckpt)
        coords = coords_path.format(
            channel=reference_channel if channel_registration else channel
        )
        tile_paths = _resolve_tile_paths(input_path, camera_id, coords, all_chunks)
        positions_y, positions_z, shear_z = _layout(
            coords,
            tile_paths,
            channel,
            dz_as_shear_z,
            layer,
            dz_as_offset,
            per_chunk_registration,
        )
        crop = split_crops[channel] if channel_registration else crops[channel]
        if bright_z_size() is not None:
            # each chunk is its brightest z window and the registration (made on
            # the same windows) already places the windows: nothing to add
            print("  brightest z windows: chunks placed by their window registration")
        elif bright_z_reg_size() is not None:
            # the whole z crop is stitched with registrations made on brightest z
            # windows: put every chunk where its window was registered
            reg_crop = get_crops(
                scan_parameters, camera_id, slice_number, kind="splitCrop",
                include_z=True,
            )[channel]  # fmt: skip
            offsets = [
                window_offset(p, reg_crop, crop[:2], flip, bright_z_reg_size())
                for p in tile_paths
            ]
            print(f"  registration windows start at (full res): {offsets}")
            positions_z = [
                int(z) - int(round(o / 2**layer)) for z, o in zip(positions_z, offsets)
            ]
        stitch_channel(
            tile_paths,
            channel,
            crop,
            flip,
            shear_x,
            shear_z,
            positions_y,
            positions_z,
            corrections_dir,
            os.path.join(general_config.out, channel),
            voxel_size,
            zarr_config,
            layer,
            y_range,
            x_range,
            memory_gb,
            parallel_bands,
            x_tolerance,
            registered.get(channel),
            blend_ramp,
        )
        if projections:
            highpass_voxels = tuple(
                s_um / vs if s_um / vs >= 0.3 else 0.0
                for s_um, vs in zip(highpass_um, voxel_size)
            )
            z_start, z_end = crop_start, crop_end
            if projection_z_range:
                try:
                    r0, r1 = (float(v) for v in str(projection_z_range).split(","))
                    if not 0 <= r0 < r1:
                        raise ValueError
                except ValueError:
                    raise ValueError(
                        "projection_z_range must be 'START,STOP' (full-res px, "
                        f"0 <= START < STOP), got {projection_z_range!r}"
                    ) from None
                import zarr

                z_total = zarr.open_group(
                    os.path.join(general_config.out, channel), mode="r"
                )["0"].shape[0]
                z_start = int(-(-r0 // (2**layer)))
                z_end = max(0, z_total - int(-(-r1 // (2**layer))))
            write_projections(
                os.path.join(general_config.out, channel),
                projections_dir or os.path.join(general_config.out, "projections"),
                slice_number,
                channel,
                memory_gb,
                z_start=z_start,
                z_end=z_end,
                kinds=projection_kinds,
                fraction=projection_fraction,
                highpass_sigma=highpass_voxels,
                pixel_size=(voxel_size[1], voxel_size[2]),
            )