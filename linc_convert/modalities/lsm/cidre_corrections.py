"""Background and multiplier maps from a CIDRE fit (an alternative to percentiles).

Writes the same files as ``create_corrections`` (``{output_dir}/{channel}/{channel}_
alt_zy_{noise,scaler}.tiff``), so ``stitch_chunks --corrections_dir`` uses them
unchanged. CIDRE is fitted on frames (the (z, y) planes at evenly spread x) taken
from the reference tiles, at a coarse ``fit_layer`` to keep it fast; the smooth maps
are then resized to ``layer``. The smoothness penalty is not applied across y (the
chunk's lateral axis) unless ``curvature_axes`` says so.

Needs optix with the ``curvature_axes`` option::

    pip install git+https://github.com/jimmyjam100/optix.git@cidre-curvature-axes
"""

import os
from typing import List, Optional, Sequence, Tuple

import cyclopts
import numpy as np
import yaml

from linc_convert.modalities.lsm.cli import lsm
from linc_convert.modalities.lsm.create_corrections import _auto_reference_tiles
from linc_convert.modalities.lsm.stitching_utils.cidre_fit import (
    fit_cidre,
    frame_columns,
    upsample_maps,
)
from linc_convert.modalities.lsm.stitching_utils.corrections import (
    compute_noise_map,
    correction_paths,
)
from linc_convert.modalities.lsm.stitching_utils.io import (
    crop_and_flip,
    discover_tile_paths,
    open_tile_array,
    write_tiff,
)
from linc_convert.modalities.lsm.stitching_utils.scan_metadata import (
    Crop,
    get_channel_names,
    get_crops,
    get_vertical_flip,
)
from linc_convert.modalities.lsm.stitching_utils.tile_selection import (
    available_layer,
)

cidre_corrections = cyclopts.App(name="cidre_corrections", help_format="markdown")
lsm.command(cidre_corrections)


def collect_frames(
    tile_paths: Sequence[str],
    crop: Crop,
    flip: bool,
    layer: int,
    background_length: int,
    multiplier: float,
    frames_per_tile: int,
    min_signal: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Gather tissue frames and the median noise map of a channel over several tiles.

    Parameters
    ----------
    tile_paths : sequence of str
        Chunk folders to take frames from.
    crop : tuple
        ``(z_start, z_end, y_start, y_end)`` of the channel, full-resolution pixels.
    flip : bool
        Flip z (the camera's ``verticalFlip``).
    layer : int
        Pyramid level the frames are read at.
    background_length : int
        Trailing x columns (full-resolution pixels) the noise map is made from.
    multiplier : float
        Signal threshold multiplier.
    frames_per_tile : int
        Frames with tissue taken from every tile.
    min_signal : float
        Share of a frame's pixels that must be above the threshold.

    Returns
    -------
    frames : numpy.ndarray
        float32, shape (n, z, y).
    noise : numpy.ndarray
        float32 median noise map, shape (z, y).

    Raises
    ------
    ValueError
        If fewer than 4 frames with tissue are found.
    """
    bg = max(1, background_length // 2**layer)
    vols = []
    for path in tile_paths:
        tile = open_tile_array(path, layer, chunks=(128, 128, 128))
        vols.append(crop_and_flip(tile, crop, flip, layer, path))
    noise = np.median(np.stack([compute_noise_map(v, bg) for v in vols]), axis=0)
    frames = []
    for path, vol in zip(tile_paths, vols):
        cols = frame_columns(vol, noise, multiplier, frames_per_tile, min_signal, bg)
        print(f"    {os.path.basename(path)}: {len(cols)} tissue frames", flush=True)
        for x in cols:
            frames.append(np.asarray(vol[:, :, int(x)].compute(), dtype=np.float32))
    if len(frames) < 4:
        raise ValueError(
            "fewer than 4 frames with tissue were found: lower min_frame_signal "
            "or pick other tiles"
        )
    return np.stack(frames), noise.astype(np.float32)


@cidre_corrections.default
def cidre_corrections_cmd(
    input_path: str,
    yaml_path: str,
    camera_id: int,
    slice_number: int,
    *,
    output_dir: str,
    reference_tiles: Optional[List[int]] = None,
    auto_reference_tiles: bool = False,
    n_reference_tiles: int = 8,
    min_tissue_fraction: float = 0.9,
    edge_margin: int = 3,
    auto_scan_layer: int = 3,
    layer: int = 0,
    fit_layer: int = 2,
    frames_per_tile: int = 60,
    min_frame_signal: float = 0.3,
    background_length: int = 5000,
    zy_threshold_multiplier: float = 1.1,
    crop_kind: str = "stitchingCrop",
    max_iterations: Optional[int] = None,
    dark_source: str = "estimate",
    curvature_axes: Optional[List[int]] = None,
    max_scaler: Optional[float] = None,
    only_channel: Optional[str] = None,
    force: bool = False,
) -> None:
    """Fit CIDRE per channel and write the noise / scaler maps.

    Parameters
    ----------
    input_path : str
        Folder with the slice's ``*.ome.zarr`` chunks.
    yaml_path : str
        Scan metadata YAML (channels, crops, camera flip).
    camera_id : int
        Camera number (1 or 2).
    slice_number : int
        Physical slice number (selects the crop definitions).
    output_dir : str
        Folder of the maps (same layout as ``create_corrections``).
    reference_tiles : list of int, optional
        1-based chunk numbers CIDRE is fitted on.
    auto_reference_tiles : bool, default=False
        Pick the tiles as ``create_corrections --auto_reference_tiles`` does; used
        when ``reference_tiles`` is not given.
    n_reference_tiles, min_tissue_fraction, edge_margin, auto_scan_layer
        Settings of ``auto_reference_tiles`` (as in ``create_corrections``).
    layer : int, default=0
        Pyramid level the maps are made for (the one the stitch runs at).
    fit_layer : int, default=2
        Pyramid level CIDRE is fitted at (never finer than ``layer``); the maps are
        resized to ``layer`` afterwards.
    frames_per_tile : int, default=60
        Frames with tissue taken from every tile.
    min_frame_signal : float, default=0.3
        A frame is used if at least this share of its pixels is above the noise map
        times ``zy_threshold_multiplier``.
    background_length : int, default=5000
        Trailing x columns (full-resolution pixels) the noise map is the median of.
    zy_threshold_multiplier : float, default=1.1
        Signal threshold multiplier.
    crop_kind : {"stitchingCrop", "splitCrop"}, default="stitchingCrop"
        Region the maps cover (``splitCrop`` when the stitch registers channels).
    max_iterations : int, optional
        CIDRE iteration limit (the optix default if not given).
    dark_source : {"estimate", "noise_map"}, default="estimate"
        ``noise`` map: CIDRE's own dark, or the background measured from the last x
        columns (as ``create_corrections`` does).
    curvature_axes : list of int, optional
        Axes of the (z, y) frames in the smoothness penalty. Default ``[0]`` (z
        only: no penalty across y); ``[0, 1]`` is the usual Laplacian.
    max_scaler : float, optional
        Cap of the scaler (gain) map, applied after the maps are resized; the
        edges, where CIDRE's gain can reach 10 or more, are then amplified less.
        Default: no cap.
    only_channel : str, optional
        Only this channel of the camera.
    force : bool, default=False
        Recompute maps that exist.

    Raises
    ------
    ValueError
        If ``camera_id`` or ``crop_kind`` is unknown, or no tiles are given or found.
    """
    if camera_id not in (1, 2):
        raise ValueError(f"camera_id must be 1 or 2, got {camera_id}")
    if crop_kind not in ("stitchingCrop", "splitCrop"):
        raise ValueError(
            f"crop_kind must be 'stitchingCrop' or 'splitCrop', got {crop_kind!r}"
        )
    if not reference_tiles and not auto_reference_tiles:
        raise ValueError("give reference_tiles or set auto_reference_tiles")
    with open(yaml_path) as f:
        params = yaml.safe_load(f)
    channels = get_channel_names(params, camera_id)
    if only_channel is not None:
        if only_channel not in channels:
            raise ValueError(f"only_channel {only_channel!r} is not in {channels}")
        channels = [only_channel]
    all_paths = discover_tile_paths(input_path, camera_id)
    crops = get_crops(params, camera_id, slice_number, kind=crop_kind, include_z=True)
    flip = get_vertical_flip(params, camera_id)
    tiles = reference_tiles
    if not tiles:
        tiles = _auto_reference_tiles(
            all_paths,
            crops,
            channels,
            flip,
            background_length,
            zy_threshold_multiplier,
            auto_scan_layer,
            n_reference_tiles,
            min_tissue_fraction,
            edge_margin,
            os.path.join(output_dir, f"reference_tiles_camera{camera_id}.yaml"),
        )
        if not tiles:
            raise ValueError(
                "auto_reference_tiles found no tile with enough tissue: lower "
                "min_tissue_fraction"
            )
    bad = [t for t in tiles if not 1 <= t <= len(all_paths)]
    if bad:
        raise ValueError(f"tiles {bad} out of range (1..{len(all_paths)})")
    paths = [all_paths[t - 1] for t in tiles]
    fit_layer = available_layer(paths[0], max(fit_layer, layer))
    axes = (0,) if curvature_axes is None else tuple(curvature_axes)
    for ch in channels:
        out = correction_paths(output_dir, ch)
        if not force and all(os.path.exists(p) for p in out.values()):
            print(f"channel {ch}: maps exist, skipping (force=True to recompute)")
            continue
        print(f"channel {ch}: CIDRE on tiles {tiles} at level {fit_layer}", flush=True)
        frames, noise = collect_frames(
            paths,
            crops[ch],
            flip,
            fit_layer,
            background_length,
            zy_threshold_multiplier,
            frames_per_tile,
            min_frame_signal,
        )
        try:
            noise_map, scaler = fit_cidre(
                frames,
                dark=noise,
                max_iterations=max_iterations,
                dark_source=dark_source,
                curvature_axes=axes,
            )
        except ValueError as exc:
            raise ValueError(
                f"camera {camera_id}, channel {ch}, tiles {tiles}: {exc}"
            ) from exc
        tile0 = open_tile_array(paths[0], layer, chunks=(128, 128, 128))
        target = crop_and_flip(tile0, crops[ch], flip, layer, paths[0]).shape[:2]
        noise_map, scaler = upsample_maps(noise_map, scaler, target)
        if max_scaler is not None:
            scaler = np.minimum(scaler, np.float32(max_scaler))
        write_tiff(out["noise"], noise_map)
        write_tiff(out["scaler"], scaler)
        print(
            f"  noise mean {noise_map.mean():.2f}, scaler {scaler.min():.3f}.."
            f"{scaler.max():.3f}, maps {target}\n  wrote {out['noise']}\n"
            f"  wrote {out['scaler']}"
        )