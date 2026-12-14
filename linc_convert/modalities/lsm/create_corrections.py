"""Background and multiplier maps of one camera of one slice (CIDRE or percentiles).

Writes ``{output_dir}/{channel}/{channel}_alt_zy_{noise,scaler}.tiff`` (float32,
shape (z, y)), which ``stitch_chunks --corrections_dir`` applies as
``(vol - noise).clip(0) * scaler``. The maps cover the channel's ``splitCrop`` (all
of its z), flipped like the chunks; ``stitch_chunks`` cuts the ``stitchingCrop``
out of them when it does not register channels.

``method="cidre"`` (default): CIDRE is fitted on frames (the (z, y) planes at evenly
spread x) taken from the reference tiles, at a coarse ``fit_layer`` to keep it fast;
the smooth maps are then resized to ``layer``. ``noise`` is CIDRE's own dark. The
smoothness penalty is applied along z only (none across y) unless ``curvature_axes``
says otherwise; the gain is capped at ``max_scaler``.

``method="percentile"``: ``noise`` is the median of each row's last
``background_length`` x columns, median-combined over the reference tiles, minus
``fixed_offset``. The multipliers are fitted to ``percentiles`` of the tissue
pixels of every row of all reference tiles together, read at ``layer`` (see
``stitching_utils.percentile_fit``), and scaled to a median of 1. The fit is
recorded in ``{output_dir}/percentile_fit_camera{camera_id}.yaml``.

``reference_tiles`` are 1-based positions in the camera's sorted
``*acq-camera-NN*.ome.zarr`` list. If they are not given, they are picked from the
tissue-rich middle of the slice (see ``stitching_utils.tile_selection``).

The CIDRE method needs optix with the ``curvature_axes`` option::

    pip install git+https://github.com/jimmyjam100/optix.git@cidre-curvature-axes
"""

import os
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple

import cyclopts
import numpy as np
import yaml

from linc_convert.modalities.lsm.cli import lsm
from linc_convert.modalities.lsm.stitching_utils import percentile_fit
from linc_convert.modalities.lsm.stitching_utils.cidre_fit import (
    fit_cidre,
    frame_columns,
    upsample_maps,
)
from linc_convert.modalities.lsm.stitching_utils.corrections import (
    X_STRIDE,
    compute_noise_map,
    correction_paths,
)
from linc_convert.modalities.lsm.stitching_utils.io import (
    crop_and_flip,
    discover_tile_paths,
    open_tile_array,
    write_tiff,
    write_yaml,
)
from linc_convert.modalities.lsm.stitching_utils.scan_metadata import (
    Crop,
    get_channel_names,
    get_crops,
    get_vertical_flip,
)
from linc_convert.modalities.lsm.stitching_utils.tile_selection import (
    available_layer,
    choose_reference_tiles,
    tissue_row_fraction,
)

DEFAULT_MAX_SCALER = 3.0  # cap of the gain map (the scaler is about 1 on average)

create_corrections = cyclopts.App(name="create_corrections", help_format="markdown")
lsm.command(create_corrections)


def _level_settings(background_length: int, layer: int) -> Tuple[int, int]:
    """Background length and x stride scaled from full resolution to ``layer``."""
    scale = 2**layer
    return max(1, background_length // scale), max(1, X_STRIDE // scale)


def _auto_reference_tiles(
    tile_paths: Sequence[str],
    crops: Dict[str, Crop],
    channels: List[str],
    vertical_flip: bool,
    background_length: int,
    zy_threshold_multiplier: float,
    scan_layer: int,
    count: int,
    min_tissue: float,
    edge_margin: int,
    report_path: str,
) -> List[int]:
    """Pick the reference tiles with the most tissue, away from the slice ends.

    Parameters
    ----------
    tile_paths : sequence of str
        The camera's chunk folders in acquisition order.
    crops : dict of str to tuple
        ``splitCrop`` of every channel of the camera.
    channels : list of str
        Channels that need maps; a tile must have tissue in all of them.
    vertical_flip : bool
        Whether the camera's volumes are flipped along z.
    background_length : int
        Trailing x columns (full-resolution pixels) used for the noise floor.
    zy_threshold_multiplier : float
        Signal threshold multiplier.
    scan_layer : int
        Pyramid level to scan (the highest level that exists, up to this one).
    count : int
        Number of tiles to pick.
    min_tissue : float
        Minimum fraction of a tile's rows in tissue for it to be eligible.
    edge_margin : int
        Eligible tiles skipped at each end of the tissue run.
    report_path : str
        YAML file that records the tissue fraction of every tile and the pick.

    Returns
    -------
    list of int
        Chosen 1-based tile numbers.
    """
    layer = available_layer(tile_paths[0], scan_layer)
    bg_len, x_stride = _level_settings(background_length, layer)
    print(f"[auto tiles] scanning {len(tile_paths)} tiles at pyramid level {layer}")
    fractions: Dict[int, float] = {}
    for number, path in enumerate(tile_paths, start=1):
        tile = open_tile_array(path, layer, chunks=(128, 128, 128))
        fractions[number] = min(
            tissue_row_fraction(
                crop_and_flip(tile, crops[ch], vertical_flip, layer),
                bg_len,
                zy_threshold_multiplier,
                x_stride,
            )
            for ch in channels
        )
        print(f"  tile {number}: {fractions[number]:.0%} of rows in tissue", flush=True)
    chosen = choose_reference_tiles(fractions, count, min_tissue, edge_margin)
    if len(chosen) < count:
        print(f"  WARNING: only {len(chosen)} eligible tile(s) (wanted {count})")
    print(f"[auto tiles] reference tiles: {chosen}")
    os.makedirs(os.path.dirname(report_path) or ".", exist_ok=True)
    write_yaml(
        report_path,
        {
            "reference_tiles": chosen,
            "scan_layer": layer,
            "min_tissue": min_tissue,
            "edge_margin": edge_margin,
            "zy_threshold_multiplier": zy_threshold_multiplier,
            "tissue_fraction": {int(k): round(v, 3) for k, v in fractions.items()},
        },
    )
    return chosen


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
        vols.append(crop_and_flip(tile, crop, flip, layer))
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


def _percentile_corrections(
    tile_paths: Sequence[str],
    reference_tiles: Sequence[int],
    crops: Dict[str, Crop],
    channels: List[str],
    vertical_flip: bool,
    layer: int,
    background_length: int,
    zy_threshold_multiplier: float,
    settings: "percentile_fit.PercentileSettings",
    report_path: str,
    offset: float = 0.0,
) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    """Fit the multipliers to percentiles (see the module docstring).

    Parameters
    ----------
    tile_paths : sequence of str
        The camera's chunk folders in acquisition order.
    reference_tiles : sequence of int
        1-based reference tile numbers.
    crops : dict of str to tuple
        ``splitCrop`` of every channel of the camera.
    channels : list of str
        Channels to process.
    vertical_flip : bool
        Whether the camera's volumes are flipped along z.
    layer : int
        Pyramid level of the raw chunks.
    background_length : int
        Trailing x columns (at this level) used for the row background.
    zy_threshold_multiplier : float
        Signal threshold multiplier.
    settings : PercentileSettings
        Percentile fit settings.
    report_path : str
        YAML file that records the fit.
    offset : float, default=0.0
        Background offset (``fixed_offset``).

    Returns
    -------
    dict of str to tuple
        Per channel ``(noise_map, scaler_map)``; the noise map already has the
        offset taken out (``background - offset``).
    """
    stats: Dict[str, List[percentile_fit.TileStats]] = {ch: [] for ch in channels}
    for ref_index in reference_tiles:
        path = tile_paths[ref_index - 1]
        print(
            f"[percentile fit] tile {ref_index}: {os.path.basename(path)}", flush=True
        )
        tile = open_tile_array(path, layer, chunks=(128, 128, 128))
        for ch in channels:
            vol = crop_and_flip(tile, crops[ch], vertical_flip, layer)
            tile_stats = percentile_fit.sample_tile(
                vol, background_length, zy_threshold_multiplier, settings
            )
            stats[ch].append(tile_stats)
            used = (
                f"; {tile_stats.columns_kept} of {tile_stats.columns_total} "
                "sampled columns used for every row"
                if tile_stats.columns_total
                else ""
            )
            print(
                f"  channel {ch}: tissue in {tile_stats.tissue_fraction:.0%} of "
                f"the columns{used}",
                flush=True,
            )
            if (
                tile_stats.columns_total
                and tile_stats.columns_kept < 0.1 * tile_stats.columns_total
            ):
                print(
                    f"  WARNING: only {tile_stats.columns_kept} of "
                    f"{tile_stats.columns_total} columns pass the column mask; "
                    "raise column_mask_fraction if the maps come out empty",
                    flush=True,
                )

    maps: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    report: Dict[str, Any] = {}
    for ch in channels:
        fit = percentile_fit.fit_multipliers(stats[ch], settings, offset)
        noise = np.median(np.stack([t.noise_map for t in stats[ch]]), axis=0)
        maps[ch] = (noise - offset, percentile_fit.multiplier_to_scaler(fit.multiplier))
        if fit.excluded_levels:
            residuals = ", ".join(
                f"{lev:g}:{r:.3f}" for lev, r in zip(fit.levels, fit.level_residuals)
            )
            print(
                f"channel {ch}: percentile levels {fit.excluded_levels} left out "
                f"(residuals {residuals})",
                flush=True,
            )
        report[ch] = {
            "percentile_levels": [float(v) for v in fit.levels],
            "excluded_levels": [float(v) for v in fit.excluded_levels],
            "level_residuals": [
                None if not np.isfinite(v) else float(v) for v in fit.level_residuals
            ],
            "rows_used_per_tile": {
                int(t): round(u / max(fit.rows_total, 1), 3)
                for t, u in zip(reference_tiles, fit.rows_used)
            },
        }
    os.makedirs(os.path.dirname(report_path) or ".", exist_ok=True)
    write_yaml(
        report_path,
        {
            "convention": "noise TIFF = background - offset; corrected = "
            "(value - noise TIFF).clip(0) * scaler; a positive offset "
            "subtracts less",
            "reference_tiles": [int(t) for t in reference_tiles],
            "layer": layer,
            "zy_threshold_multiplier": zy_threshold_multiplier,
            "fixed_offset": float(offset),
            "settings": {
                "percentiles": [float(v) for v in settings.levels()],
                "column_mask_fraction": settings.column_mask_fraction,
                "max_columns": settings.max_columns,
            },
            "channels": report,
        },
    )
    return maps


@create_corrections.default
def create_corrections_cmd(
    input_path: str,
    yaml_path: str,
    camera_id: int,
    slice_number: int,
    *,
    output_dir: str,
    method: Literal["cidre", "percentile"] = "cidre",
    reference_tiles: Optional[List[int]] = None,
    auto_reference_tiles: bool = True,
    n_reference_tiles: int = 8,
    min_tissue_fraction: float = 0.9,
    edge_margin: int = 3,
    auto_scan_layer: int = 3,
    layer: int = 0,
    fit_layer: int = 2,
    frames_per_tile: int = 60,
    min_frame_signal: float = 0.3,
    background_length: int = 200,
    zy_threshold_multiplier: float = 1.1,
    max_iterations: Optional[int] = None,
    curvature_axes: Optional[List[int]] = None,
    max_scaler: float = DEFAULT_MAX_SCALER,
    percentiles: Optional[List[float]] = None,
    fixed_offset: float = 0.0,
    column_mask_fraction: float = 0.2,
    only_channel: Optional[str] = None,
    force: bool = False,
) -> None:
    """Fit the noise / scaler maps of every channel (CIDRE or percentiles).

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
        Folder the maps are written to (``{output_dir}/{channel}/``).
    method : {"cidre", "percentile"}, default="cidre"
        How the maps are made (see the module docstring). ``fit_layer``,
        ``frames_per_tile``, ``min_frame_signal``, ``max_iterations``,
        ``curvature_axes`` and ``max_scaler`` are CIDRE settings; ``percentiles``,
        ``fixed_offset`` and ``column_mask_fraction`` are percentile settings.
    reference_tiles : list of int, optional
        1-based chunk numbers the maps are fitted on.
    auto_reference_tiles : bool, default=True
        Pick the tiles with the most tissue (see ``_auto_reference_tiles``) when
        ``reference_tiles`` is not given.
    n_reference_tiles, min_tissue_fraction, edge_margin, auto_scan_layer
        Number of tiles picked, smallest share of rows in tissue, eligible tiles
        skipped at each end, and the pyramid level scanned.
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
    background_length : int, default=200
        Trailing x columns (full-resolution pixels) the noise map is the median of;
        the noise map sets the tissue threshold for picking tiles and frames.
    zy_threshold_multiplier : float, default=1.1
        Signal threshold multiplier.
    max_iterations : int, optional
        CIDRE iteration limit (the optix default if not given).
    curvature_axes : list of int, optional
        Axes of the (z, y) frames in the smoothness penalty. Default ``[0]`` (z
        only: no penalty across y, as M2 uses); ``[0, 1]`` is the usual Laplacian.
    max_scaler : float, default=3.0
        Cap of the scaler (gain) map, applied after the maps are resized. The
        scaler is about 1 on average; the cap stops the empty edges, where CIDRE's
        gain can reach 10 or more, from amplifying noise. A large value turns it
        off.
    percentiles : list of float, optional
        Two or more increasing percentiles (0-100) of a row's tissue pixels the
        multipliers are fitted to, for example ``40 50 60 70``. Default: 30 70.
    fixed_offset : float, default=0.0
        Background offset, not estimated: the noise TIFF holds ``noise -
        fixed_offset``, so a positive value subtracts less background (brighter).
        The multipliers are fitted at this offset.
    column_mask_fraction : float, default=0.2
        Every row of a tile is measured on the same x columns: a column is left out
        for all rows if more than this share of the rows are below the tissue
        threshold there.
    only_channel : str, optional
        Only this channel of the camera.
    force : bool, default=False
        Recompute maps that exist.

    Raises
    ------
    ValueError
        If ``camera_id`` is unknown, ``max_scaler`` is not positive, a percentile
        setting is given with ``method="cidre"``, or no tiles are given or found.
    """
    if camera_id not in (1, 2):
        raise ValueError(f"camera_id must be 1 or 2, got {camera_id}")
    if method not in ("cidre", "percentile"):
        raise ValueError(f"method must be 'cidre' or 'percentile', got {method!r}")
    if max_scaler <= 0:
        raise ValueError(f"max_scaler must be > 0, got {max_scaler}")
    if method == "cidre" and (percentiles or fixed_offset != 0.0):
        raise ValueError("percentiles and fixed_offset need method='percentile'")
    settings = None
    if method == "percentile":
        settings = percentile_fit.PercentileSettings(
            column_mask_fraction=column_mask_fraction,
            **({"percentiles": tuple(percentiles)} if percentiles else {}),
        )
        settings.levels()  # validates the percentiles
    if not reference_tiles and not auto_reference_tiles:
        raise ValueError("give reference_tiles or set auto_reference_tiles")
    with open(yaml_path) as f:
        params = yaml.safe_load(f)
    channels = get_channel_names(params, camera_id)
    if only_channel is not None:
        if only_channel not in channels:
            raise ValueError(f"only_channel {only_channel!r} is not in {channels}")
        channels = [only_channel]
    todo = []
    for ch in channels:
        out = correction_paths(output_dir, ch)
        if not force and all(os.path.exists(p) for p in out.values()):
            print(f"channel {ch}: maps exist, skipping (force=True to recompute)")
        else:
            todo.append(ch)
    if not todo:
        return
    all_paths = discover_tile_paths(input_path, camera_id)
    crops = get_crops(params, camera_id, slice_number, kind="splitCrop", include_z=True)
    flip = get_vertical_flip(params, camera_id)
    tiles = reference_tiles
    if not tiles:
        tiles = _auto_reference_tiles(
            all_paths,
            crops,
            todo,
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
    if settings is not None:
        bg_len, _ = _level_settings(background_length, layer)
        maps = _percentile_corrections(
            all_paths,
            tiles,
            crops,
            todo,
            flip,
            layer,
            bg_len,
            zy_threshold_multiplier,
            settings,
            os.path.join(output_dir, f"percentile_fit_camera{camera_id}.yaml"),
            fixed_offset,
        )
        for ch in todo:
            out = correction_paths(output_dir, ch)
            write_tiff(out["noise"], maps[ch][0])
            write_tiff(out["scaler"], maps[ch][1])
            print(f"channel {ch}: wrote {out['noise']}\n  wrote {out['scaler']}")
        return
    paths = [all_paths[t - 1] for t in tiles]
    fit_layer = available_layer(paths[0], max(fit_layer, layer))
    axes = (0,) if curvature_axes is None else tuple(curvature_axes)
    for ch in todo:
        out = correction_paths(output_dir, ch)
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
                curvature_axes=axes,
            )
        except ValueError as exc:
            raise ValueError(
                f"camera {camera_id}, channel {ch}, tiles {tiles}: {exc}"
            ) from exc
        tile0 = open_tile_array(paths[0], layer, chunks=(128, 128, 128))
        target = crop_and_flip(tile0, crops[ch], flip, layer).shape[:2]
        noise_map, scaler = upsample_maps(noise_map, scaler, target)
        scaler = np.minimum(scaler, np.float32(max_scaler))
        write_tiff(out["noise"], noise_map)
        write_tiff(out["scaler"], scaler)
        print(
            f"  noise mean {noise_map.mean():.2f}, scaler {scaler.min():.3f}.."
            f"{scaler.max():.3f}, maps {target}\n  wrote {out['noise']}\n"
            f"  wrote {out['scaler']}"
        )