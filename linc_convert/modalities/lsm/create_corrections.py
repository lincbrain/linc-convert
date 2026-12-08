"""Create background-subtraction and zy-correction TIFFs from reference tiles.

Builds the background ("noise") and zy-correction ("scaler") TIFFs of one camera of
one slice from a set of reference tiles. It reads existing tile folders and writes
TIFFs, nothing else. Every row of a tile is measured on the same x columns
(``column_mask``). The maths lives in ``stitching_utils.corrections`` and
``stitching_utils.percentile_fit``.

Per channel and reference tile (full-resolution level 0 only):

1. The tile is cropped with the channel's ``stitchingCrop`` and z-flipped if the
   camera's ``verticalFlip`` is set.
2. noise map (Z, Y) = median of each row's last ``background_length`` x columns.
3. threshold = median of the noise map; a pixel is signal if its raw value is at
   least ``threshold * zy_threshold_multiplier``.
4. raw scaler (Z, Y) = median over x of the noise-subtracted signal pixels;
   scaler = ``median(raw scaler) / raw scaler``, 1e-9 for invalid rows.

The per-tile maps are combined with an element-wise median over the reference
tiles. Output per channel ``ch``, in ``{output_dir}/{ch}/`` (float32, shape (Z, Y)):

* ``{ch}_alt_zy_noise.tiff``  -- background-subtraction map
* ``{ch}_alt_zy_scaler.tiff`` -- zy-correction map, applied as
  ``(vol - noise).clip(0) * scaler``

With ``percentile_method`` the multipliers are instead fitted to percentiles of
the tissue pixels of all reference tiles together (see
``stitching_utils.percentile_fit``), at the background offset ``fixed_offset``; the
noise TIFF then holds ``noise - fixed_offset`` and ``stitch_chunks`` and
``register_chunks`` need no change.

``reference_tiles`` are 1-based positions in the camera's sorted
``*acq-camera-NN*.ome.zarr`` list. With ``auto_reference_tiles`` they are picked from
the tissue-rich middle of the slice (see ``stitching_utils.tile_selection``).
"""

import os
import warnings
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cyclopts
import numpy as np
import yaml

from linc_convert.modalities.lsm.cli import lsm
from linc_convert.modalities.lsm.stitching_utils import percentile_fit
from linc_convert.modalities.lsm.stitching_utils.corrections import (
    X_STRIDE,
    calibrate_tile,
    correction_paths,
    weighted_nanmedian,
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
from linc_convert.utils.zarr_config import autoconfig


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
    """Pick reference tiles from the tissue-rich middle (see ``create_corrections``).

    Parameters
    ----------
    tile_paths : sequence of str
        The camera's chunk folders in acquisition order.
    crops : dict of str to tuple
        Stitching crop of every channel of the camera.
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
                crop_and_flip(tile, crops[ch], vertical_flip, layer, path),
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
    """Fit the multipliers to percentiles (see ``create_corrections``).

    Parameters
    ----------
    tile_paths : sequence of str
        The camera's chunk folders in acquisition order.
    reference_tiles : sequence of int
        1-based reference tile numbers.
    crops : dict of str to tuple
        Stitching crop of every channel of the camera.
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
        Background offset (see ``create_corrections``).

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
            vol = crop_and_flip(tile, crops[ch], vertical_flip, layer, path)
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


create_corrections = cyclopts.App(name="create_corrections", help_format="markdown")
lsm.command(create_corrections)


@create_corrections.default
@autoconfig
def create_corrections(
    input_path: str,
    yaml_path: str,
    camera_id: int,
    slice_number: int,
    *,
    reference_tiles: Optional[List[int]] = None,
    auto_reference_tiles: bool = False,
    n_reference_tiles: int = 8,
    min_tissue_fraction: float = 0.9,
    edge_margin: int = 3,
    auto_scan_layer: int = 3,
    output_dir: str,
    background_length: int = 5000,
    zy_threshold_multiplier: float = 1.1,
    only_channel: Optional[str] = None,
    force: bool = False,
    layer: int = 0,
    percentile_method: bool = False,
    percentiles: Optional[List[float]] = None,
    fixed_offset: float = 0.0,
    crop_kind: str = "stitchingCrop",
    column_mask: bool = True,
    column_mask_fraction: float = 0.2,
    brightness_weight_power: float = 0.0,
    brightness_reference_percentile: float = 75.0,
) -> None:
    """Create the background-subtraction and zy-correction TIFFs.

    Parameters
    ----------
    input_path : str
        Folder holding the camera's tile ``*.ome.zarr`` folders.
    yaml_path : str
        Scan metadata YAML (stitching crops, channel layout).
    camera_id : int
        Camera number (1 or 2).
    slice_number : int
        Physical slice number (selects the crop definitions).
    reference_tiles : list of int, optional
        1-based tile positions (1 = first) to calibrate from. Required unless
        ``auto_reference_tiles`` is set.
    auto_reference_tiles : bool, default=False
        Pick the reference tiles automatically: tiles below ``min_tissue_fraction``
        (fraction of rows crossing tissue in all channels) and the ``edge_margin``
        outermost eligible ones are dropped, then ``n_reference_tiles`` are taken
        evenly spread. The pick is written to
        ``{output_dir}/reference_tiles_camera{camera_id}.yaml``. Not allowed
        together with ``reference_tiles``.
    n_reference_tiles : int, default=8
        Tiles to pick with ``auto_reference_tiles`` (4-8 explain a camera's
        stripes).
    min_tissue_fraction : float, default=0.9
        Fraction of a tile's rows that must cross tissue to be eligible.
    edge_margin : int, default=3
        Eligible tiles skipped at each end of the tissue run (slice edges have
        unusually strong stripes).
    auto_scan_layer : int, default=3
        Pyramid level scanned for the tile selection. Independent of ``layer``.
    output_dir : str
        TIFFs are written to ``{output_dir}/{channel}/``.
    background_length : int, default=5000
        Trailing x columns (full-resolution pixels) used for each row's noise
        floor.
    zy_threshold_multiplier : float, default=1.1
        A pixel counts toward the scaler only if its raw value is at least
        ``median(noise_map) * zy_threshold_multiplier``.
    only_channel : str, optional
        Process just this channel of the camera.
    force : bool, default=False
        Recompute channels whose TIFFs already exist.
    layer : int, default=0
        Pyramid level to calibrate on (0 = full resolution). The maps are
        ``2**layer`` times smaller in z and y; use the same ``layer`` (and a
        separate ``output_dir``) with ``stitch_chunks``.
    percentile_method : bool, default=False
        Fit the multipliers to row percentiles of the tissue pixels of all reference
        tiles together instead of taking the median of per-tile maps. Each row
        counts in proportion to its tissue fraction, and percentile levels that
        disagree with the others are left out. The fit is written to
        ``{output_dir}/percentile_fit_camera{camera_id}.yaml``. Tiles of a channel
        are held in memory as 2 x Z x Y floats each.
    percentiles : list of float, optional
        Two or more increasing percentiles (0-100) of a row's tissue pixels used by
        ``percentile_method``, for example ``25 37.5 50 62.5 75``. Default: 30 70.
    fixed_offset : float, default=0.0
        Background offset used by ``percentile_method``, not estimated. The noise
        TIFF holds ``noise - fixed_offset``: a positive value subtracts less
        background (brighter), a negative one more. The multipliers are fitted at
        this offset.
    crop_kind : {"stitchingCrop", "splitCrop"}, default="stitchingCrop"
        Region the maps cover: the channel's stitching crop, or its whole split
        region (all z), which ``stitch_chunks`` needs when it registers channels
        to a reference channel (``channel_registration``).
    column_mask : bool, default=True
        Measure every row of a tile on the same x columns: a column is masked
        for all rows if more than ``column_mask_fraction`` of the rows are below
        the tissue threshold there. Applies to the percentile method and to the
        plain row-median calibration.
    column_mask_fraction : float, default=0.2
        Share of rows (0-1) that may be masked in a column that is kept.
    brightness_weight_power : float, default=0.0
        How strongly bright tissue counts more when the reference tiles are
        combined. 0 = plain median over the tiles (rows without signal count as
        1e-9 values). Above 0, each tile's multiplier at a (z, y) position is
        weighted by that row's median signal ** power, so a dim row (mostly
        background) counts less than a bright row at the same position in another
        tile, and rows without usable signal do not count. 1 is a good start.
        Not used with ``percentile_method``.
    brightness_reference_percentile : float, default=75.0
        With ``brightness_weight_power`` > 0, each tile's multipliers are
        ``percentile / row signal`` (this percentile of the tile's row signals)
        instead of ``median / row signal``, so dim rows do not pull the reference
        down.

    Notes
    -----
    Nothing is returned (``linc-convert`` treats a returned value as the exit
    status). Maps that already exist are skipped unless ``force`` is True.

    Raises
    ------
    ValueError
        If ``camera_id`` is not 1 or 2, ``reference_tiles`` is empty or out of
        range, ``reference_tiles`` and ``auto_reference_tiles`` are both given,
        ``fixed_offset`` is non-zero without ``percentile_method``, no tile has
        enough tissue for the automatic pick, or ``only_channel`` is not a channel
        of the camera.
    """
    if camera_id not in (1, 2):
        raise ValueError(f"camera_id must be 1 or 2, got {camera_id}")
    if auto_reference_tiles and reference_tiles:
        raise ValueError("auto_reference_tiles cannot be combined with reference_tiles")
    if fixed_offset != 0.0 and not percentile_method:
        raise ValueError("fixed_offset needs percentile_method")
    if not reference_tiles and not auto_reference_tiles:
        raise ValueError(
            "reference_tiles must contain at least one tile index "
            "(or set auto_reference_tiles)"
        )

    if crop_kind not in ("stitchingCrop", "splitCrop"):
        raise ValueError(
            f"crop_kind must be 'stitchingCrop' or 'splitCrop', got {crop_kind!r}"
        )
    with open(yaml_path) as f:
        scan_parameters = yaml.safe_load(f)
    channels = get_channel_names(scan_parameters, camera_id)
    if only_channel is not None:
        if only_channel not in channels:
            raise ValueError(
                f"only_channel {only_channel!r} is not one of "
                f"camera {camera_id}'s channels: {channels}"
            )
        channels = [only_channel]

    results: Dict[str, Dict[str, str]] = {}
    todo: List[str] = []
    for ch in channels:
        results[ch] = correction_paths(output_dir, ch)
        if not force and all(os.path.exists(p) for p in results[ch].values()):
            print(
                f"channel {ch}: TIFFs already exist, skipping (force=True to recompute)"
            )
        else:
            todo.append(ch)
    if not todo:
        return

    tile_paths = discover_tile_paths(input_path, camera_id)
    bad = [i for i in (reference_tiles or []) if not 1 <= i <= len(tile_paths)]
    if bad:
        raise ValueError(
            f"reference_tiles {bad} out of range: camera {camera_id} has "
            f"{len(tile_paths)} tiles (valid: 1..{len(tile_paths)})"
        )

    crops = get_crops(
        scan_parameters, camera_id, slice_number, kind=crop_kind, include_z=True
    )
    vertical_flip = get_vertical_flip(scan_parameters, camera_id)
    if auto_reference_tiles:
        reference_tiles = _auto_reference_tiles(
            tile_paths,
            crops,
            todo,
            vertical_flip,
            background_length,
            zy_threshold_multiplier,
            auto_scan_layer,
            n_reference_tiles,
            min_tissue_fraction,
            edge_margin,
            os.path.join(output_dir, f"reference_tiles_camera{camera_id}.yaml"),
        )
    assert reference_tiles is not None

    bg_len, x_stride = _level_settings(background_length, layer)
    if percentile_method:
        settings = percentile_fit.PercentileSettings(
            column_mask_fraction=column_mask_fraction if column_mask else None,
            **({"percentiles": tuple(percentiles)} if percentiles else {}),
        )
        settings.levels()  # validates the percentiles
        maps = _percentile_corrections(
            tile_paths,
            reference_tiles,
            crops,
            todo,
            vertical_flip,
            layer,
            bg_len,
            zy_threshold_multiplier,
            settings,
            os.path.join(output_dir, f"percentile_fit_camera{camera_id}.yaml"),
            fixed_offset,
        )
        for ch in todo:
            write_tiff(results[ch]["noise"], maps[ch][0])
            write_tiff(results[ch]["scaler"], maps[ch][1])
            print(
                f"channel {ch}: wrote {results[ch]['noise']}\n"
                f"  wrote {results[ch]['scaler']}"
            )
        return
    noises: Dict[str, List[np.ndarray]] = {ch: [] for ch in todo}
    scalers: Dict[str, List[np.ndarray]] = {ch: [] for ch in todo}
    signals: Dict[str, List[np.ndarray]] = {ch: [] for ch in todo}
    weighted = brightness_weight_power > 0
    for ref_index in reference_tiles:
        path = tile_paths[ref_index - 1]
        print(f"[calibration] tile {ref_index}: {os.path.basename(path)}")
        tile = open_tile_array(path, layer, chunks=(128, 128, 128))
        for ch in todo:
            vol = crop_and_flip(tile, crops[ch], vertical_flip, layer, path)
            noise_map, scaler_map, signal_map = calibrate_tile(
                vol,
                bg_len,
                zy_threshold_multiplier,
                x_stride,
                column_mask_fraction if column_mask else None,
                return_signal=True,
            )
            if weighted:
                # normalise by the tile's bright rows, not its median: dim rows
                # (mostly background) must not lower the reference
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", category=RuntimeWarning)
                    ref = np.nanpercentile(signal_map, brightness_reference_percentile)
                if np.isfinite(ref) and ref > 0:
                    scaler_map = ref / signal_map
            noises[ch].append(noise_map)
            scalers[ch].append(scaler_map)
            signals[ch].append(signal_map)
            print(f"  channel {ch}: noise_map mean={noise_map.mean():.2f}")

    for ch in todo:
        noise = np.median(np.stack(noises[ch], axis=0), axis=0)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            if weighted:
                scaler = weighted_nanmedian(
                    np.stack(scalers[ch], axis=0),
                    np.stack(signals[ch], axis=0) ** brightness_weight_power,
                )
            else:
                scaler = np.nanmedian(np.stack(scalers[ch], axis=0), axis=0)
        scaler = np.nan_to_num(scaler, nan=1e-9)

        write_tiff(results[ch]["noise"], noise)
        write_tiff(results[ch]["scaler"], scaler)
        print(
            f"channel {ch}: averaged noise_map mean={noise.mean():.2f} over tiles "
            f"{list(reference_tiles)}\n  wrote {results[ch]['noise']}\n"
            f"  wrote {results[ch]['scaler']}"
        )