"""Shared background offset and zy multipliers from tissue percentiles.

Per row (a line of x values) of a tile this module keeps the background ``b`` (median
of the trailing background columns), several percentiles ``q`` of the raw values of the
row's tissue pixels (raw value >= ``median(b) * threshold_multiplier``) and the row's
tissue fraction ``w``.

A corrected row is ``(value - (b - offset)) * m`` with ONE ``offset`` shared by every
row and one multiplier ``m`` per (z, y) shared by every tile. With
``a = max(q - b + offset, 0)`` the model is ``a[c, p, z, y] = T[c, p] * g[z, y]`` with
``g = 1 / m``: the corrected percentile ``T`` is the same for all rows of a tile. For
a given offset ``g`` and ``T`` come from alternating closed-form updates minimising the
weighted squared residual; the offset comes from a 1-D search, and ``m`` is scaled to
a median of 1.

A gain scales all percentiles of a row alike, while an offset shifts them by the same
amount, so a wrong offset makes the ratio of the corrected percentiles depend on the
row's gain. The right offset removes that row effect. The delete-one-tile jackknife
standard error says whether the estimate is significant; the offset is only applied if
it is significantly non-zero.
"""

import warnings
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import dask.array as da
import numpy as np

from linc_convert.modalities.lsm.stitching_utils.corrections import (
    MIN_SCALER,
    compute_noise_map,
    keep_columns,
)

BLOCK_ELEMENTS = 2 * 10**7  # values read at a time while measuring percentiles
BOUNDARY_FRACTION = 0.95  # an estimate beyond this share of the range is not used
GRID_POINTS = 9  # coarse offset search points
REFINE_STEPS = 10  # golden-section steps after the coarse search
ALS_ITERATIONS = 6  # alternating updates of the row multipliers and tile levels


@dataclass
class PercentileSettings:
    """Settings of the percentile fit.

    Parameters
    ----------
    low, high : float
        Percentiles (0-100) of the tissue pixels of each row (used when
        ``percentiles`` is not given).
    percentiles : tuple of float, optional
        Two or more increasing percentiles (0-100) instead of ``low`` / ``high``.
    max_columns : int
        At most this many x columns (evenly strided) are read per row.
    min_pixels : int
        A row needs at least this many tissue pixels among them.
    max_offset_fraction : float
        The offset is searched within +- this fraction of the typical corrected
        high percentile.
    min_significance : float
        Standard errors the estimate must differ from 0 to be applied.
    max_offset : float, optional
        Upper bound of the offset search (0: only negative offsets). None: no bound.
    min_offset : float, optional
        Lower bound of the offset search (0: only positive offsets). A positive
        offset takes less background off (brighter). None: no bound.
    column_mask_fraction : float, optional
        If given, every row of a tile is measured on the same x columns (see
        ``corrections.keep_columns``). None: judge every pixel on its own, with
        percentile ranks adjusted for the tile's tissue fraction.
    exclude_outlier_levels : bool
        Leave out percentile levels that disagree with the others (see
        ``outlier_levels``).
    outlier_k : float
        A level is an outlier if its residual is more than this many robust standard
        deviations above the median residual, at least twice it and above 0.01.
    min_levels : int
        Outlier exclusion never leaves fewer levels than this.
    """

    low: float = 30.0
    high: float = 70.0
    max_columns: int = 512
    min_pixels: int = 8
    max_offset_fraction: float = 0.5
    min_significance: float = 2.0
    max_offset: Optional[float] = None
    min_offset: Optional[float] = None
    percentiles: Optional[Tuple[float, ...]] = None
    column_mask_fraction: Optional[float] = None
    exclude_outlier_levels: bool = True
    outlier_k: float = 4.0
    min_levels: int = 5

    def levels(self) -> Tuple[float, ...]:
        """The percentiles used: ``percentiles`` if given, else ``(low, high)``."""
        levels = tuple(self.percentiles) if self.percentiles else (self.low, self.high)
        if (
            len(levels) < 2
            or list(levels) != sorted(set(levels))
            or not 0 <= levels[0]
            or not levels[-1] <= 100
        ):
            raise ValueError(
                "percentiles must be at least two distinct values in "
                f"increasing order within 0-100, got {levels}"
            )
        return levels


@dataclass
class TileStats:
    """Per-row measurements of one tile and channel.

    ``noise_map`` is (Z, Y); ``percentiles`` is (K, Z, Y), raw values per percentile
    (NaN where the row has too few tissue pixels); ``weight`` is (Z, Y), the tissue
    fraction (0 where the percentiles are NaN).
    """

    noise_map: np.ndarray
    percentiles: np.ndarray
    weight: np.ndarray
    tissue_fraction: float
    columns_kept: int = 0
    columns_total: int = 0


@dataclass
class PercentileFit:
    """Result of ``fit_offset``.

    ``offset`` is the applied value (0 if not significant); ``estimate`` and
    ``standard_error`` describe the fit; ``tile_estimates`` are the delete-one-tile
    estimates; ``multiplier`` is (Z, Y), NaN where no tile has tissue in the row;
    ``objective_*`` are the row-effect F statistic at offset 0 and at the estimate
    (about 1 when no row effect is left).
    """

    offset: float
    estimate: float
    standard_error: float
    multiplier: np.ndarray
    tile_estimates: List[float] = field(default_factory=list)
    objective_zero: float = float("nan")
    objective_estimate: float = float("nan")
    rows_used: List[int] = field(default_factory=list)
    rows_total: int = 0
    search_limit: float = float("nan")
    levels: List[float] = field(default_factory=list)
    excluded_levels: List[float] = field(default_factory=list)
    level_residuals: List[float] = field(default_factory=list)


def sample_tile(
    vol: da.Array,
    background_length: int,
    threshold_multiplier: float,
    settings: PercentileSettings,
) -> TileStats:
    """Measure background, tissue percentiles and tissue fraction of every row.

    Without ``column_mask_fraction`` the p-th percentile is taken at the same overall
    rank ``1 - f * (1 - p / 100)`` in every row, where ``f`` is the tile's typical
    tissue fraction, so that a row's gain scales its percentiles exactly. With it,
    all rows use the same columns and the percentiles are plain percentiles of them.

    Parameters
    ----------
    vol : dask.array.Array
        Cropped (and flipped) channel volume, shape (Z, Y, X).
    background_length : int
        Trailing x columns used for each row's background (left out of the
        percentiles).
    threshold_multiplier : float
        A pixel is tissue if its raw value is at least
        ``median(noise_map) * threshold_multiplier``.
    settings : PercentileSettings
        Fit settings.

    Returns
    -------
    TileStats
        Percentiles are NaN for a row whose percentile is not tissue or that has
        fewer than ``min_pixels`` tissue pixels.
    """
    vol = vol.astype(np.float32)
    n_z, n_y, n_x = vol.shape
    noise_map = compute_noise_map(vol, background_length)
    threshold = float(np.median(noise_map)) * threshold_multiplier
    usable = max(n_x - background_length, 1)
    step = max(1, int(np.ceil(usable / settings.max_columns)))
    columns = vol[:, :, :usable:step]
    n_cols = columns.shape[2]
    levels = settings.levels()
    percentiles = np.full((len(levels), n_z, n_y), np.nan, dtype=np.float32)
    weight = np.zeros((n_z, n_y), dtype=np.float32)

    if settings.column_mask_fraction is not None:
        allcols = np.asarray(columns.compute(), dtype=np.float32)
        keep = keep_columns(allcols, threshold, settings.column_mask_fraction)
        n_keep = int(keep.sum())
        if n_keep < settings.min_pixels:
            return TileStats(noise_map, percentiles, weight, 0.0, n_keep, n_cols)
        kept = np.ascontiguousarray(allcols[:, :, keep])
        del allcols
        per_slab = max(1, BLOCK_ELEMENTS // max(1, n_y * n_keep))
        for z0 in range(0, n_z, per_slab):
            z1 = min(z0 + per_slab, n_z)
            block = kept[z0:z1]
            count = (np.isfinite(block) & (block >= threshold)).sum(axis=2)
            values = np.quantile(block, np.array(levels) / 100.0, axis=2).astype(
                np.float32
            )
            good = (count >= settings.min_pixels) & np.all(values >= threshold, axis=0)
            percentiles[:, z0:z1] = np.where(good[None], values, np.nan)
            weight[z0:z1] = np.where(good, count / n_keep, 0.0)
        return TileStats(
            noise_map, percentiles, weight, n_keep / n_cols, n_keep, n_cols
        )

    # the tile's typical tissue fraction, from a thin subsample of the rows
    coarse = np.asarray(columns[::8, ::8].compute(), dtype=np.float32)
    per_row = (coarse >= threshold).mean(axis=2)
    present = per_row[per_row >= 0.02]
    if present.size == 0:
        return TileStats(noise_map, percentiles, weight, 0.0)
    fraction = float(np.clip(np.median(present), 0.02, 0.98))
    ranks = 1.0 - fraction * (1.0 - np.array(levels) / 100.0)

    per_slab = max(1, BLOCK_ELEMENTS // max(1, n_y * n_cols))
    for z0 in range(0, n_z, per_slab):
        z1 = min(z0 + per_slab, n_z)
        block = np.asarray(columns[z0:z1].compute(), dtype=np.float32)
        count = (np.isfinite(block) & (block >= threshold)).sum(axis=2)
        values = np.quantile(block, ranks, axis=2).astype(np.float32)
        good = (count >= settings.min_pixels) & np.all(values >= threshold, axis=0)
        percentiles[:, z0:z1] = np.where(good[None], values, np.nan)
        weight[z0:z1] = np.where(good, count / n_cols, 0.0)
    return TileStats(noise_map, percentiles, weight, fraction)


def _stack(tiles: List[TileStats]) -> Tuple[np.ndarray, np.ndarray]:
    """Stack ``q - b`` as (C, K, Z, Y) and the weights as (C, Z, Y)."""
    lines = np.stack([t.percentiles - t.noise_map[None] for t in tiles])
    weights = np.stack([t.weight for t in tiles])
    return lines.astype(np.float32), weights.astype(np.float32)


def _solve(
    lines: np.ndarray,
    weights: np.ndarray,
    offset: float,
    iterations: int = ALS_ITERATIONS,
) -> Tuple[np.ndarray, float]:
    """Fit multipliers and tile levels for a fixed offset; score the offset.

    With ``a = q - b + offset`` the model is ``a * m = T`` (``T`` per tile and
    percentile, ``m`` per row), fitted by alternating least squares on the relative
    residual ``a * m / T - 1`` with ``m`` scaled to median 1. The score is the negative
    log-likelihood for noise proportional to ``T / m``:
    ``0.5 * log(weighted mean of residual ** 2) + weighted mean of log(T / m)``,
    which does not favour an offset just for its scale.

    Parameters
    ----------
    lines : numpy.ndarray
        ``q - b`` of shape (C, K, Z, Y), NaN where the row has no tissue.
    weights : numpy.ndarray
        Weight of every value (C, K, Z, Y): the row's tissue fraction, 0 for values
        left out. Values must stay positive after adding ``offset``.
    offset : float
        The offset.
    iterations : int
        Alternating least-squares updates.

    Returns
    -------
    multiplier : numpy.ndarray
        ``m`` (Z, Y), median 1 over the rows used; NaN where no value is used.
    score : float
        The score (``inf`` if a tile has no values or a value is not positive).
    """
    n_z, n_y = weights.shape[2:]
    nan_m = np.full((n_z, n_y), np.nan, dtype=np.float32)
    used = np.isfinite(lines) & (weights > 0)
    w = np.where(used, weights, 0.0).astype(np.float32)
    a = np.where(used, lines + np.float32(offset), 1.0).astype(np.float32)
    if np.any(a[used] <= 0) or not np.all(w.sum(axis=(1, 2, 3)) > 0):
        return nan_m, float("inf")
    rows = w.sum(axis=(0, 1)) > 0
    m = np.ones((n_z, n_y), dtype=np.float32)
    target = (w * a).sum(axis=(2, 3)) / np.maximum(w.sum(axis=(2, 3)), 1e-12)
    target = np.where(w.sum(axis=(2, 3)) > 0, target, target[target > 0].mean())
    for _ in range(iterations):
        ratio = a / target[:, :, None, None]
        num = (w * ratio).sum(axis=(0, 1))
        den = (w * ratio * ratio).sum(axis=(0, 1))
        with np.errstate(invalid="ignore", divide="ignore"):
            m = np.where(den > 0, num / den, 1.0).astype(np.float32)
        median = float(np.median(m[rows]))
        if not median > 0:
            return nan_m, float("inf")
        m = m / median
        wm = w * m
        target = (wm * a).sum(axis=(2, 3)) / np.maximum(w.sum(axis=(2, 3)), 1e-12)
        target = np.where(w.sum(axis=(2, 3)) > 0, target, target[target > 0].mean())
    resid = a * m[None, None] / target[:, :, None, None] - 1.0
    total = float(w.sum())
    mean_sq = float((w * resid**2).sum() / total)
    log_m = np.log(np.maximum(m, 1e-12))[None, None]
    log_term = float((w * (np.log(target)[:, :, None, None] - log_m)).sum() / total)
    score = 0.5 * np.log(max(mean_sq, 1e-30)) + log_term
    return np.where(rows, m, np.nan).astype(np.float32), float(score)


def _row_effect_f(y: np.ndarray, used: np.ndarray, weights: np.ndarray) -> float:
    """Weighted between-row over within-row mean square of ``y`` (C, Z, Y)."""
    w = np.where(used, weights, 0.0).astype(np.float64)
    y = np.where(used, y, 0.0)
    tile_w = w.sum(axis=(1, 2))
    if not np.all(tile_w > 0):
        return float("inf")
    y = y - ((w * y).sum(axis=(1, 2)) / tile_w)[:, None, None]
    y = np.where(used, y, 0.0)
    n_seen = used.sum(axis=0)
    row_w = w.sum(axis=0)
    multi = n_seen >= 2
    if multi.sum() < 3:
        return float("inf")
    row_mean = np.where(multi, (w * y).sum(axis=0) / np.maximum(row_w, 1e-12), 0.0)
    between = float((row_w * row_mean**2)[multi].sum()) / (multi.sum() - 1)
    within_ss = float((w * (y - row_mean[None]) ** 2)[:, multi].sum())
    within_df = float((n_seen[multi] - 1).sum())
    if within_df <= 0 or within_ss <= 0:
        return float("inf")
    return between / (within_ss / within_df)


def _ratio_f(lines: np.ndarray, weights: np.ndarray, offset: float) -> float:
    """Row-effect F statistic of the percentile log-ratios at a given offset.

    For every percentile ``k`` above the lowest let
    ``y_k = log((q_k - b + offset) / (q_0 - b + offset))``. At the right offset
    ``y_k`` does not depend on the row's gain; at a wrong one the gain moves ``y_k``
    of all tiles of a row alike (a row effect). The statistic is the weighted
    between-row over within-row mean square of ``y_k``, averaged over ``k``: about 1
    at the right offset, larger otherwise.

    Parameters
    ----------
    lines : numpy.ndarray
        ``q - b`` (C, K, Z, Y).
    weights : numpy.ndarray
        Weight per tile and row (C, Z, Y), or per value (C, K, Z, Y) of which the
        smallest is used. All percentiles must stay positive after adding ``offset``.
    offset : float
        The offset.

    Returns
    -------
    float
        ``inf`` if there are too few rows seen in at least two tiles.
    """
    if weights.ndim == 4:
        weights = weights.min(axis=1)
    base = lines[:, 0] + offset
    scores = []
    for k in range(1, lines.shape[1]):
        with np.errstate(invalid="ignore", divide="ignore"):
            y = np.log((lines[:, k] + offset) / base)
        scores.append(_row_effect_f(y, (weights > 0) & np.isfinite(y), weights))
    return float(np.mean(scores))


def _search(lines: np.ndarray, weights: np.ndarray, low: float, high: float) -> float:
    """Find the offset in ``[low, high]`` that minimises the objective.

    Coarse grid, then golden-section refinement around the best grid point.
    """

    def objective(o: float) -> float:
        return _ratio_f(lines, weights, o)

    grid = np.linspace(low, high, GRID_POINTS)
    values = [objective(o) for o in grid]
    best = int(np.argmin(values))
    lo = grid[max(best - 1, 0)]
    hi = grid[min(best + 1, GRID_POINTS - 1)]
    phi = (np.sqrt(5.0) - 1.0) / 2.0
    c, d = hi - phi * (hi - lo), lo + phi * (hi - lo)
    fc, fd = objective(c), objective(d)
    for _ in range(REFINE_STEPS):
        if fc < fd:
            hi, d, fd = d, c, fc
            c = hi - phi * (hi - lo)
            fc = objective(c)
        else:
            lo, c, fc = c, d, fd
            d = lo + phi * (hi - lo)
            fd = objective(d)
    return float(0.5 * (lo + hi))


def level_residuals(
    lines: np.ndarray, weights: np.ndarray, offset: float, multiplier: np.ndarray
) -> np.ndarray:
    """Weighted mean ``|a * m / T - 1|`` of every percentile level, shape (K,).

    ``a = q - b + offset``; ``T`` is the weighted tile level for the given
    multipliers. A level that does not follow the multipliers of the others (for
    example one that still contains background) has a large value; NaN without weight.
    """
    used = np.isfinite(lines) & (weights > 0)
    w = np.where(used, weights, 0.0).astype(np.float64)
    a = np.where(used, lines + offset, 1.0).astype(np.float64)
    m = np.where(np.isfinite(multiplier), multiplier, 1.0).astype(np.float64)
    wm = w * m[None, None]
    with np.errstate(divide="ignore", invalid="ignore"):
        target = (wm * a).sum(axis=(2, 3)) / w.sum(axis=(2, 3))
        resid = np.abs(a * m[None, None] / target[:, :, None, None] - 1.0)
        out = (w * resid).sum(axis=(0, 2, 3)) / w.sum(axis=(0, 2, 3))
    return out


def outlier_levels(
    lines: np.ndarray,
    weights: np.ndarray,
    offset: float,
    k: float = 4.0,
    min_levels: int = 5,
) -> Tuple[List[int], np.ndarray, np.ndarray]:
    """Find percentile levels that disagree with the others about the multipliers.

    Each active level's residual (``level_residuals``) is measured with multipliers
    fitted on the other levels. The worst level is dropped if it is more than ``k``
    robust standard deviations (1.4826 * MAD) above the median residual, at least twice
    it and above 0.01; this repeats until nothing is flagged or ``min_levels`` remain.

    Parameters
    ----------
    lines : numpy.ndarray
        ``q - b`` (C, K, Z, Y).
    weights : numpy.ndarray
        Weight per value (C, K, Z, Y).
    offset : float
        The offset.
    k : float, default=4.0
        Robust standard deviations above the median residual.
    min_levels : int, default=5
        Never leave fewer levels than this.

    Returns
    -------
    excluded : list of int
        Indices of the excluded levels.
    weights : numpy.ndarray
        The weights with those levels set to 0.
    residuals : numpy.ndarray
        Residual of every level (an excluded level keeps the value it had when
        it was dropped).
    """
    weights = weights.copy()
    active = [i for i in range(lines.shape[1]) if (weights[:, i] > 0).any()]
    excluded: List[int] = []
    shown = np.full(lines.shape[1], np.nan)
    while True:
        # residual of each level with the multipliers fitted WITHOUT it
        res = np.full(lines.shape[1], np.nan)
        for i in active:
            w_i = weights.copy()
            w_i[:, i] = 0.0
            m, _ = _solve(lines, w_i, offset)
            only = np.zeros_like(weights)
            only[:, i] = weights[:, i]
            res[i] = level_residuals(lines, only, offset, m)[i]
        for i in active:
            shown[i] = res[i]
        if len(active) <= min_levels:
            break
        r = res[active]
        if not np.isfinite(r).any():
            # no level has a residual: nothing to compare
            break
        med = float(np.nanmedian(r))
        mad = float(np.nanmedian(np.abs(r - med)))
        worst = active[int(np.nanargmax(r))]
        if not (
            res[worst] > med + k * 1.4826 * mad
            and res[worst] > 2.0 * med
            and res[worst] > 0.01
        ):
            break
        excluded.append(worst)
        active.remove(worst)
        weights[:, worst] = 0.0
    return excluded, weights, shown


def fit_offset(
    tiles: List[TileStats],
    settings: Optional[PercentileSettings] = None,
    fixed_offset: Optional[float] = None,
) -> PercentileFit:
    """Fit the shared offset and the (z, y) multipliers.

    Parameters
    ----------
    tiles : list of TileStats
        The reference tiles of one channel (at least 2; 3 or more give a
        standard error).
    settings : PercentileSettings, optional
        Fit settings.
    fixed_offset : float, optional
        Skip the search and the significance test and solve the multipliers at
        this offset (used to compare offsets); ``estimate`` is then this value
        and the standard error is NaN.

    Returns
    -------
    PercentileFit
        The offset is applied (``offset``) only if ``|estimate| >=
        min_significance * standard_error``; the multipliers are always solved
        at the applied offset.
    """
    settings = settings or PercentileSettings()
    lines, tissue = _stack(tiles)
    n_tiles = len(tiles)
    _, n_z, n_y = tissue.shape

    valid_high = lines[:, -1][tissue > 0]
    typical = float(np.median(valid_high)) if valid_high.size else float("nan")
    if not np.isfinite(typical) or typical <= 0:
        nan_m = np.full((n_z, n_y), np.nan, dtype=np.float32)
        return PercentileFit(0.0, float("nan"), float("nan"), nan_m)
    valid_low = lines[:, 0][tissue > 0]
    limit = settings.max_offset_fraction * float(np.median(valid_low))
    if not limit > 0:
        nan_m = np.full((n_z, n_y), np.nan, dtype=np.float32)
        return PercentileFit(0.0, float("nan"), float("nan"), nan_m)
    # values clipped at the most negative offset of the search are left out
    weights = np.where(lines > limit, tissue[:, None], 0.0).astype(np.float32)

    # search range [bottom, top] within +-limit
    bottom, top = offset_range(limit, settings.min_offset, settings.max_offset)
    estimate = (
        float(fixed_offset)
        if fixed_offset is not None
        else _search(lines, weights, bottom, top)
    )
    excluded: List[int] = []
    shown = np.full(lines.shape[1], np.nan)
    if settings.exclude_outlier_levels:
        excluded, weights, shown = outlier_levels(
            lines, weights, estimate, settings.outlier_k, settings.min_levels
        )
        if excluded and fixed_offset is None:
            estimate = _search(lines, weights, bottom, top)
    objective_zero = _ratio_f(lines, weights, 0.0)
    objective_estimate = _ratio_f(lines, weights, estimate)

    tile_estimates: List[float] = []
    se = float("nan")
    if n_tiles >= 3 and fixed_offset is None:
        for leave in range(n_tiles):
            keep = [i for i in range(n_tiles) if i != leave]
            tile_estimates.append(_search(lines[keep], weights[keep], bottom, top))
        e = np.asarray(tile_estimates)
        se = float(np.sqrt((n_tiles - 1) / n_tiles * np.sum((e - e.mean()) ** 2)))

    # an estimate at the end of the search range is not identified: not applied
    interior = (estimate > -BOUNDARY_FRACTION * limit or bottom > -limit) and (
        estimate < BOUNDARY_FRACTION * limit or top < limit
    )
    significant = (
        interior
        and np.isfinite(se)
        and se > 0
        and abs(estimate) >= settings.min_significance * se
    )
    applied = (
        float(fixed_offset)
        if fixed_offset is not None
        else float(estimate)
        if significant
        else 0.0
    )
    final_weights = np.where(lines + applied > MIN_SCALER, tissue[:, None], 0.0)
    if excluded:
        final_weights[:, excluded] = 0.0
    multiplier, _ = _solve(lines, final_weights.astype(np.float32), applied)
    rows_used = [int((final_weights[i].min(axis=0) > 0).sum()) for i in range(n_tiles)]
    return PercentileFit(
        applied,
        float(estimate),
        se,
        multiplier,
        tile_estimates,
        float(objective_zero),
        float(objective_estimate),
        rows_used,
        n_z * n_y,
        float(limit),
        list(settings.levels()),
        [float(settings.levels()[i]) for i in excluded],
        [float(v) for v in shown],
    )


def offset_range(
    limit: float, lower: Optional[float] = None, upper: Optional[float] = None
) -> Tuple[float, float]:
    """Search range ``(bottom, top)``: ``[-limit, limit]`` cut to ``[lower, upper]``.

    A bound outside that range gives the ``limit``-wide interval next to the bound.

    Raises
    ------
    ValueError
        If ``lower > upper``.
    """
    if lower is not None and upper is not None and lower > upper:
        raise ValueError(f"min offset {lower:g} is above max offset {upper:g}")
    top = limit if upper is None else min(limit, float(upper))
    bottom = -limit if lower is None else max(-limit, float(lower))
    if upper is not None and top < bottom:  # the whole usual range is above the bound
        bottom = top - limit
    if lower is not None and bottom > top:  # ... or below it
        top = bottom + limit
    return bottom, top


def multiplier_to_scaler(multiplier: np.ndarray) -> np.ndarray:
    """Scaler map for the correction TIFF: the multiplier, 1e-9 where invalid."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        ok = np.isfinite(multiplier) & (multiplier > 0)
    return np.where(ok, multiplier, 1e-9).astype(np.float32)
