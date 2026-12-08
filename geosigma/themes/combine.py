# -*- coding: utf-8 -*-
#
# GeoSigma — original work.
# Author:     Rasmus Bødker Madsen (rbm@geus.dk)
# Co-authors: Frederik Falk; Claude (Anthropic)
"""Combine per-theme variance grids into the final per-layer variance map.

Mirrors the assembly in the MATLAB ``Main.m`` (the ``final_variance_themes``
block), kept **verbatim**:

* themes combine as independent Gaussian precisions —
  ``final = 1 / sum(1 / theme)`` over the theme axis. A theme with ``+inf``
  variance contributes exactly ``1/inf = 0`` precision. Note the builder's
  no-information sentinel is the finite ``NODATA_VARIANCE`` (``100000``), which
  contributes a small but **non-zero** precision (``1e-5``), not 0 — this is
  faithful to the MATLAB, which uses the same ``100000`` sentinel (so a cell
  where all ``N`` themes are no-information combines to ``100000 / N``);
* the model's background variance (the model theme, or a constant per layer)
  enters as the required ``prior`` argument of :func:`combine_variances`; it is
  one more term in the precision sum and bounds the combined variance;
* the result is floored from below by a depth-dependent minimum,
  ``min_map = (fraction * (terrain - layer_bottom))^2`` (``get_minimum_map.m``,
  where ``fraction`` is 0.01). The fraction is a required argument of
  :func:`minimum_map`; the Danish value is :data:`DANISH_VARIANCE_FLOOR_FRACTION`;
* :func:`corr_map` builds the zero-thickness tie grid from wells
  (``get_corr_maps.m``), used downstream to enforce pinch-outs.

Note: the MATLAB ``Main.m`` adds ``0.0625`` to the peat layers before flooring;
that branch is part of the excluded peatland subsystem and is **not** ported.
"""

from __future__ import annotations

import warnings

import numpy as np

from .base import NODATA_VARIANCE, require_ascending

#: Depth floor of the Danish national model (``get_minimum_map.m``): the
#: standard deviation of a layer boundary is at least 1 % of its depth below
#: terrain. A named example for :func:`minimum_map`, never applied unless passed.
DANISH_VARIANCE_FLOOR_FRACTION = 0.01


class GeoSigmaWarning(UserWarning):
    """Warning about a modelling choice that GeoSigma accepts but questions."""


class ChoiceWarning(GeoSigmaWarning):
    """A choice made for the user by a built-in spec or a helper function.

    Sent when GeoSigma decides something the data do not say, for example a
    spec that fills a missing ``doi`` or ignores a ``doi`` the data carry, or
    :func:`geosigma.preprocess.doi.resolve_doi` estimating one. The result is
    computed as described; the message says what was chosen and what to do
    instead. Silence just these messages with::

        warnings.filterwarnings("ignore", category=ChoiceWarning)
    """


def constant_prior(variance_per_layer, shape):
    """Constant background variance per layer, for use as ``prior``.

    The minimal answer to "how uncertain is the model where no data say
    anything?": one variance per layer, the same at every cell. A model theme
    (:func:`~geosigma.themes.model_theme.model_theme`) that varies with depth and
    model quality is usually the better answer; see choice 13 in
    ``docs/bring_your_own_data.md``.

    Parameters
    ----------
    variance_per_layer : sequence of float, length n_layers
        Background variance [m²] of each layer boundary. Must be positive and
        finite.
    shape : tuple (ny, nx)
        Grid shape.

    Returns
    -------
    ndarray, shape (ny, nx, n_layers)
    """
    var = np.asarray(variance_per_layer, dtype=float)
    if var.ndim != 1 or var.size == 0:
        raise ValueError("variance_per_layer must be a non-empty 1-D sequence")
    if not np.all(np.isfinite(var) & (var > 0)):
        raise ValueError("variance_per_layer must be positive and finite")
    ny, nx = shape
    return np.broadcast_to(var, (int(ny), int(nx), var.size)).copy()


def combine_variances(themes, *, prior):
    """Combine theme variance grids as parallel precisions.

    Parameters
    ----------
    themes : sequence of ndarray, each shape (ny, nx, n_layers)
        Per-theme variance grids on the same grid. Use ``+inf`` where a theme
        should contribute exactly zero precision. The builder instead emits the
        finite :data:`geosigma.themes.base.NODATA_VARIANCE` (``100000``)
        sentinel for no-information cells, which contributes a small non-zero
        precision (``1e-5``); both are accepted and combined verbatim, matching
        the MATLAB (which uses the ``100000`` sentinel throughout).
    prior : ndarray of shape (ny, nx, n_layers), or None
        **Required, keyword-only.** The background variance of the model: how
        uncertain each layer boundary is where no data say anything. Usually a
        model theme (:func:`~geosigma.themes.model_theme.model_theme`), at least
        :func:`constant_prior`. It enters the combine as one more theme,
        appended **last** in the precision sum, so ``prior=X`` gives exactly the
        same result as passing ``X`` as the last element of ``themes``. Because
        it is part of the sum, the combined variance can never exceed it.

        Pass ``prior=None`` to combine the themes alone. This is a deliberate
        choice (for example when the model theme is already in ``themes``, as
        in a MATLAB-parity run that must keep the MATLAB theme order). A
        :class:`GeoSigmaWarning` is then issued if any cell is informed by no
        theme, or the combined variance reaches ``NODATA_VARIANCE``: those cells
        hold a sentinel-derived value (``100000 / N`` and similar), not a
        meaningful variance.

    Returns
    -------
    ndarray, shape (ny, nx, n_layers)
        ``1 / sum(1 / theme)`` over the themes (and the prior) — the combined
        variance.
    """
    if len(themes) == 0:
        raise ValueError("combine_variances requires at least one theme grid")
    grids = list(themes) if prior is None else [*themes, prior]
    stack = np.stack([np.asarray(t, dtype=float) for t in grids], axis=-1)
    with np.errstate(divide="ignore", invalid="ignore"):
        precision = np.sum(1.0 / stack, axis=-1)
        combined = 1.0 / precision

    if prior is None:
        with np.errstate(invalid="ignore"):
            suspect = ~informed_mask(themes) | ~(combined < NODATA_VARIANCE)
        n_suspect = int(np.count_nonzero(suspect))
        if n_suspect:
            warnings.warn(
                f"combine_variances(prior=None): {n_suspect} of {suspect.size} "
                "cell-layers are informed by no theme or reach NODATA_VARIANCE, "
                "so they hold a sentinel-derived value, not a meaningful variance. "
                "Pass the model's background variance as `prior` (a model theme, "
                "or constant_prior(...)); see choice 13 in "
                "docs/bring_your_own_data.md.",
                GeoSigmaWarning,
                stacklevel=2,
            )
    return combined


def informed_mask(themes):
    """Cells where at least one theme carries information.

    A theme carries information at a cell when its variance there is finite and
    below the :data:`~geosigma.themes.base.NODATA_VARIANCE` sentinel. ``NaN``,
    ``+inf`` and the sentinel all mean "no information".

    This is for **export only** (see :func:`geosigma.themes.io.write_display_stack`):
    after :func:`combine_variances` "no information" is no longer a single value
    (``N`` sentinel themes combine to ``NODATA_VARIANCE / N``), so it has to be
    decided from the per-theme grids, before combining.

    Parameters
    ----------
    themes : sequence of ndarray, each shape (ny, nx, n_layers)
        The same per-theme grids passed to :func:`combine_variances`.

    Returns
    -------
    ndarray of bool, shape (ny, nx, n_layers)
    """
    if len(themes) == 0:
        raise ValueError("informed_mask requires at least one theme grid")
    stack = np.stack([np.asarray(t, dtype=float) for t in themes], axis=-1)
    with np.errstate(invalid="ignore"):
        informative = np.isfinite(stack) & (stack < NODATA_VARIANCE)
    return np.any(informative, axis=-1)


def minimum_map(terrain, layer_bottoms, *, fraction):
    """Depth-dependent variance floor ``(fraction * (terrain - bottom))^2`` per layer.

    The floor says that no layer boundary is known better than a fixed fraction
    of its depth below terrain, whatever the data say. It models uncertainty
    that builds up with depth in boreholes: a borehole that deviates from the
    vertical, and depths measured along it, put a deep pick less precisely in
    place than a shallow one. At the terrain this uncertainty is zero, so the
    floor is zero there. The floor also stops very certain data points from
    locking the layer boundaries in the Gaussian simulation.

    The floor is meant for the borehole theme, but like the MATLAB ``Main.m``
    it is applied to the combined variance (:func:`apply_floor`). In practice it
    only changes cells driven by boreholes: elsewhere the combined variance is
    already above it.

    Parameters
    ----------
    terrain : ndarray, shape (ny, nx)
        Terrain / top-surface elevation.
    layer_bottoms : sequence of ndarray, each (ny, nx), or ndarray (ny, nx, n_layers)
        Bottom-surface elevation of each layer.
    fraction : float
        **Required, keyword-only.** The smallest standard deviation of a
        boundary, as a fraction of its depth below terrain (0.01 = 1 %). There
        is no default. :data:`DANISH_VARIANCE_FLOOR_FRACTION` (0.01) is the
        Danish national model's value; pass it explicitly only if you mean to
        use it. ``0`` gives a zero floor, i.e. no floor.

    Returns
    -------
    ndarray, shape (ny, nx, n_layers)
    """
    fraction = float(fraction)
    if not (np.isfinite(fraction) and fraction >= 0):
        raise ValueError(f"fraction must be finite and >= 0, got {fraction!r}")
    terrain = np.asarray(terrain, dtype=float)
    if isinstance(layer_bottoms, np.ndarray) and layer_bottoms.ndim == 3:
        bottoms = layer_bottoms
    else:
        bottoms = np.stack([np.asarray(b, dtype=float) for b in layer_bottoms], axis=-1)
    depth = terrain[:, :, None] - bottoms
    return (fraction * depth) ** 2


def apply_floor(variance, min_map):
    """Raise ``variance`` to at least ``min_map`` element-wise (the MATLAB floor).

    Equivalent to ``np.maximum`` but written to match the MATLAB
    ``floor_filter = variance < min_map; variance(floor_filter) = min_map(...)``.
    """
    variance = np.array(variance, dtype=float, copy=True)
    below = variance < min_map
    variance[below] = np.asarray(min_map, dtype=float)[below]
    return variance


def corr_map(
    grid_x, grid_y, well_x, well_y, well_quality, zero_thickness, dx=None, dy=None
):
    """Zero-thickness tie grid from wells (``get_corr_maps.m``).

    Each well flagged with a zero layer thickness stamps its quality rating into
    the grid cell it falls in; all other cells are ``NaN`` ("no tie").

    Parameters
    ----------
    grid_x, grid_y : ndarray
        1-D ascending coordinate axes (east, north).
    well_x, well_y : ndarray, shape (nwells,)
        Well coordinates.
    well_quality : ndarray, shape (nwells,)
        Per-well quality rating — the **full, unfiltered** per-well array (the
        MATLAB ``wellsp.bor_qual``), not pre-filtered to the zero-thickness
        subset. See the note on quality indexing below. Same convention as the
        well theme (:class:`~geosigma.themes.well.WellSet`): **1 = best (most
        reliable)**, higher = worse. The value is stamped into the grid as is,
        so a source rated the other way round (high = good) must be converted
        first.
    zero_thickness : ndarray of bool, shape (nwells,)
        True for wells with a defined zero layer thickness (the only ones used).
    dx, dy : float, optional
        Cell sizes; default to the spacing of ``grid_x`` / ``grid_y``.

    Returns
    -------
    ndarray, shape (ny, nx)
        Tie grid: the quality rating of the zero-thickness well in its cell
        (1 = best), ``NaN`` away from zero-thickness wells. Row 0 is
        ``grid_y[0]``, the **south** edge, as everywhere in
        :mod:`geosigma.themes`; ``np.flipud`` it before pairing with a
        north-up raster.

    Raises
    ------
    ValueError
        If ``grid_x`` or ``grid_y`` is not strictly ascending.

    Notes
    -----
    The MATLAB used a hardcoded 100 m cell size and ``ceil`` indexing from the
    lower-left corner; here the spacing is taken from the axes. The cell index is
    ``ceil((coord - min) / d) - 1`` (0-based), reproducing the MATLAB ``ceil``
    binning relative to the lower-left corner. Wells whose index falls outside
    the grid are **dropped**, not clamped onto the edge. That includes a well
    lying exactly on ``min(grid_x)`` or ``min(grid_y)``, whose ``ceil(0) - 1``
    is ``-1`` -- the same index MATLAB would reject as ``0`` in 1-based terms.

    **Quality indexing is bit-faithful to MATLAB.** ``get_corr_maps.m`` takes the
    zero-thickness wells' *coordinates* (``xutm``/``yutm`` filtered by the
    zero-thickness flag) but their *quality* from the unfiltered ``bor_qual`` by
    position — i.e. the first ``n_zwells`` entries, ``zwells_q = wellsp.bor_qual``
    then ``curq = zwells_q(a)``. This means well ``a``'s coordinate is paired with
    the ``a``-th well's quality overall, not the ``a``-th zero-thickness well's.
    That is almost certainly a MATLAB bug, but it is reproduced here so the
    validation comparison against the MATLAB maps is clean (see the open question
    in ``TRANSLATION_PLAN.md``). When the zero-thickness wells are the leading
    wells, the two interpretations coincide.
    """
    grid_x = require_ascending("grid_x", grid_x)
    grid_y = require_ascending("grid_y", grid_y)
    nx, ny = grid_x.size, grid_y.size
    if dx is None:
        dx = float(grid_x[1] - grid_x[0])
    if dy is None:
        dy = float(grid_y[1] - grid_y[0])

    grid = np.full((ny, nx), np.nan)
    zt = np.asarray(zero_thickness, dtype=bool)
    if not zt.any():
        return grid

    n_zwells = int(zt.sum())
    wx = np.asarray(well_x, dtype=float)[zt]
    wy = np.asarray(well_y, dtype=float)[zt]
    # Bit-faithful to get_corr_maps.m: quality comes from the unfiltered array
    # by position (first n_zwells entries), NOT from the zero-thickness subset.
    wq = np.asarray(well_quality, dtype=float)[:n_zwells]

    llx = grid_x.min()
    lly = grid_y.min()
    ix = np.ceil((wx - llx) / dx).astype(int) - 1
    iy = np.ceil((wy - lly) / dy).astype(int) - 1
    inside = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny)
    grid[iy[inside], ix[inside]] = wq[inside]
    return grid
