# -*- coding: utf-8 -*-
#
# GeoSigma — original work.
# Author:     Rasmus Bødker Madsen (rbm@geus.dk)
# Co-authors: Frederik Falk; Claude (Anthropic)
"""Shared engine for the variance-map themes.

What a "theme" is
-----------------
A *theme* is **a type of information source and the uncertainty model attached
to it** — not a data source and not a particular dataset. An information source
is anything that constrains where a layer boundary sits: a geophysical survey, a
borehole, a geological interpretation, a digitised cross-section, and so on. The
engine never touches the raw data. It is fed only:

* the **x, y locations** where a source of one type informs the boundary, and
* the per-location **attributes** that govern the uncertainty there — the
  interpreted boundary *depth* at that location, the layer *thickness*, the
  source's *depth-of-investigation*, etc.

From those, plus the *distance* from each grid cell to the informed locations
around it, it computes the **variance of interpreting that layer boundary's depth
given this type of information**. The deeper the boundary and the farther a cell
is from an informed location, the larger the variance — exactly how that grows
is the theme's parameterisation. The built-in themes happen to be geophysical
(PACES, GAMMALOG, RESLOG, REFSEIS, fewTEM, manyTEM, tTEM), but that is
incidental: a borehole or geological-interpretation theme is just another spec.

The algorithm (the same for every theme, only the parameters differ)
--------------------------------------------------------------------
1. **Complexity -> range.** A geological-complexity class grid is mapped to an
   effective correlation range per layer (:class:`RangeGroup`).
2. **Windowed point selection.** Slide a ``±search_radius``-cell window over
   the grid. How the informing point is chosen is ``ThemeSpec.selection``:

   * ``"min_variance"`` (default; Madsen et al. 2026, Appendix A, Eq. 13) —
     per layer, every point in the window that *reaches* the layer (the depth
     criterion ``mask_fn`` does not fire on its own attributes, its depth is
     finite, the layer is active) gives a certainty
     ``cert_fun(dist, range, kernel, 1/var0)`` from its own ``var0`` and
     ``kernel``; the cell keeps the highest. See :func:`windowed_min_variance`.
   * ``"nearest"`` (the MATLAB method) — pick the single *nearest* point once
     for all layers, reduce the attributes of equally near points
     (mean / min / max / first), then apply ``mask_fn`` to the cell. See
     :func:`windowed_nearest`.
3. **Certainty -> variance.** ``variance = 1 / cert``; cells with no informing
   location get the :data:`NODATA_VARIANCE` sentinel, as do cells the depth
   criterion excludes (e.g. the boundary lies below the source's
   depth-of-investigation).

Two knobs, two source archetypes
--------------------------------
The whole per-source behaviour is captured by two callables on the spec, and
between them they cover the common cases:

* ``mask_fn`` — the **depth criterion**: *can this source see the boundary at
  all?* When the boundary depth exceeds what the source reached, the source
  carries no information there. For a **borehole / well** this is the
  borehole's total depth: a layer deeper than the borehole is maximally
  uncertain from that well (``doi < depth``). For geophysics it is the
  method's depth-of-investigation.
* ``var0_fn`` — *how certain is the interpretation where the source does see
  the boundary?* Some methods have sensitivity that is roughly **constant with
  depth** (a flat ``var0``, e.g. reflection seismic); others **degrade with
  depth** (``var0`` grows with the boundary depth, e.g. PACES and the TEM
  methods). Either is just the formula chosen in the spec.

This module holds the generic, **source-agnostic, model-agnostic** machinery.
The per-theme numbers (search radius, range tables, the ``var0`` / ``kernel`` /
mask formulae, the certainty kernel) live in :mod:`geosigma.themes.themes` as
:class:`ThemeSpec` objects. Reading a particular source's data into locations +
attributes (e.g. the Danish ``.mat`` files, their column names, region
selection) is the job of *adapters* outside the library (see ``examples/``); the
engine only ever sees plain arrays.

Vectorisation
-------------
The original MATLAB nests two loops over grid cells (``ny * nx`` iterations).
Both selections instead loop over the (far fewer) **data points** and scatter
each point's contribution onto the block of grid cells whose search window
contains it. This removes the nested grid-cell loops entirely while reproducing
the window logic exactly; ``tests/test_themes.py`` asserts the ``"nearest"``
result is identical to a direct triple-loop port of the MATLAB code, and
``tests/test_selection.py`` checks ``"min_variance"`` against a direct
per-cell loop.

Coordinate convention
----------------------
``grid_x`` / ``grid_y`` are 1-D, **ascending** coordinate axes (east / north),
matching the MATLAB ``UTM_X`` / ``UTM_Y`` vectors. Returned grids are indexed
``[iy, ix]`` so that element ``[iy, ix]`` sits at ``(grid_x[ix], grid_y[iy])``.

Omitted: peatland / NPL
-----------------------
The MATLAB themes carry a peat-layer count ``NPL`` that (a) offsets the layer
origin and (b) prepends ``NPL`` constant-variance layers when
``include_peatlands`` is set. Both are intentionally dropped here (out of scope,
see ``CLAUDE.md``); the engine works purely in modelled-layer space
``0 .. n_layers-1``. Re-adding peat is an isolated wrapper that prepends constant
layers around this output — no engine change needed. The peat *content*
(``get_PL_themes``) is excluded entirely.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

#: Variance sentinel for "no information" cells (the MATLAB ``100000``).
NODATA_VARIANCE = 100000.0


def require_ascending(name: str, axis: np.ndarray) -> np.ndarray:
    """Return ``axis`` as a float array, or raise if it is not strictly ascending.

    Every theme builder bins coordinates against its axes assuming they
    ascend -- the MATLAB convention, ``LLy = min(UTM_Y)``, so output row 0
    is the **south** edge. A descending axis, which is what you get by
    reading coordinates off a north-up raster, does not fail on its own: the
    open windows ``lo < p < hi`` all become empty, and the theme comes back
    with no data in a single cell. This guard turns that into an error.
    """
    axis = np.asarray(axis, dtype=float)
    if axis.ndim != 1:
        raise ValueError(
            f"{name} must be a 1-D coordinate axis, got shape {axis.shape}"
        )
    if axis.size > 1 and not np.all(np.diff(axis) > 0):
        raise ValueError(
            f"{name} must be strictly ascending (row/column 0 = the south/west "
            "edge). For a north-up raster, build the ascending axis and flip "
            "the output with np.flipud before pairing it with the raster."
        )
    return axis


@dataclass
class ThemeData:
    """Model-agnostic inputs to a theme builder.

    Parameters
    ----------
    xs, ys : ndarray, shape (npoints,)
        Data-point coordinates (east, north), already deduplicated / date-filtered
        by the adapter.
    attributes : mapping of str -> ndarray, shape (npoints, n_layers)
        Per-point, per-layer model attributes the theme needs (e.g. ``"depth"``,
        ``"thick"``, ``"doi"``). A 1-D ``(npoints,)`` array is broadcast across
        layers. Which attributes are required is declared by the
        :class:`ThemeSpec`.
    complexity : ndarray of shape (ny, nx), optional
        Geological-complexity class grid (integer classes; ``0`` = unknown ->
        masked, ``1..n`` = complexity classes). Indexed ``[iy, ix]``. It must
        be in GeoSigma's internal order: a **higher class is more complex**
        (``1`` = least complex). A map coded the other way round is reversed
        when it is read (:func:`geosigma.themes.data_io.read_complexity_grid`,
        or ``order`` in a ThemeData manifest). The complexity map is a
        **Danish-specific** input (four classes, applied to the Quaternary). It
        is **optional**: when ``None`` (the default) the engine assumes a
        uniform complexity class ``1`` (the least complex) everywhere — i.e. a
        flat correlation range with no complexity dependence (the first
        non-unknown entry of each group's ``range_by_complexity``).
    """

    xs: np.ndarray
    ys: np.ndarray
    attributes: Mapping[str, np.ndarray]
    complexity: Optional[np.ndarray] = None


#: A layer selector for a :class:`RangeGroup`. One of:
#:
#: * the string ``"all"`` — every modelled layer;
#: * a 2-tuple ``(start, stop)`` of **0-based, inclusive** layer indices; either
#:   end may be ``None`` (``start=None`` -> first layer, ``stop=None`` -> last
#:   layer). This is the contiguous-range form;
#: * an explicit iterable of **0-based** layer indices (e.g. ``[0, 2, 5]``).
#:
#: Note the deliberate type split: a *tuple* is an inclusive range, a *list* is
#: an explicit index set. The YAML front-end (:mod:`geosigma.themes.spec_io`)
#: turns 1-based labels like ``"L01-L13"`` into the tuple form before
#: construction, so the engine itself never parses labels.
LayerSelector = Union[str, Tuple[Optional[int], Optional[int]], Sequence[int]]


@dataclass
class RangeGroup:
    """One group of layers sharing a complexity -> correlation-range table.

    This is the **model-agnostic** replacement for the Danish-specific
    ``n_prereq`` switch. A theme's range behaviour is a *list* of these groups
    (``ThemeSpec.range_model``), which must together cover every modelled layer
    exactly once:

    * **No regime change** — a single group with ``layers="all"``.
    * **Danish two-regime** (Quaternary / pre-Quaternary) — two groups split at
      the boundary layer.
    * **Per-layer variation** — one group per layer.

    Parameters
    ----------
    layers : LayerSelector
        Which modelled layers this group covers (see :data:`LayerSelector`).
    range_by_complexity : sequence of float
        Correlation range per complexity class. Index ``0`` is the *unknown*
        class (never used — class-0 cells are masked); index ``k >= 1`` is the
        range for class ``k`` in the internal order, where a higher class is
        more complex (index ``1`` = least complex). A length-5 list
        ``[unused, c1, c2, c3, c4]`` matches the Danish convention (e.g.
        ``[100, 500, 400, 250, 100]``: 500 m for the least complex class, 100 m
        for the most complex), but any length >= 2 is accepted.
    """

    layers: LayerSelector
    range_by_complexity: Sequence[float]


@dataclass
class ThemeSpec:
    """Per-theme parameters and formulae (the only thing that differs per theme).

    The three callables receive a mapping ``attrs`` of reduced attribute grids
    (each ``(ny, nx, n_layers)``) and must return arrays broadcastable to
    ``(ny, nx, n_layers)``. They encode the theme's ``var0``/``kernel``/mask
    formulae *verbatim* from the MATLAB source — the statistical model is never
    altered here.

    ``range_model`` is the model-agnostic per-layer correlation-range
    configuration (a list of :class:`RangeGroup`). It replaces the former
    Danish-specific ``n_prereq`` + two-table fields; the Danish two-regime case
    is now just a two-group ``range_model`` (see
    :mod:`geosigma.themes.themes`).
    """

    name: str
    search_radius: int
    range_model: Sequence[RangeGroup]
    cert_fun_name: str
    attributes: Sequence[str]
    reducers: Mapping[str, str]
    var0_fn: Callable[[Mapping[str, np.ndarray]], np.ndarray]
    kernel_fn: Callable[[Mapping[str, np.ndarray]], np.ndarray]
    mask_fn: Callable[[Mapping[str, np.ndarray]], np.ndarray]
    #: Optional subset of layer indices that receive data; others -> NODATA.
    active_layers: Optional[Sequence[int]] = None
    #: Optional fix-up of the attributes before var0/kernel/mask: PACEP/MEP fill
    #: a NaN depth-of-investigation with a constant / the mean DOI. Receives and
    #: returns the ``attrs`` mapping and must work element by element. With
    #: ``selection="min_variance"`` it gets each point's attributes
    #: ``(npoints, n_layers)``; with ``"nearest"`` the reduced cell attributes
    #: ``(ny, nx, n_layers)``, after the window pass, as in MATLAB (which is not
    #: equivalent: a mixed NaN/valid tie set reduces to NaN, then gets filled).
    post_reduce_fn: Optional[
        Callable[[Mapping[str, np.ndarray]], Mapping[str, np.ndarray]]
    ] = None
    #: Allow a legacy MATLAB certainty kernel (``ILM_sep2023``, ``RBM_oct2023``;
    #: see :data:`~geosigma.themes.certainty_functions.LEGACY_CERTAINTY_FUNCTIONS`)
    #: as ``cert_fun_name``. Only for reproducing MATLAB runs.
    allow_legacy_cert_fun: bool = False
    #: What to do with data points that have no ``doi`` (NaN), for a spec that
    #: reads ``doi`` (``"doi"`` in ``attributes``); ignored otherwise. Checked
    #: per data point, before the window pass:
    #:
    #: * ``"omit"`` (default) -- leave those points out, with a
    #:   :class:`~geosigma.themes.combine.GeoSigmaWarning` giving the count and
    #:   share. Without a ``doi`` the spec cannot tell which boundaries a point
    #:   sees, and GeoSigma never makes one up.
    #: * ``"raise"`` -- stop with a ``ValueError`` before anything is computed.
    #: * ``"fill"`` -- keep them; the spec's ``post_reduce_fn`` fills the
    #:   missing ``doi`` (per point, or per cell with ``selection="nearest"``).
    #:   Requires a ``post_reduce_fn``. Only the Danish PACEP and MEP specs use
    #:   it.
    #:
    #: When ``doi`` is given per layer, a point counts as missing if any layer
    #: lacks it.
    missing_doi: str = "omit"
    #: Largest share of the data points that ``"omit"`` may remove. When more
    #: points lack ``doi`` -- including when the ``doi`` attribute is absent or
    #: empty -- :func:`build_theme` raises a ``ValueError`` instead of silently
    #: dropping most of the theme. Raise it (up to ``1.0``) when the loss is
    #: intended. Not used with ``missing_doi="fill"``.
    max_missing_doi_fraction: float = 0.5
    #: For ``missing_doi="fill"``: what the missing ``doi`` is filled with, in
    #: words, for the :class:`~geosigma.themes.combine.ChoiceWarning` sent
    #: when the data have points without ``doi`` (e.g. ``"15 m"``).
    missing_doi_fill: str = ""
    #: How each cell picks the data point that informs it, per layer:
    #:
    #: * ``"min_variance"`` (default) -- among the points in the cell's window
    #:   that reach the layer, the one that gives the lowest variance at the
    #:   cell (Madsen et al. 2026, Appendix A, Eq. 13). A point reaches a layer
    #:   when ``mask_fn`` does not fire on the point's own attributes, its
    #:   ``depth`` is finite and the layer is active. ``var0`` and the kernel
    #:   come from the point's own attributes, the range from the cell.
    #:   ``post_reduce_fn`` runs on the points' attributes first (so PACEP/MEP
    #:   fill a missing ``doi`` per point). ``reducers`` are not used and may
    #:   be empty.
    #: * ``"nearest"`` -- the nearest point in the window, once for all layers,
    #:   with ``reducers`` over equally near points; ``post_reduce_fn`` and the
    #:   mask then act on the reduced cell attributes. This is the MATLAB
    #:   method; the validation harness sets it.
    selection: str = "min_variance"

    def __post_init__(self):
        if self.selection not in SELECTION_MODES:
            raise ValueError(
                f"ThemeSpec {self.name!r}: selection must be one of "
                f"{SELECTION_MODES}, got {self.selection!r}"
            )
        if self.selection == "nearest":
            lacking = [a for a in self.attributes if a not in (self.reducers or {})]
            if lacking:
                raise ValueError(
                    f"ThemeSpec {self.name!r}: selection='nearest' reduces "
                    f"equally near points and needs a reducer for {lacking} "
                    f"(one of {_REDUCERS})"
                )
        if self.missing_doi not in MISSING_DOI_POLICIES:
            raise ValueError(
                f"ThemeSpec {self.name!r}: missing_doi must be one of "
                f"{MISSING_DOI_POLICIES}, got {self.missing_doi!r}"
            )
        if self.missing_doi == "fill" and self.post_reduce_fn is None:
            raise ValueError(
                f"ThemeSpec {self.name!r}: missing_doi='fill' needs a "
                "post_reduce_fn that fills the missing doi"
            )
        frac = float(self.max_missing_doi_fraction)
        if not 0.0 <= frac <= 1.0:
            raise ValueError(
                f"ThemeSpec {self.name!r}: max_missing_doi_fraction must lie in "
                f"[0, 1], got {self.max_missing_doi_fraction!r}"
            )


#: Allowed values of :attr:`ThemeSpec.missing_doi`.
MISSING_DOI_POLICIES = ("omit", "raise", "fill")

#: Allowed values of :attr:`ThemeSpec.selection`.
SELECTION_MODES = ("min_variance", "nearest")

_REDUCERS = ("mean", "min", "max", "first")


def _broadcast_attr(arr: np.ndarray, n_layers: int) -> np.ndarray:
    """Return ``arr`` shaped ``(npoints, n_layers)``, broadcasting a 1-D array."""
    arr = np.asarray(arr, dtype=float)
    if arr.ndim == 1:
        arr = np.repeat(arr[:, None], n_layers, axis=1)
    if arr.shape[1] != n_layers:
        raise ValueError(
            f"attribute has {arr.shape[1]} layer columns, expected {n_layers}"
        )
    return arr


def windowed_nearest(
    xs: np.ndarray,
    ys: np.ndarray,
    grid_x: np.ndarray,
    grid_y: np.ndarray,
    search_radius: int,
    attributes: Mapping[str, np.ndarray],
    reducers: Mapping[str, str],
    n_layers: int,
):
    """Vectorised windowed nearest-point pass.

    For every grid cell, find the nearest data point lying strictly inside the
    ``±search_radius``-cell coordinate window, and reduce the requested
    attributes over all points at exactly that minimum distance.

    Returns
    -------
    local_dist : ndarray, shape (ny, nx)
        Distance to the nearest in-window data point; ``NaN`` where the window
        held no points. (Layer-independent — the same for every layer.)
    reduced : dict of str -> ndarray, shape (ny, nx, n_layers)
        Each requested attribute, reduced over the minimum-distance ties for the
        ``mean``/``min``/``max`` reducers. The ``first`` reducer is the exception:
        it takes the value from the **first data point (lowest index) whose window
        contains the cell** — the whole window, not the tie set — matching the
        MATLAB ``local_X(i,j) = X(filt)(1)`` pattern (used by MEP's acquisition
        type). ``NaN`` where no point was found.

    Notes
    -----
    Loops over data points (not grid cells); each point scatters onto the block
    of cells whose window contains it. Distances use the same ``sqrt`` form and
    exact tie comparison as the MATLAB original, so the minimum-distance tie set
    matches bit-for-bit.
    """
    xs = np.asarray(xs, dtype=float)
    ys = np.asarray(ys, dtype=float)
    grid_x = require_ascending("grid_x", grid_x)
    grid_y = require_ascending("grid_y", grid_y)
    nx = grid_x.size
    ny = grid_y.size
    R = int(search_radius)

    for name in attributes:
        if reducers.get(name) not in _REDUCERS:
            raise ValueError(
                f"attribute {name!r} needs a reducer in {_REDUCERS}, "
                f"got {reducers.get(name)!r}"
            )
    attrs = {n: _broadcast_attr(attributes[n], n_layers) for n in attributes}

    # Per-cell window bounds (open interval), with edge clamping, as in MATLAB:
    #   ymin = UTM_Y[max(0, i-R)] ; ymax = UTM_Y[min(ny-1, i+R)]
    idx_y = np.arange(ny)
    idx_x = np.arange(nx)
    ylo = grid_y[np.maximum(0, idx_y - R)]
    yhi = grid_y[np.minimum(ny - 1, idx_y + R)]
    xlo = grid_x[np.maximum(0, idx_x - R)]
    xhi = grid_x[np.minimum(nx - 1, idx_x + R)]

    # ---- Pass 1: minimum in-window distance per cell -------------------------
    best = np.full((ny, nx), np.inf)
    npoints = xs.size
    for p in range(npoints):
        px, py = xs[p], ys[p]
        rows = np.nonzero((ylo < py) & (py < yhi))[0]
        if rows.size == 0:
            continue
        cols = np.nonzero((xlo < px) & (px < xhi))[0]
        if cols.size == 0:
            continue
        d = np.sqrt(
            (grid_x[cols][None, :] - px) ** 2 + (grid_y[rows][:, None] - py) ** 2
        )
        block = np.ix_(rows, cols)
        best[block] = np.minimum(best[block], d)

    local_dist = np.where(np.isfinite(best), best, np.nan)

    # ---- Pass 2: reduce attributes over minimum-distance ties ----------------
    tie_names = [n for n in attrs if reducers[n] != "first"]
    count = np.zeros((ny, nx), dtype=np.int64)
    accum = {}
    for name in tie_names:
        red = reducers[name]
        if red == "mean":
            accum[name] = np.zeros((ny, nx, n_layers))
        elif red == "min":
            accum[name] = np.full((ny, nx, n_layers), np.inf)
        else:  # max
            accum[name] = np.full((ny, nx, n_layers), -np.inf)

    for p in range(npoints):
        px, py = xs[p], ys[p]
        rows = np.nonzero((ylo < py) & (py < yhi))[0]
        if rows.size == 0:
            continue
        cols = np.nonzero((xlo < px) & (px < xhi))[0]
        if cols.size == 0:
            continue
        d = np.sqrt(
            (grid_x[cols][None, :] - px) ** 2 + (grid_y[rows][:, None] - py) ** 2
        )
        tie = d == best[np.ix_(rows, cols)]
        if not tie.any():
            continue
        ti, tj = np.nonzero(tie)
        gi = rows[ti]
        gj = cols[tj]
        np.add.at(count, (gi, gj), 1)
        for name in tie_names:
            vals = attrs[name][p]  # (n_layers,)
            red = reducers[name]
            if red == "mean":
                np.add.at(accum[name], (gi, gj), vals)
            elif red == "min":
                np.minimum.at(accum[name], (gi, gj), vals)
            else:
                np.maximum.at(accum[name], (gi, gj), vals)

    has = count > 0
    reduced = {}
    for name in tie_names:
        red = reducers[name]
        out = np.full((ny, nx, n_layers), np.nan)
        if red == "mean":
            np.divide(accum[name], count[:, :, None], out=out, where=has[:, :, None])
        else:
            out[has] = accum[name][has]
        reduced[name] = out

    # ---- Pass 3: "first point in window" reducer -----------------------------
    # Window membership (not the tie set) decides; the lowest-index point covering
    # a cell wins. Iterating points in order and writing only where not yet seen
    # makes "first" win. All "first" attributes share the same winning point, so a
    # single per-cell ``seen`` mask drives them together.
    first_names = [n for n in attrs if reducers[n] == "first"]
    if first_names:
        seen = np.zeros((ny, nx), dtype=bool)
        for name in first_names:
            reduced[name] = np.full((ny, nx, n_layers), np.nan)
        for p in range(npoints):
            px, py = xs[p], ys[p]
            rows = np.nonzero((ylo < py) & (py < yhi))[0]
            if rows.size == 0:
                continue
            cols = np.nonzero((xlo < px) & (px < xhi))[0]
            if cols.size == 0:
                continue
            block = np.ix_(rows, cols)
            new = ~seen[block]
            if not new.any():
                continue
            ri, ci = np.nonzero(new)
            gi = rows[ri]
            gj = cols[ci]
            for name in first_names:
                reduced[name][gi, gj, :] = attrs[name][p]
            seen[block] = True

    return local_dist, reduced


def _resolve_group_layers(layers: LayerSelector, n_layers: int) -> List[int]:
    """Resolve a :data:`LayerSelector` to a list of 0-based layer indices.

    Out-of-range endpoints are clamped to ``0 .. n_layers-1`` (so an open-ended
    or oversized range simply contributes the layers that exist); whether the
    groups then tile the layer axis correctly is checked by :func:`_range_map`.
    """
    if isinstance(layers, str):
        if layers.lower() == "all":
            return list(range(n_layers))
        raise ValueError(
            f"unknown layer selector string {layers!r}; expected 'all', a "
            f"(start, stop) tuple, or an explicit list of indices"
        )
    if isinstance(layers, tuple) and len(layers) == 2:
        start, stop = layers
        start = 0 if start is None else int(start)
        stop = n_layers - 1 if stop is None else int(stop)
        start = max(0, start)
        stop = min(n_layers - 1, stop)
        return list(range(start, stop + 1))
    return [int(i) for i in layers]


def _range_map(complexity, range_model, n_layers):
    """Build the per-layer effective-range grid from a complexity class grid.

    Class ``0`` (unknown) -> ``NaN`` (cell ends up masked). For each
    :class:`RangeGroup`, classes ``1..`` map through that group's
    ``range_by_complexity`` table and the result is written to the group's
    layers. The groups must cover every modelled layer **exactly once** — a gap
    or an overlap is a configuration error and raises ``ValueError``.

    This is the model-agnostic generalisation of the MATLAB ``rangemap`` logic:
    the Danish two-regime behaviour (base table for the Quaternary layers, a
    pre-Quaternary override from ``n_prereq`` onward) is reproduced exactly by a
    two-group ``range_model``.
    """
    complexity = np.asarray(complexity, dtype=float)
    ny, nx = complexity.shape
    rangemap = np.full((ny, nx, n_layers), np.nan)
    covered = np.zeros(n_layers, dtype=int)

    for group in range_model:
        layers = _resolve_group_layers(group.layers, n_layers)
        table = np.asarray(group.range_by_complexity, dtype=float)
        base = np.full((ny, nx), np.nan)
        for c in range(1, table.size):
            base[complexity == c] = table[c]
        for layer in layers:
            rangemap[:, :, layer] = base
            covered[layer] += 1

    missing = np.nonzero(covered == 0)[0]
    if missing.size:
        raise ValueError(
            f"range_model leaves layer(s) {missing.tolist()} uncovered; every "
            f"modelled layer (0..{n_layers - 1}) must belong to exactly one group"
        )
    overlap = np.nonzero(covered > 1)[0]
    if overlap.size:
        raise ValueError(
            f"range_model covers layer(s) {overlap.tolist()} in more than one "
            f"group; groups must be disjoint"
        )
    return rangemap


def build_theme(
    data: ThemeData,
    spec: ThemeSpec,
    grid_x: np.ndarray,
    grid_y: np.ndarray,
    n_layers: int,
    window_fn=windowed_nearest,
):
    """Build a per-layer variance grid for one information-source theme.

    Parameters
    ----------
    data : ThemeData
        The theme's data points and their per-point, per-layer attributes,
        already loaded and filtered by an adapter.
    spec : ThemeSpec
        What the theme does with them: which attributes it needs, how they
        are reduced, the certainty kernel and the complexity-dependent
        ranges. Built-in specs are in :mod:`geosigma.themes.themes`.
    grid_x, grid_y : ndarray, shape (nx,), (ny,)
        Cell-centre coordinate axes (east, north). Both must be **strictly
        ascending**, as in the MATLAB (``LLy = min(UTM_Y)``), so row 0 of
        the result is the **south** edge -- the opposite of a north-up
        raster as ``load_geotiff_grid`` returns it. ``np.flipud`` the result
        before pairing it with one. A descending axis raises rather than
        silently returning an empty theme.
    n_layers : int
        Number of modelled layers; the size of the result's last axis.
    window_fn : callable, optional
        The windowed nearest-source pass for ``selection="nearest"``,
        defaulting to the vectorised :func:`windowed_nearest`. Exposed as a
        seam so tests can substitute a direct triple-loop reference and assert
        the full pipeline is identical under either windowing implementation.
        Not used with ``selection="min_variance"``.

    Returns
    -------
    ndarray, shape (ny, nx, n_layers)
        The theme's variance map, row 0 = south (see ``grid_y``);
        :data:`NODATA_VARIANCE` where the theme carries no usable information
        (no informing location in window, unknown complexity, or the theme's
        depth/DOI mask).

    Raises
    ------
    ValueError
        If ``grid_x`` or ``grid_y`` is not strictly ascending. For a spec
        that reads ``doi``: if a data point has no ``doi`` and the spec has
        ``missing_doi="raise"``, or if more than ``max_missing_doi_fraction``
        of the points have none (see :class:`ThemeSpec`).

    Warns
    -----
    GeoSigmaWarning
        When data points without ``doi`` are omitted, and when points have
        ``doi <= 0`` (kept as they are). With ``selection="min_variance"``,
        when the spec sets ``reducers`` (they are not used).
    """
    grid_x = require_ascending("grid_x", grid_x)
    grid_y = require_ascending("grid_y", grid_y)

    data = _check_doi(spec, data, n_layers)

    if spec.selection == "min_variance":
        return _build_min_variance(data, spec, grid_x, grid_y, n_layers)

    local_dist, attrs = window_fn(
        data.xs,
        data.ys,
        grid_x,
        grid_y,
        spec.search_radius,
        {n: data.attributes[n] for n in spec.attributes},
        spec.reducers,
        n_layers,
    )

    if spec.post_reduce_fn is not None:
        attrs = spec.post_reduce_fn(attrs)

    rangemap = _range_map(
        _complexity_or_uniform(data, grid_x, grid_y), spec.range_model, n_layers
    )

    with np.errstate(invalid="ignore", divide="ignore"):
        var0map = spec.var0_fn(attrs)
        kernelmap = spec.kernel_fn(attrs)
        from .certainty_functions import certainty_function

        cert_fun = certainty_function(
            spec.cert_fun_name, allow_legacy=spec.allow_legacy_cert_fun
        )
        dist3 = np.repeat(local_dist[:, :, None], n_layers, axis=2)
        certmap = cert_fun(dist3, rangemap, kernelmap, 1.0 / var0map)
        grid = 1.0 / certmap

    grid[np.isnan(grid)] = NODATA_VARIANCE
    mask = spec.mask_fn(attrs)
    grid[mask] = NODATA_VARIANCE

    active = np.ones(n_layers, dtype=bool)
    if spec.active_layers is not None:
        active[:] = False
        active[np.asarray(spec.active_layers, dtype=int)] = True
        grid[:, :, ~active] = NODATA_VARIANCE

    _warn_nonpositive_inputs(spec, data, var0map, local_dist, mask, active, n_layers)
    return grid


def _layer_list(counts) -> str:
    """``"L02: 12, L05: 3"`` for the non-zero per-layer counts (1-based labels)."""
    return ", ".join(f"L{k + 1:02d}: {int(n)}" for k, n in enumerate(counts) if n)


def _warn_nonpositive_inputs(spec, data, var0map, local_dist, mask, active, n_layers):
    """Warn when a theme is fed ``thick <= 0`` or ends up with ``var0 <= 0``.

    Only warns; the grid is never changed. ``var0 <= 0`` in a cell that a data
    point informs gives zero (or negative) variance, i.e. infinite certainty.
    For the TEM family ``thick`` is the thickness of the inversion-model layer
    that holds the interpreted boundary, which is always positive; a value
    ``<= 0`` usually means the column holds something else, such as the
    thickness of a hydrostratigraphic layer (zero where it pinches out).
    """
    import warnings

    from .combine import GeoSigmaWarning

    _warn_nonpositive_thick(spec, data, active, n_layers)

    var0 = np.broadcast_to(np.asarray(var0map, dtype=float), mask.shape)
    informed = np.isfinite(local_dist)[:, :, None] & ~np.asarray(mask, bool) & active
    bad = informed & np.isfinite(var0) & (var0 <= 0)
    if bad.any():
        warnings.warn(
            f"theme {spec.name!r}: var0 <= 0 in {int(bad.sum())} informed cell(s) "
            f"({_layer_list(bad.sum(axis=(0, 1)))}); those cells get zero or "
            "negative variance, i.e. infinite certainty. Check the var0 formula "
            "and its inputs (for example thick__L*, see docs/theme_format.md).",
            GeoSigmaWarning,
            stacklevel=3,
        )


def _warn_nonpositive_thick(spec, data, active, n_layers):
    """Warn when a theme is fed ``thick <= 0`` in an active layer."""
    if "thick" not in spec.attributes:
        return
    import warnings

    from .combine import GeoSigmaWarning

    thick = _broadcast_attr(data.attributes["thick"], n_layers)
    bad = np.isfinite(thick) & (thick <= 0) & active[None, :]
    if bad.any():
        warnings.warn(
            f"theme {spec.name!r}: {int(bad.any(axis=1).sum())} data point(s) "
            f"have thick <= 0 in an active layer ({_layer_list(bad.sum(axis=0))}). "
            "For the TEM family, thick__L* is the thickness of the "
            "inversion-model layer holding the interpreted boundary, always "
            "> 0; it is not the thickness of the hydrostratigraphic layer. "
            "See docs/theme_format.md.",
            GeoSigmaWarning,
            stacklevel=4,
        )


def _check_doi(spec, data, n_layers):
    """Apply ``spec.missing_doi`` to the data points; return the data to use.

    Runs per data point, before the window pass, and only for a spec that
    reads ``doi``. Warns about points with ``doi <= 0`` (kept: the doi mask
    removes them wherever the boundary lies below terrain, but with
    ``selection="nearest"`` they can still be the nearest point in their
    window). Points without ``doi`` (NaN in any
    layer, or the attribute absent) are omitted with a warning, or raise,
    depending on ``spec.missing_doi`` and ``spec.max_missing_doi_fraction``.
    ``"fill"`` leaves them to the spec's ``post_reduce_fn``.
    """
    import warnings

    from .combine import ChoiceWarning, GeoSigmaWarning

    if "doi" not in spec.attributes:
        _warn_ignored_doi(spec, data)
        return data

    n_points = np.asarray(data.xs).size
    absent = "doi" not in data.attributes
    if absent:
        if spec.missing_doi == "fill":
            return data  # nothing to fill per cell from; left as before
        missing = np.ones(n_points, dtype=bool)
    else:
        doi = _broadcast_attr(data.attributes["doi"], n_layers)
        missing = np.isnan(doi).any(axis=1)
        nonpos = (np.isfinite(doi) & (doi <= 0)).any(axis=1)
        if nonpos.any():
            warnings.warn(
                f"theme {spec.name!r}: {int(nonpos.sum())} data point(s) have "
                "doi <= 0. They are kept: the doi mask removes them from every "
                "layer whose boundary lies below terrain, so they inform no "
                "boundary there (with selection='nearest' they can still be the "
                "nearest point in their window). A doi of 0 may be a "
                "placeholder for a missing value in the source; check the "
                "source.",
                GeoSigmaWarning,
                stacklevel=3,
            )

    n_missing = int(missing.sum())
    if n_missing == 0:
        return data
    share = n_missing / n_points
    if spec.missing_doi == "fill":
        how = spec.missing_doi_fill or "a value set by the spec's post_reduce_fn"
        warnings.warn(
            f"theme {spec.name!r}: {n_missing} of {n_points} data point(s) "
            f"({share:.1%}) have no doi (NaN). The spec fills it with {how}. "
            "It is not a property of the data. Instead, "
            "supply doi for those points, set missing_doi='omit' or 'raise' "
            "(e.g. dataclasses.replace(spec, missing_doi='omit')), or write "
            "your own spec. See docs/theme_format.md.",
            ChoiceWarning,
            stacklevel=3,
        )
        return data
    if absent:
        count = (
            f"the data have no 'doi' attribute, so all {n_points} data points lack one"
        )
    else:
        count = (
            f"{n_missing} of {n_points} data point(s) ({share:.1%}) have no doi (NaN)"
        )
    if spec.missing_doi == "raise":
        raise ValueError(
            f"theme {spec.name!r}: {count}, and the spec has "
            "missing_doi='raise'. Supply doi for every point, or set "
            "missing_doi='omit' to leave those points out. See "
            "docs/theme_format.md."
        )
    if share > spec.max_missing_doi_fraction:
        raise ValueError(
            f"theme {spec.name!r}: {count}. That is more than "
            f"max_missing_doi_fraction = {spec.max_missing_doi_fraction:g}, so "
            "nothing was computed: omitting them would remove "
            f"{share:.1%} of the theme's data. The doi column may be missing "
            "from the input or have another name. A method without a doi "
            "should have a fixed depth limit in its mask (like PACES, "
            "depth > 18) instead of doi. If losing these points is intended, "
            "raise max_missing_doi_fraction on the spec, e.g. "
            "dataclasses.replace(spec, max_missing_doi_fraction=1.0)."
        )
    warnings.warn(
        f"theme {spec.name!r}: {count}; they are omitted from this theme. The "
        "spec masks with doi and cannot tell which boundaries those points "
        "see, and GeoSigma does not make up a doi. Supply doi for every point, "
        "or set missing_doi='raise' to stop instead. See docs/theme_format.md.",
        GeoSigmaWarning,
        stacklevel=3,
    )
    keep = ~missing
    attributes = dict(data.attributes)
    for name in spec.attributes:
        if name in attributes:
            attributes[name] = np.asarray(attributes[name])[keep]
    if absent:
        attributes["doi"] = np.full(0, np.nan)
    return ThemeData(
        xs=np.asarray(data.xs)[keep],
        ys=np.asarray(data.ys)[keep],
        attributes=attributes,
        complexity=data.complexity,
    )


def _warn_ignored_doi(spec, data):
    """Say so when the data carry ``doi`` values that the spec does not use.

    For a spec without ``doi`` in its attributes (e.g. PACES, which masks at a
    fixed depth), the mask alone decides which boundaries the method can see.
    """
    doi = data.attributes.get("doi")
    if doi is None:
        return
    doi = np.asarray(doi, dtype=float)
    if doi.size == 0 or not np.isfinite(doi).any():
        return
    import warnings

    from .combine import ChoiceWarning

    n_points = np.asarray(data.xs).size
    n_doi = int(np.isfinite(doi.reshape(n_points, -1)).any(axis=1).sum())
    expr = getattr(spec.mask_fn, "expr", None)
    criterion = f"its mask, {expr!r}" if expr else "its mask"
    warnings.warn(
        f"theme {spec.name!r}: the data carry doi for {n_doi} of {n_points} "
        f"data point(s), but the spec does not use doi; the doi values are "
        f"ignored. Which boundaries the method can see is decided by "
        f"{criterion}, instead. To use the doi, write your own spec whose "
        "attributes include doi and whose mask reads it, e.g. 'doi < depth'. "
        "See docs/theme_format.md.",
        ChoiceWarning,
        stacklevel=4,
    )


def _complexity_or_uniform(data, grid_x, grid_y):
    """The theme's complexity grid, or uniform class 1 when none is supplied.

    Class 1 is the least complex class (flat range, no complexity dependence).
    The complexity map is a Danish-specific input.
    """
    if data.complexity is None:
        return np.ones((grid_y.size, grid_x.size))
    return data.complexity


def _point_attributes(data, spec, n_layers):
    """Each spec attribute per point and layer, ``(npoints, n_layers)``,
    after the spec's ``post_reduce_fn`` (applied per point here)."""
    attrs = {n: _broadcast_attr(data.attributes[n], n_layers) for n in spec.attributes}
    if spec.post_reduce_fn is not None:
        attrs = spec.post_reduce_fn(dict(attrs))
    return attrs


def reaches_layer(spec, point_attrs, n_layers):
    """Which points reach which layers, ``(npoints, n_layers)`` bool.

    A point reaches a layer when the spec's mask does not fire on the point's
    own attributes, its ``depth`` is finite (a NaN depth means the point does
    not reach the layer) and the layer is active.
    """
    with np.errstate(invalid="ignore"):
        masked = np.asarray(spec.mask_fn({k: v.copy() for k, v in point_attrs.items()}))
    npts = next(iter(point_attrs.values())).shape[0] if point_attrs else 0
    reach = ~np.broadcast_to(masked.astype(bool), (npts, n_layers))
    if "depth" in point_attrs:
        reach = reach & np.isfinite(point_attrs["depth"])
    if spec.active_layers is not None:
        active = np.zeros(n_layers, dtype=bool)
        active[np.asarray(spec.active_layers, dtype=int)] = True
        reach = reach & active[None, :]
    return reach


def windowed_min_variance(
    xs, ys, grid_x, grid_y, search_radius, rangemap, var0, kernel, reach, cert_fun
):
    """Per layer, the highest certainty over the reaching points in each window.

    The window is the same open, edge-clamped ``±search_radius``-cell
    coordinate window as :func:`windowed_nearest`. For every point and every
    layer it reaches, the certainty ``cert_fun(d, range, kernel, 1/var0)`` is
    evaluated on the block of cells whose window contains the point
    (``range`` from the cell, ``var0`` and ``kernel`` from the point), and
    each cell keeps the maximum.

    Parameters
    ----------
    var0, kernel, reach : ndarray, shape (npoints, n_layers)
        Per-point ``var0`` and plateau half-width, and which layers each point
        reaches. A ``NaN`` ``var0`` or kernel leaves that point-layer out.

    Returns
    -------
    best : ndarray, shape (ny, nx, n_layers)
        The highest certainty per cell; ``0`` where no candidate gives a
        positive certainty.
    seen : ndarray of bool, shape (ny, nx, n_layers)
        Cells with at least one candidate whose certainty is not ``NaN`` (a
        ``NaN`` range, i.e. unknown complexity, gives ``NaN``).
    """
    grid_x = require_ascending("grid_x", grid_x)
    grid_y = require_ascending("grid_y", grid_y)
    ny, nx, n_layers = grid_y.size, grid_x.size, rangemap.shape[2]
    R = int(search_radius)
    xs = np.asarray(xs, dtype=float)
    ys = np.asarray(ys, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        sill = 1.0 / np.asarray(var0, dtype=float)
    kernel = np.asarray(kernel, dtype=float)
    use = np.asarray(reach, bool) & ~np.isnan(sill) & ~np.isnan(kernel)

    idx_y = np.arange(ny)
    idx_x = np.arange(nx)
    ylo = grid_y[np.maximum(0, idx_y - R)]
    yhi = grid_y[np.minimum(ny - 1, idx_y + R)]
    xlo = grid_x[np.maximum(0, idx_x - R)]
    xhi = grid_x[np.minimum(nx - 1, idx_x + R)]

    best = np.zeros((ny, nx, n_layers))
    seen = np.zeros((ny, nx, n_layers), dtype=bool)
    for p in range(xs.size):
        layers = np.nonzero(use[p])[0]
        if layers.size == 0:
            continue
        px, py = xs[p], ys[p]
        rows = np.nonzero((ylo < py) & (py < yhi))[0]
        if rows.size == 0:
            continue
        cols = np.nonzero((xlo < px) & (px < xhi))[0]
        if cols.size == 0:
            continue
        d = np.sqrt(
            (grid_x[cols][None, :] - px) ** 2 + (grid_y[rows][:, None] - py) ** 2
        )
        block = np.ix_(rows, cols, layers)
        with np.errstate(invalid="ignore", over="ignore"):
            cert = cert_fun(
                d[:, :, None],
                rangemap[block],
                kernel[p, layers][None, None, :],
                sill[p, layers][None, None, :],
            )
        best[block] = np.fmax(best[block], cert)
        seen[block] |= ~np.isnan(cert)
    return best, seen


def _build_min_variance(data, spec, grid_x, grid_y, n_layers):
    """:func:`build_theme` for ``selection="min_variance"``."""
    import warnings

    from .certainty_functions import certainty_function
    from .combine import GeoSigmaWarning

    rangemap = _range_map(
        _complexity_or_uniform(data, grid_x, grid_y), spec.range_model, n_layers
    )
    pattrs = _point_attributes(data, spec, n_layers)
    npts = np.asarray(data.xs).size
    shape = (npts, n_layers)
    with np.errstate(invalid="ignore", divide="ignore"):
        var0 = np.broadcast_to(
            np.asarray(spec.var0_fn({k: v.copy() for k, v in pattrs.items()}), float),
            shape,
        )
        kernel = np.broadcast_to(
            np.asarray(spec.kernel_fn({k: v.copy() for k, v in pattrs.items()}), float),
            shape,
        )
    reach = reaches_layer(spec, pattrs, n_layers)
    cert_fun = certainty_function(
        spec.cert_fun_name, allow_legacy=spec.allow_legacy_cert_fun
    )
    best, seen = windowed_min_variance(
        data.xs,
        data.ys,
        grid_x,
        grid_y,
        spec.search_radius,
        rangemap,
        var0,
        kernel,
        reach,
        cert_fun,
    )
    # As with "nearest": a candidate beyond a kernel that is exactly zero
    # there gives zero certainty (+inf variance, zero precision in the
    # combine); no candidate, or an unknown complexity, gives the sentinel.
    with np.errstate(divide="ignore"):
        grid = np.where(best > 0, 1.0 / best, np.where(seen, np.inf, NODATA_VARIANCE))
    active = np.ones(n_layers, dtype=bool)
    if spec.active_layers is not None:
        active[:] = False
        active[np.asarray(spec.active_layers, dtype=int)] = True
        grid[:, :, ~active] = NODATA_VARIANCE

    _warn_nonpositive_thick(spec, data, active, n_layers)
    bad = reach & np.isfinite(var0) & (var0 <= 0)
    if bad.any():
        warnings.warn(
            f"theme {spec.name!r}: var0 <= 0 for {int(bad.sum())} data "
            f"point-layer(s) that reach their layer ({_layer_list(bad.sum(axis=0))}); "
            "cells where such a point gives the highest certainty get zero or "
            "negative variance, i.e. infinite certainty. Check the var0 formula "
            "and its inputs (for example thick__L*, see docs/theme_format.md).",
            GeoSigmaWarning,
            stacklevel=3,
        )
    return grid
