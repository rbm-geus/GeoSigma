# -*- coding: utf-8 -*-
#
# GeoSigma — original work.
# Author:     Rasmus Bødker Madsen (rbm@geus.dk)
# Co-authors: Frederik Falk; Claude (Anthropic)
"""The built-in geophysical theme specifications.

Each function returns a :class:`~geosigma.themes.base.ThemeSpec` carrying one
theme's parameters and its ``var0`` / ``kernel`` / mask formulae, transcribed
**verbatim** from the corresponding root-level ``get_*_theme.py`` (themselves
direct MATLAB translations). The generic engine in
:mod:`geosigma.themes.base` consumes these specs; the Danish ``.mat`` loading
that feeds them lives in adapters outside the library (see ``examples/``).

Layer indexing here is modelled-layer space (``0 .. n_layers-1``); the peat
offset ``NPL`` is dropped (see :mod:`geosigma.themes.base`). ``n_prereq`` is the
modelled-layer index from which the "prerequisite-layer" range override applies
(the MATLAB ``Npreq - NPL``).

The DOI ("depth of investigation") values are supplied by the adapter already
resolved: PACES overwrites DOI to a constant 18 m, and the TEM themes estimate
missing DOI from region-specific Palaeogene marker layers — that estimation is
data preparation and belongs in the adapter, not in these model-agnostic specs.

**Certainty kernel.** One part is deliberately *not* transcribed: the national
MATLAB run used the legacy kernel ``ILM_sep2023`` for PACEP, MEP, SkyTEM,
fewTEM, manyTEM, tTEM and the gamma and resistivity logs. These specs use
``kernel_with_point_tail`` instead (see
:mod:`geosigma.themes.certainty_functions`). To reproduce the MATLAB grids, set
``cert_fun_name="ILM_sep2023"`` and ``allow_legacy_cert_fun=True`` on the spec
(``dataclasses.replace``). PACES and REFSEIS keep ``FRAFA_apr2023``.

**Borehole-log mask.** The second deliberate change: GAMMALOG and RESLOG mask a
boundary that lies deeper than the log reaches (``depth > doi``, with ``doi``
the log's maximum depth, one value per log). The MATLAB themes masked on
``thick < depth``, and the national inputs code ``thick`` so that this never
fires (see ``docs/deviations_from_matlab.md``). To reproduce the MATLAB grids,
use ``attributes=("depth", "thick")``, ``reducers={"depth": "mean", "thick":
"min"}`` and ``mask_fn=lambda a: a["thick"] < a["depth"]``.

**Point selection.** The third deliberate change: each cell takes, per layer,
the lowest-variance point among those in its window that reach the layer
(``selection="min_variance"``, the default; Madsen et al. 2026, Eq. 13). The
MATLAB themes take the nearest point once for all layers and mask afterwards.
The ``reducers`` on these specs are MATLAB's tie reductions and act only with
``selection="nearest"``, which reproduces the MATLAB grids.

**Shallow boundaries are masked.** The fourth deliberate change: the MATLAB
TEM and log themes gave a boundary shallower than a fixed depth a placeholder
``var0`` (``10000`` or ``100000``) to mean "the method cannot see this
boundary". Here that is what it is, a depth criterion in the mask: SkyTEM
``depth < 5``, fewTEM ``depth < 10``, manyTEM ``depth < 7``, tTEM ``depth < 2``,
GAMMALOG ``depth < 3`` and RESLOG ``depth < 10``. Such a point no longer
informs the boundary, so with ``selection="min_variance"`` it can neither win
a cell with a near-useless variance nor stand in for a deeper-reaching point.
To reproduce the MATLAB grids, put the placeholder back in ``var0`` and drop
the depth term from the mask (see ``docs/deviations_from_matlab.md``).

**Borehole logs are point measurements.** A gamma or resistivity log is a
geophysical measurement made with an instrument in the borehole, so the logs
go through the same engine, kernel and range model as the other geophysical
themes. What sets them apart is that their spatial sensitivity is negligible
compared with the model grid: their plateau half-width is 0, so the certainty
decays as a pure Gaussian from the log, ``sill * exp(-3 d^2 / range^2)``. The
MATLAB themes used a 150 m plateau and the graded range table in every layer.
"""

from __future__ import annotations

import numpy as np

from .base import RangeGroup, ThemeSpec

# Complexity-class -> range tables shared by most themes. Index 0 is the
# "unknown" slot (never used: complexity 0 is masked to NaN range); indices
# 1..4 are complexity classes in GeoSigma's internal order, low..high (a higher
# class is more complex, so it gets a shorter range). The Danish complexity map
# (Sandersen 2021) is stored in this order: its file value is 5 - the report's
# C-index.
_COMP2RANGE = [100, 500, 400, 250, 100]
_COMP2RANGE_PREQ = [500, 500, 500, 500, 500]

# tTEM is the exception: its MATLAB source (``get_tTEM_theme.m``) uses a *flat*
# range table — every complexity class (and the prerequisite override) maps to a
# 100 m range, not the graded table above. Kept distinct so tTEM stays
# bit-faithful to the MATLAB output.
_COMP2RANGE_TTEM = [100, 100, 100, 100, 100]
_COMP2RANGE_PREQ_TTEM = [100, 100, 100, 100, 100]

# The borehole-log themes (GAMMALOG/RESLOG) use the same two-regime range model
# as the other geophysical themes. In their MATLAB source the pre-Quaternary
# override is a no-op (``rangemap = complexity`` is 2D, so
# ``rangemap(:,:,Npreq:end) = ...`` indexes a singleton dimension) and the
# graded table applies in every layer; GeoSigma does not reproduce that (see
# docs/deviations_from_matlab.md).


def _described(fn, expr):
    """Attach the formula as text (``fn.expr``) for messages about the spec."""
    fn.expr = expr
    return fn


def _two_regime(n_prereq, base_table, preq_table):
    """Danish two-regime ``range_model``: ``base_table`` for the Quaternary
    layers ``0 .. n_prereq-1``, ``preq_table`` from ``n_prereq`` onward.

    ``n_prereq`` is the (0-based) modelled-layer index of the first
    pre-Quaternary layer (the MATLAB ``Npreq - NPL``). It stays a parameter of
    these *Danish* built-in specs — it is no longer a field of the model-agnostic
    :class:`~geosigma.themes.base.ThemeSpec`, which sees only the resulting
    groups. This reproduces the old ``rangemap(:,:,n_prereq:end) = preq`` logic
    exactly (an empty group when ``n_prereq`` falls outside the layer range).
    """
    return [
        RangeGroup(layers=(0, n_prereq - 1), range_by_complexity=base_table),
        RangeGroup(layers=(n_prereq, None), range_by_complexity=preq_table),
    ]


def danish_well_range_model(n_prereq):
    """Danish complexity -> range rule for the well theme, per layer.

    The graded table ``[100, 500, 400, 250, 100]`` for the Quaternary layers
    ``0 .. n_prereq-1`` and a flat 500 m from ``n_prereq`` onward, the same
    split as the geophysical themes. Pass it as ``range_model`` to
    :func:`~geosigma.themes.well.build_well_theme`.

    This reproduces MATLAB, which gives the well theme an all-ones complexity
    map for the pre-Quaternary layers (``Main.m``: "Same complexity for preQ
    layers == 1!"), i.e. class 1 = 500 m for every pre-Quaternary well. Here
    the 500 m is stated as a range table, so a well keeps its real complexity
    class and the result does not depend on how class 1 is defined.
    """
    return _two_regime(n_prereq, _COMP2RANGE, _COMP2RANGE_PREQ)


def paces_spec(n_prereq: int) -> ThemeSpec:
    """PACES theme (search radius 1 cell; FRAFA plateau kernel)."""
    return ThemeSpec(
        name="PACES",
        search_radius=1,
        range_model=_two_regime(n_prereq, _COMP2RANGE, _COMP2RANGE_PREQ),
        cert_fun_name="FRAFA_apr2023",
        attributes=("depth",),
        reducers={"depth": "mean"},
        # var0 = (0.5 * max(2, 0.25*depth))^2 ; kernel = 75 ; DOI fixed at 18.
        var0_fn=lambda a: (0.5 * np.fmax(2.0, 0.25 * a["depth"])) ** 2,
        kernel_fn=lambda a: np.full_like(a["depth"], 75.0),
        mask_fn=_described(lambda a: 18.0 < a["depth"], "18 < depth"),
    )


def pacep_spec(
    n_prereq: int, cert_fun_name: str = "kernel_with_point_tail"
) -> ThemeSpec:
    """PACEP theme (search radius 1 cell; plateau half-width 75).

    Like PACES, ``get_PACEP_theme.m`` takes the run's ``cert_fun_choice``
    (defaulting to ``FRAFA_apr2023``); the Jylland reference run used the legacy
    ``ILM_sep2023``. The default here is ``kernel_with_point_tail`` (see the
    module docstring). ``var0 = (0.5*max(5, 0.5*depth))^2`` and a missing DOI
    is filled with a constant 15 m (``post_reduce_fn``; per point, or per cell
    after the window pass with ``selection="nearest"`` as in MATLAB); then the
    boundary must lie above the DOI. The spec therefore has
    ``missing_doi="fill"``: points without DOI are kept.
    """
    return ThemeSpec(
        name="PACEP",
        search_radius=1,
        range_model=_two_regime(n_prereq, _COMP2RANGE, _COMP2RANGE_PREQ),
        cert_fun_name=cert_fun_name,
        attributes=("depth", "doi"),
        reducers={"depth": "mean", "doi": "mean"},
        var0_fn=lambda a: (0.5 * np.fmax(5.0, 0.5 * a["depth"])) ** 2,
        kernel_fn=lambda a: np.full_like(a["depth"], 75.0),
        mask_fn=lambda a: a["doi"] < a["depth"],
        post_reduce_fn=_pacep_post_reduce,
        missing_doi="fill",
        missing_doi_fill=(
            "15 m, an interpretation inherited from the Danish national "
            "model (get_PACEP_theme.m)"
        ),
    )


def _pacep_post_reduce(a):
    # MATLAB: local_doi(isnan(local_doi)) = 15 (per cell, after the window pass;
    # here per point with selection="min_variance").
    a["doi"] = np.where(np.isnan(a["doi"]), 15.0, a["doi"])
    return a


def mep_spec(
    n_prereq: int, doi_fill: float, cert_fun_name: str = "kernel_with_point_tail"
) -> ThemeSpec:
    """MEP (multi-electrode profiling) theme (search radius 2; plateau width 75).

    Two MEP-specific wrinkles, both transcribed from ``get_MEP_theme.m``:

    * **Acquisition-type-dependent ``var0``.** Each data point is classified
      ``wenner_2d`` (datasubtype starting ``"wen"``) or not. ``var0`` uses
      ``0.5*max(2.4, 0.25*depth)`` for wenner-2D points and
      ``0.5*max(1.25, 0.15*depth)`` otherwise. With
      ``selection="min_variance"`` each point uses its own type. With
      ``"nearest"`` the type is selected by the ``first`` reducer — the first
      data point in each cell's window, **not** the nearest — exactly as the
      MATLAB ``local_MEP_type = Type(filt)(1)``.
    * **DOI fill.** A missing DOI is filled with ``doi_fill`` — the mean of the
      source's non-NaN ``doilower`` values, which the adapter computes from the
      (filtered) point set and passes in (per point, or per cell after the
      window pass with ``selection="nearest"``). The spec therefore has
      ``missing_doi="fill"``: points without DOI are kept.

    Like PACES/PACEP, the MATLAB default ``cert_fun_choice`` is ``FRAFA_apr2023``
    but the Jylland reference run used the legacy ``ILM_sep2023``. The default
    here is ``kernel_with_point_tail`` (see the module docstring).
    """
    return ThemeSpec(
        name="MEP",
        search_radius=2,
        range_model=_two_regime(n_prereq, _COMP2RANGE, _COMP2RANGE_PREQ),
        cert_fun_name=cert_fun_name,
        attributes=("depth", "doi", "mep_type"),
        reducers={"depth": "mean", "doi": "mean", "mep_type": "first"},
        var0_fn=_mep_var0,
        kernel_fn=lambda a: np.full_like(a["depth"], 75.0),
        mask_fn=lambda a: a["doi"] < a["depth"],
        post_reduce_fn=_make_mep_post_reduce(doi_fill),
        missing_doi="fill",
        missing_doi_fill=(
            f"the mean doi of the theme's points ({doi_fill:.4g} m), an "
            "interpretation inherited from the Danish national model "
            "(get_MEP_theme.m)"
        ),
    )


def _mep_var0(a):
    # var0 = (wenner_var0 * is_wenner + other_var0 * is_other)^2
    # is_wenner is 1 / 0 / NaN (no point); the NaN propagates to NODATA downstream.
    depth = a["depth"]
    is_wenner = a["mep_type"]
    is_other = is_wenner == 0
    wenner_var0 = 0.5 * np.fmax(2.4, 0.25 * depth)
    other_var0 = 0.5 * np.fmax(1.25, 0.15 * depth)
    return (wenner_var0 * is_wenner + other_var0 * is_other) ** 2


def _make_mep_post_reduce(doi_fill):
    def _post(a):
        # MATLAB: local_doi(isnan(local_doi)) = mean(DOIs(~isnan(DOIs)))
        a["doi"] = np.where(np.isnan(a["doi"]), doi_fill, a["doi"])
        return a

    return _post


def gammalog_spec(n_prereq: int) -> ThemeSpec:
    """Gamma-log theme (search radius 6; no plateau).

    A log is a point measurement: plateau half-width 0, so the certainty decays
    as a pure Gaussian from the log. ``doi`` is the log's reach: the maximum
    depth below terrain the log covers, one value per log. A boundary deeper
    than the log (``depth > doi``) gets no information from it. With
    ``selection="nearest"``, where several logs tie at the nearest distance,
    the shallowest reach is used (``min``).
    """
    return ThemeSpec(
        name="GAMMALOG",
        search_radius=6,
        range_model=_two_regime(n_prereq, _COMP2RANGE, _COMP2RANGE_PREQ),
        cert_fun_name="kernel_with_point_tail",
        attributes=("depth", "doi"),
        reducers={"depth": "mean", "doi": "min"},
        var0_fn=_gammalog_var0,
        kernel_fn=_no_plateau,
        mask_fn=_described(_gammalog_mask, "depth > doi | depth < 3"),
    )


def _no_plateau(a):
    """Plateau half-width 0: a log's spatial sensitivity is negligible."""
    return np.zeros_like(a["depth"])


def _below_log_reach(a):
    """Mask boundaries deeper than the log reaches (``depth > doi``).

    A missing reach (``NaN``) masks nothing.
    """
    return a["depth"] > a["doi"]


def _gammalog_mask(a):
    """Beyond the log's reach, or shallower than 3 m (MATLAB: var0 100000)."""
    return _below_log_reach(a) | (a["depth"] < 3.0)


def _gammalog_var0(a):
    # var0 = (0.5*3)^2 = 2.25 everywhere (depth < 3 is masked).
    return (0.5 * 3.0 + a["depth"] * 0.0) ** 2


def reslog_spec(n_prereq: int) -> ThemeSpec:
    """Resistivity-log theme (search radius 6; no plateau).

    A log is a point measurement: plateau half-width 0, so the certainty decays
    as a pure Gaussian from the log. ``doi`` is the log's reach: the maximum
    depth below terrain the log covers, one value per log. A boundary deeper
    than the log (``depth > doi``) gets no information from it. With
    ``selection="nearest"``, where several logs tie at the nearest distance,
    the shallowest reach is used (``min``).
    """
    return ThemeSpec(
        name="RESLOG",
        search_radius=6,
        range_model=_two_regime(n_prereq, _COMP2RANGE, _COMP2RANGE_PREQ),
        cert_fun_name="kernel_with_point_tail",
        attributes=("depth", "doi"),
        reducers={"depth": "mean", "doi": "min"},
        var0_fn=_reslog_var0,
        kernel_fn=_no_plateau,
        mask_fn=_described(_reslog_mask, "depth > doi | depth < 10"),
    )


def _reslog_mask(a):
    """Beyond the log's reach, or shallower than 10 m (MATLAB: var0 100000)."""
    return _below_log_reach(a) | (a["depth"] < 10.0)


def _reslog_var0(a):
    # var0 = 0.25 + (0.5*0.09*depth)^2 (depth < 10 is masked).
    return 0.25 + (0.5 * 0.09 * a["depth"]) ** 2


def refseis_spec(n_prereq: int, active_layers) -> ThemeSpec:
    """Reflection-seismic theme (search radius 8; FRAFA plateau; thickest layers).

    ``active_layers`` are the modelled-layer indices the seismic constrains (the
    MATLAB ``layvec``: layers whose geophysical thickness exceeds 1000 m). All
    other layers receive the NODATA variance.
    """
    return ThemeSpec(
        name="REFSEIS",
        search_radius=8,
        range_model=_two_regime(n_prereq, _COMP2RANGE, _COMP2RANGE_PREQ),
        cert_fun_name="FRAFA_apr2023",
        attributes=("thick",),
        reducers={"thick": "max"},
        # var0 = (0.5*15)^2 = 56.25 constant ; kernel = 1 ; mask thin layers.
        var0_fn=lambda a: np.full_like(a["thick"], (0.5 * 15.0) ** 2),
        kernel_fn=lambda a: np.full_like(a["thick"], 1.0),
        mask_fn=_described(lambda a: a["thick"] < 100.0, "thick < 100"),
        active_layers=active_layers,
    )


def skytem_spec(
    n_prereq: int, cert_fun_name: str = "kernel_with_point_tail"
) -> ThemeSpec:
    """Airborne TEM (SkyTEM) theme (search radius 6).

    Unlike fewTEM/manyTEM/REFSEIS (which hardcode their kernel), the MATLAB
    ``get_SkyTEM_theme.m`` takes the run's ``cert_fun_choice`` (defaulting to
    ``FRAFA_apr2023``); the Jylland reference run used the legacy
    ``ILM_sep2023``, and the default here is ``kernel_with_point_tail`` (see the
    module docstring). ``var0`` is driven by the inversion-layer thickness (with
    ``selection="nearest"``: the **minimum** over the nearest-point ties, not the
    mean), and the plateau half-width is ``max(2*depth, 75)``.
    """
    return ThemeSpec(
        name="SkyTEM",
        search_radius=6,
        range_model=_two_regime(n_prereq, _COMP2RANGE, _COMP2RANGE_PREQ),
        cert_fun_name=cert_fun_name,
        attributes=("depth", "thick", "doi"),
        reducers={"depth": "mean", "thick": "min", "doi": "mean"},
        var0_fn=_skytem_var0,
        kernel_fn=lambda a: np.fmax(2.0 * a["depth"], 75.0),
        mask_fn=_described(
            lambda a: (a["doi"] < a["depth"]) | (a["depth"] < 5.0),
            "doi < depth | depth < 5",
        ),
    )


def _skytem_var0(a):
    # var0 = (0.5*1.2*thick_min)^2 (depth < 5 is masked).
    return (0.5 * 1.2 * a["thick"]) ** 2


def fewtem_spec(n_prereq: int) -> ThemeSpec:
    """Few-layer TEM theme (search radius 6)."""
    return ThemeSpec(
        name="fewTEM",
        search_radius=6,
        range_model=_two_regime(n_prereq, _COMP2RANGE, _COMP2RANGE_PREQ),
        cert_fun_name="kernel_with_point_tail",
        attributes=("depth", "doi"),
        reducers={"depth": "mean", "doi": "mean"},
        var0_fn=_fewtem_var0,
        kernel_fn=lambda a: np.fmax(a["depth"], 75.0),
        mask_fn=_described(
            lambda a: (a["doi"] < a["depth"]) | (a["depth"] < 10.0),
            "doi < depth | depth < 10",
        ),
    )


def _fewtem_var0(a):
    # var0 = (max(1.2, 0.5*0.15*depth) + 2)^2 (depth < 10 is masked).
    return (np.fmax(1.2, 0.5 * 0.15 * a["depth"]) + 2.0) ** 2


def manytem_spec(n_prereq: int) -> ThemeSpec:
    """Many-layer TEM theme (search radius 6)."""
    return ThemeSpec(
        name="manyTEM",
        search_radius=6,
        range_model=_two_regime(n_prereq, _COMP2RANGE, _COMP2RANGE_PREQ),
        cert_fun_name="kernel_with_point_tail",
        attributes=("depth", "thick", "doi"),
        reducers={"depth": "mean", "thick": "mean", "doi": "mean"},
        var0_fn=_manytem_var0,
        kernel_fn=lambda a: np.fmax(a["depth"], 75.0),
        mask_fn=_described(
            lambda a: (a["doi"] < a["depth"]) | (a["depth"] < 7.0),
            "doi < depth | depth < 7",
        ),
    )


def _manytem_var0(a):
    # var0 = (0.5*1.2*thick)^2 (depth < 7 is masked).
    return (0.5 * 1.2 * a["thick"]) ** 2


def ttem_spec(n_prereq: int) -> ThemeSpec:
    """Towed TEM (tTEM) theme (search radius 6)."""
    return ThemeSpec(
        name="tTEM",
        search_radius=6,
        range_model=_two_regime(n_prereq, _COMP2RANGE_TTEM, _COMP2RANGE_PREQ_TTEM),
        cert_fun_name="kernel_with_point_tail",
        attributes=("depth", "thick", "doi"),
        reducers={"depth": "mean", "thick": "mean", "doi": "mean"},
        var0_fn=_ttem_var0,
        kernel_fn=lambda a: np.fmax(a["depth"], 75.0),
        mask_fn=_described(
            lambda a: (a["doi"] < a["depth"]) | (a["depth"] < 2.0),
            "doi < depth | depth < 2",
        ),
    )


def _ttem_var0(a):
    # var0 = (0.5*1.2*thick)^2 (depth < 2 is masked).
    return (0.5 * 1.2 * a["thick"]) ** 2


#: The built-in theme specs, keyed by the name a manifest uses in ``spec:``.
#: Every factory has the signature ``factory(n_prereq, **spec_params)`` so a
#: caller can resolve any of them uniformly (see
#: :func:`geosigma.themes.data_io.resolve_theme_spec`): the Danish two-regime
#: ``n_prereq`` is positional; theme-specific data-derived scalars (REFSEIS
#: ``active_layers``, MEP ``doi_fill``) arrive as keyword ``spec_params``.
THEME_SPEC_FACTORIES = {
    "paces": paces_spec,
    "pacep": pacep_spec,
    "mep": mep_spec,
    "gammalog": gammalog_spec,
    "reslog": reslog_spec,
    "refseis": refseis_spec,
    "skytem": skytem_spec,
    "fewtem": fewtem_spec,
    "manytem": manytem_spec,
    "ttem": ttem_spec,
}


def available_theme_specs():
    """Return the sorted names of the built-in theme specs."""
    return sorted(THEME_SPEC_FACTORIES)
