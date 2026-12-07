# -*- coding: utf-8 -*-
#
# GeoSigma — original work.
# Author:     Rasmus Bødker Madsen (rbm@geus.dk)
# Co-authors: Frederik Falk; Claude (Anthropic)
"""ThemeSpec.selection: how each cell picks its informing data point.

``"min_variance"`` (default, Madsen et al. 2026, Eq. 13): per layer, the lowest
variance among the window's points that reach the layer. ``"nearest"``: the
MATLAB method, nearest point once for all layers, then the mask. The nearest
path's own equivalence tests are in test_themes.py.
"""

from __future__ import annotations

import dataclasses
import warnings

import numpy as np
import pytest

from geosigma.themes import (
    GeoSigmaWarning,
    NODATA_VARIANCE,
    ThemeData,
    ThemeSpec,
    build_theme,
    dump_spec,
    load_spec,
)
from geosigma.themes import base
from geosigma.themes import themes as theme_specs
from geosigma.themes.certainty_functions import certainty_function
from geosigma.themes.data_io import resolve_theme_spec

GX = np.arange(9) * 100.0
GY = np.arange(8) * 100.0
N_LAYERS = 3


def _case(seed=1, n=14):
    rng = np.random.default_rng(seed)
    xs = rng.uniform(GX[0], GX[-1], n)
    ys = rng.uniform(GY[0], GY[-1], n)
    depth = np.sort(rng.uniform(2.0, 90.0, (n, N_LAYERS)), axis=1)
    depth[3, 1] = np.nan  # this point does not reach layer 2
    attrs = {
        "depth": depth,
        "thick": rng.uniform(2.0, 30.0, (n, N_LAYERS)),
        "doi": rng.uniform(10.0, 120.0, n),
        "mep_type": (rng.uniform(size=n) > 0.5).astype(float),
    }
    complexity = rng.integers(0, 5, (GY.size, GX.size)).astype(float)
    return ThemeData(xs=xs, ys=ys, attributes=attrs, complexity=complexity)


def naive_min_variance(data, spec):
    """Direct per-cell, per-layer loop: the reference for selection="min_variance"."""
    L = N_LAYERS
    pa = {n: base._broadcast_attr(data.attributes[n], L) for n in spec.attributes}
    if spec.post_reduce_fn is not None:
        pa = spec.post_reduce_fn(dict(pa))
    with np.errstate(invalid="ignore", divide="ignore"):
        var0 = np.broadcast_to(
            spec.var0_fn({k: v.copy() for k, v in pa.items()}), (data.xs.size, L)
        )
        ker = np.broadcast_to(
            spec.kernel_fn({k: v.copy() for k, v in pa.items()}), (data.xs.size, L)
        )
        masked = np.asarray(spec.mask_fn({k: v.copy() for k, v in pa.items()}), bool)
    active = np.ones(L, bool)
    if spec.active_layers is not None:
        active[:] = False
        active[list(spec.active_layers)] = True
    rangemap = base._range_map(data.complexity, spec.range_model, L)
    cf = certainty_function(spec.cert_fun_name)
    R = spec.search_radius
    out = np.full((GY.size, GX.size, L), NODATA_VARIANCE)
    for i in range(GY.size):
        ymin, ymax = GY[max(0, i - R)], GY[min(GY.size - 1, i + R)]
        for j in range(GX.size):
            xmin, xmax = GX[max(0, j - R)], GX[min(GX.size - 1, j + R)]
            inwin = (
                (data.xs > xmin)
                & (data.xs < xmax)
                & (data.ys > ymin)
                & (data.ys < ymax)
            )
            for s in range(L):
                best, seen = 0.0, False
                for p in np.nonzero(inwin)[0]:
                    reaches = (
                        (not masked[p, s])
                        and np.isfinite(pa["depth"][p, s])
                        and active[s]
                    )
                    if not reaches or np.isnan(var0[p, s]) or np.isnan(ker[p, s]):
                        continue
                    d = np.sqrt((GX[j] - data.xs[p]) ** 2 + (GY[i] - data.ys[p]) ** 2)
                    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
                        c = cf(
                            np.array(d),
                            np.array(rangemap[i, j, s]),
                            np.array(ker[p, s]),
                            np.array(1.0 / var0[p, s]),
                        )
                    if np.isnan(c):
                        continue
                    seen = True
                    best = max(best, float(c))
                if best > 0:
                    out[i, j, s] = 1.0 / best
                elif seen:
                    out[i, j, s] = np.inf
    return out


@pytest.mark.parametrize(
    "spec",
    [
        theme_specs.paces_spec(n_prereq=2),
        theme_specs.pacep_spec(n_prereq=2),
        theme_specs.mep_spec(n_prereq=2, doi_fill=40.0),
        theme_specs.gammalog_spec(n_prereq=2),
        theme_specs.skytem_spec(n_prereq=2),
        theme_specs.fewtem_spec(n_prereq=2),
        theme_specs.ttem_spec(n_prereq=2),
        dataclasses.replace(
            theme_specs.fewtem_spec(n_prereq=2), cert_fun_name="ILM_oct2023"
        ),
    ],
    ids=lambda s: f"{s.name}-{s.cert_fun_name}",
)
def test_min_variance_matches_naive_loop(spec):
    data = _case()
    if spec.name in ("PACEP", "MEP"):
        data.attributes["doi"][[1, 5]] = np.nan  # filled per point
    assert spec.selection == "min_variance"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        got = build_theme(data, spec, GX, GY, N_LAYERS)
    ref = naive_min_variance(data, spec)
    np.testing.assert_allclose(got, ref, rtol=1e-13, atol=0)
    assert np.any(got < NODATA_VARIANCE)


def _two_points(depth_near, doi_near, depth_far, doi_far):
    """A cell at (400, 400); one point 50 m from it, one 250 m from it."""
    return ThemeData(
        xs=np.array([450.0, 650.0]),
        ys=np.array([400.0, 400.0]),
        attributes={
            "depth": np.array([depth_near, depth_far], float),
            "doi": np.array([doi_near, doi_far], float),
            "thick": np.full((2, N_LAYERS), 5.0),
        },
        complexity=np.full((GY.size, GX.size), 1.0),
    )


def test_a_point_that_does_not_reach_the_layer_casts_no_shadow():
    spec = theme_specs.fewtem_spec(n_prereq=2)
    # The near point reaches only layer 1 (doi 30); the far one all layers.
    data = _two_points([20, 40, 60], 30.0, [20, 40, 60], 200.0)
    near = build_theme(
        data, dataclasses.replace(spec, selection="nearest"), GX, GY, N_LAYERS
    )
    best = build_theme(data, spec, GX, GY, N_LAYERS)
    assert near[4, 4, 1] == NODATA_VARIANCE  # shadow: nearest is masked
    assert best[4, 4, 1] < NODATA_VARIANCE  # the far point informs the cell
    far_only = ThemeData(
        xs=data.xs[1:],
        ys=data.ys[1:],
        attributes={k: v[1:] for k, v in data.attributes.items()},
        complexity=data.complexity,
    )
    np.testing.assert_array_equal(
        best[4, 4, 1:], build_theme(far_only, spec, GX, GY, N_LAYERS)[4, 4, 1:]
    )


def test_a_farther_point_with_lower_var0_wins():
    spec = theme_specs.fewtem_spec(n_prereq=2)
    # fewTEM var0 grows with depth: the near point sees the boundary at 90 m,
    # the far one at 20 m, so the far one is more certain despite the distance.
    data = _two_points([90, 95, 99], 200.0, [20, 25, 30], 200.0)
    near = build_theme(
        data, dataclasses.replace(spec, selection="nearest"), GX, GY, N_LAYERS
    )
    best = build_theme(data, spec, GX, GY, N_LAYERS)
    assert best[4, 4, 0] < near[4, 4, 0]


def test_nan_depth_does_not_reach_the_layer():
    spec = theme_specs.fewtem_spec(n_prereq=2)
    data = _two_points([20, np.nan, 60], 200.0, [20, 40, 60], 200.0)
    far_only = ThemeData(
        xs=data.xs[1:],
        ys=data.ys[1:],
        attributes={k: v[1:] for k, v in data.attributes.items()},
        complexity=data.complexity,
    )
    np.testing.assert_array_equal(
        build_theme(data, spec, GX, GY, N_LAYERS)[:, :, 1],
        build_theme(far_only, spec, GX, GY, N_LAYERS)[:, :, 1],
    )


def test_pacep_fills_missing_doi_per_point():
    """PACEP's 15 m fill acts on the point, so it reaches a 10 m boundary."""
    spec = theme_specs.pacep_spec(n_prereq=2)
    data = _two_points([10, 20, 30], np.nan, [10, 20, 30], np.nan)
    with pytest.warns(GeoSigmaWarning):
        g = build_theme(data, spec, GX, GY, N_LAYERS)
    assert g[4, 4, 0] < NODATA_VARIANCE  # 10 m < 15 m: reaches
    assert g[4, 4, 1] == NODATA_VARIANCE  # 20 m > 15 m: does not


def test_inactive_layers_and_unknown_complexity_are_nodata():
    spec = dataclasses.replace(theme_specs.fewtem_spec(n_prereq=2), active_layers=[0])
    data = _two_points([20, 40, 60], 200.0, [20, 40, 60], 200.0)
    data.complexity[4, 4] = 0
    g = build_theme(data, spec, GX, GY, N_LAYERS)
    assert np.all(g[:, :, 1:] == NODATA_VARIANCE)
    assert np.all(g[4, 4, :] == NODATA_VARIANCE)


# ---- validation, notice, YAML and manifest ----------------------------------


def test_unknown_selection_raises():
    spec = theme_specs.fewtem_spec(n_prereq=2)
    kw = {f.name: getattr(spec, f.name) for f in dataclasses.fields(spec)}
    with pytest.raises(ValueError, match="selection must be one of"):
        ThemeSpec(**{**kw, "selection": "nearest_reaching"})


def test_nearest_needs_a_reducer_per_attribute():
    spec = theme_specs.fewtem_spec(n_prereq=2)
    with pytest.raises(ValueError, match="needs a reducer"):
        dataclasses.replace(spec, selection="nearest", reducers={"depth": "mean"})


@pytest.mark.parametrize("factory", sorted(theme_specs.THEME_SPEC_FACTORIES))
def test_builtin_specs_send_no_reducer_notice(factory):
    params = {"refseis": {"active_layers": [0, 1, 2]}, "mep": {"doi_fill": 40.0}}
    spec = theme_specs.THEME_SPEC_FACTORIES[factory](2, **params.get(factory, {}))
    data = _case()
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        build_theme(data, spec, GX, GY, N_LAYERS)
    assert not any("reducers" in str(w.message) for w in rec)


_YAML = {
    "name": "t",
    "search_radius": 2,
    "cert_fun": "kernel_with_point_tail",
    "attributes": {"depth": "mean", "doi": "mean"},
    "range_model": [{"layers": "all", "range_by_complexity": [100] * 5}],
    "var0": "(0.5 * maximum(1, 0.1 * depth))**2",
    "kernel": "50",
    "mask": "doi < depth",
}


def test_yaml_selection_default_and_round_trip():
    assert load_spec(_YAML).selection == "min_variance"
    spec = load_spec({**_YAML, "selection": "nearest"})
    assert spec.selection == "nearest"
    assert load_spec(dump_spec(spec)).selection == "nearest"
    with pytest.raises(ValueError, match="selection must be one of"):
        load_spec({**_YAML, "selection": "closest"})


def test_manifest_spec_options_override_the_builtin():
    spec = resolve_theme_spec("fewtem", 2, None, {"selection": "nearest"})
    assert spec.selection == "nearest"
    assert resolve_theme_spec("fewtem", 2).selection == "min_variance"
    with pytest.raises(ValueError, match="unknown spec_options"):
        resolve_theme_spec("fewtem", 2, None, {"reducers": {}})
