# -*- coding: utf-8 -*-
#
# GeoSigma — original work.
# Author:     Rasmus Bødker Madsen (rbm@geus.dk)
# Co-authors: Frederik Falk; Claude (Anthropic)
"""ThemeSpec.missing_doi: data points without doi, checked before the window pass."""

from __future__ import annotations

import contextlib
import dataclasses
import warnings

import numpy as np
import pytest

from geosigma.themes import (
    ChoiceWarning,
    GeoSigmaWarning,
    ThemeData,
    ThemeSpec,
    build_theme,
)
from geosigma.themes import base
from geosigma.themes import themes as theme_specs

GX = np.arange(8) * 100.0
GY = np.arange(7) * 100.0
N_LAYERS = 3
COMPLEXITY = np.full((GY.size, GX.size), 2.0)

# Five TEM soundings; depth 20/40/60 m, thick per layer.
XS = np.array([150.0, 350.0, 550.0, 250.0, 450.0])
YS = np.array([150.0, 250.0, 350.0, 450.0, 550.0])
DEPTH = np.tile([20.0, 40.0, 60.0], (5, 1))
THICK = np.tile([5.0, 8.0, 12.0], (5, 1))


def _data(doi, idx=slice(None), **extra):
    attrs = {"depth": DEPTH[idx], "thick": THICK[idx], "doi": np.asarray(doi)[idx]}
    attrs.update(extra)
    return ThemeData(xs=XS[idx], ys=YS[idx], attributes=attrs, complexity=COMPLEXITY)


def _build(data, spec=None, **kw):
    spec = spec or theme_specs.skytem_spec(n_prereq=2)
    return build_theme(data, spec, GX, GY, N_LAYERS, **kw)


@contextlib.contextmanager
def _no_geosigma_warnings():
    with warnings.catch_warnings():
        warnings.simplefilter("error", GeoSigmaWarning)
        warnings.filterwarnings(
            "ignore", message=r".*reducers .* are not used", category=GeoSigmaWarning
        )
        yield


def _unchecked(monkeypatch, data, spec=None):
    """The grid with the doi check bypassed."""
    with monkeypatch.context() as m:
        m.setattr(base, "_check_doi", lambda spec, data, n_layers: data)
        return _build(data, spec)


FULL_DOI = np.array([50.0, 70.0, 45.0, 200.0, 30.0])
ONE_MISSING = np.array([50.0, np.nan, 45.0, 200.0, 30.0])


# ---- omit -------------------------------------------------------------------


def test_omit_equals_removing_the_points_beforehand():
    with pytest.warns(GeoSigmaWarning, match="omitted") as rec:
        g = _build(_data(ONE_MISSING))
    msg = next(str(w.message) for w in rec if "omitted" in str(w.message))
    assert "'SkyTEM'" in msg and "1 of 5 data point(s) (20.0%)" in msg
    keep = np.array([0, 2, 3, 4])
    with _no_geosigma_warnings():
        g_ref = _build(_data(ONE_MISSING, keep))
    np.testing.assert_array_equal(g, g_ref)


def test_omit_warning_comes_before_the_window_pass():
    spec = dataclasses.replace(theme_specs.skytem_spec(n_prereq=2), selection="nearest")
    seen = {}

    def window_fn(*args):
        seen["warned"] = any("omitted" in str(w.message) for w in rec)
        return base.windowed_nearest(*args)

    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        _build(_data(ONE_MISSING), spec, window_fn=window_fn)
    assert seen["warned"]


def test_per_layer_doi_omits_point_missing_in_any_layer():
    doi = np.tile(FULL_DOI[:, None], (1, N_LAYERS))
    doi[1, 2] = np.nan  # only layer 3 lacks doi for point 1
    with pytest.warns(GeoSigmaWarning, match="1 of 5"):
        g = _build(_data(doi))
    keep = np.array([0, 2, 3, 4])
    g_ref = _build(_data(doi, keep))
    np.testing.assert_array_equal(g, g_ref)


# ---- raise ------------------------------------------------------------------


def test_raise_stops_before_window_fn():
    spec = dataclasses.replace(theme_specs.skytem_spec(n_prereq=2), missing_doi="raise")

    def window_fn(*args):
        raise AssertionError("window_fn must not be called")

    with pytest.raises(ValueError, match="missing_doi='raise'"):
        _build(_data(ONE_MISSING), spec, window_fn=window_fn)


# ---- threshold --------------------------------------------------------------


def test_share_above_threshold_raises():
    doi = np.array([50.0, np.nan, np.nan, np.nan, 30.0])  # 60 % missing

    def window_fn(*args):
        raise AssertionError("window_fn must not be called")

    with pytest.raises(ValueError) as exc:
        _build(_data(doi), window_fn=window_fn)
    msg = str(exc.value)
    assert "3 of 5 data point(s) (60.0%)" in msg
    assert "max_missing_doi_fraction = 0.5" in msg
    assert "another name" in msg  # the column may be misnamed
    assert "fixed depth limit" in msg  # a method without doi
    assert "raise max_missing_doi_fraction" in msg


def test_share_at_threshold_omits():
    spec = dataclasses.replace(
        theme_specs.skytem_spec(n_prereq=2), max_missing_doi_fraction=0.6
    )
    doi = np.array([50.0, np.nan, np.nan, np.nan, 30.0])
    with pytest.warns(GeoSigmaWarning, match="3 of 5"):
        _build(_data(doi), spec)


@pytest.mark.parametrize("empty", ["absent", "all_nan"])
def test_missing_or_empty_column_raises(empty):
    data = _data(np.full(5, np.nan))
    if empty == "absent":
        del data.attributes["doi"]
    with pytest.raises(ValueError, match="max_missing_doi_fraction"):
        _build(data)


def test_raised_threshold_allows_omission():
    spec = dataclasses.replace(
        theme_specs.skytem_spec(n_prereq=2), max_missing_doi_fraction=1.0
    )
    doi = np.array([50.0, np.nan, np.nan, np.nan, 30.0])
    with pytest.warns(GeoSigmaWarning, match="omitted"):
        g = _build(_data(doi), spec)
    np.testing.assert_array_equal(g, _build(_data(doi, np.array([0, 4]))))
    # Without any doi column every point is omitted: the theme carries nothing.
    data = _data(doi)
    del data.attributes["doi"]
    with pytest.warns(GeoSigmaWarning, match="no 'doi' attribute"):
        g = _build(data, spec)
    assert np.all(g == base.NODATA_VARIANCE)


# ---- no change where doi is complete or not used ----------------------------


def test_full_doi_does_not_warn_and_grid_is_identical(monkeypatch):
    with _no_geosigma_warnings():
        g = _build(_data(FULL_DOI))
    g_unchecked = _unchecked(monkeypatch, _data(FULL_DOI))
    np.testing.assert_array_equal(g, g_unchecked)


def test_spec_without_doi_ignores_the_rule():
    """PACES masks at a fixed depth; a NaN doi in its data is irrelevant."""
    data = _data(np.full(5, np.nan))
    with _no_geosigma_warnings():
        _build(data, theme_specs.paces_spec(n_prereq=2))


@pytest.mark.parametrize("which", ["pacep", "mep"])
def test_fill_specs_are_unchanged(which, monkeypatch):
    """PACEP and MEP keep points without doi and fill them, as before (and say so)."""
    doi = np.array([50.0, np.nan, np.nan, np.nan, 30.0])  # above the threshold
    if which == "pacep":
        spec = theme_specs.pacep_spec(n_prereq=2)
        data = _data(doi)
    else:
        spec = theme_specs.mep_spec(n_prereq=2, doi_fill=40.0)
        data = _data(doi, mep_type=np.array([1.0, 0.0, 1.0, 0.0, 1.0]))
    assert spec.missing_doi == "fill"
    with pytest.warns(ChoiceWarning, match="3 of 5 data point"):
        g = _build(data, spec)
    g_unchecked = _unchecked(monkeypatch, data, spec)
    np.testing.assert_array_equal(g, g_unchecked)
    assert np.any(g < base.NODATA_VARIANCE)


# ---- doi <= 0 ---------------------------------------------------------------


def test_nonpositive_doi_warns_and_keeps_points(monkeypatch):
    doi = np.array([50.0, 0.0, 45.0, -1.0, 30.0])
    with pytest.warns(GeoSigmaWarning, match="2 data point") as rec:
        g = _build(_data(doi))
    assert not any("omitted" in str(w.message) for w in rec)
    g_unchecked = _unchecked(monkeypatch, _data(doi))
    np.testing.assert_array_equal(g, g_unchecked)


# ---- validation -------------------------------------------------------------


def _spec_kwargs():
    spec = theme_specs.fewtem_spec(n_prereq=2)
    return {f.name: getattr(spec, f.name) for f in dataclasses.fields(spec)}


@pytest.mark.parametrize("value", ["drop", "Omit", None])
def test_unknown_missing_doi_raises(value):
    with pytest.raises(ValueError, match="missing_doi must be one of"):
        ThemeSpec(**{**_spec_kwargs(), "missing_doi": value})


def test_fill_without_post_reduce_fn_raises():
    with pytest.raises(ValueError, match="needs a post_reduce_fn"):
        ThemeSpec(**{**_spec_kwargs(), "missing_doi": "fill"})


@pytest.mark.parametrize("value", [-0.1, 1.5])
def test_threshold_out_of_range_raises(value):
    with pytest.raises(ValueError, match="max_missing_doi_fraction"):
        ThemeSpec(**{**_spec_kwargs(), "max_missing_doi_fraction": value})


def test_defaults():
    spec = theme_specs.skytem_spec(n_prereq=2)
    assert spec.missing_doi == "omit"
    assert spec.max_missing_doi_fraction == 0.5
