# -*- coding: utf-8 -*-
#
# GeoSigma — original work.
# Author:     Rasmus Bødker Madsen (rbm@geus.dk)
# Co-authors: Frederik Falk; Claude (Anthropic)
"""ChoiceWarning: messages when a spec or helper makes a choice for the user.

The messages never change a result.
"""

from __future__ import annotations

import dataclasses
import warnings

import numpy as np
import pytest

from geosigma.preprocess.doi import resolve_doi
from geosigma.themes import ChoiceWarning, GeoSigmaWarning, ThemeData, build_theme
from geosigma.themes import base
from geosigma.themes import themes as theme_specs

GX = np.arange(8) * 100.0
GY = np.arange(7) * 100.0
N_LAYERS = 3
COMPLEXITY = np.full((GY.size, GX.size), 2.0)
XS = np.array([150.0, 350.0, 550.0, 250.0, 450.0])
YS = np.array([150.0, 250.0, 350.0, 450.0, 550.0])
DEPTH = np.tile([10.0, 16.0, 30.0], (5, 1))
MEP_TYPE = np.array([1.0, 0.0, 1.0, 0.0, 1.0])
SOME_MISSING = np.array([50.0, np.nan, 12.0, np.nan, 30.0])
FULL = np.array([50.0, 14.0, 12.0, 20.0, 30.0])


def _data(doi=None, idx=slice(None), **extra):
    attrs = {"depth": DEPTH[idx], **{k: np.asarray(v)[idx] for k, v in extra.items()}}
    if doi is not None:
        attrs["doi"] = np.asarray(doi)[idx]
    return ThemeData(xs=XS[idx], ys=YS[idx], attributes=attrs, complexity=COMPLEXITY)


def _build(data, spec):
    return build_theme(data, spec, GX, GY, N_LAYERS)


def _choice_messages(fn):
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        out = fn()
    return out, [str(w.message) for w in rec if issubclass(w.category, ChoiceWarning)]


def test_choice_warning_is_a_geosigma_warning_and_can_be_silenced_alone():
    assert issubclass(ChoiceWarning, GeoSigmaWarning)
    spec = theme_specs.pacep_spec(n_prereq=2)
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        warnings.filterwarnings("ignore", category=ChoiceWarning)
        _build(_data(SOME_MISSING), spec)
    assert not any(issubclass(w.category, ChoiceWarning) for w in rec)


# ---- PACEP / MEP fill -------------------------------------------------------


@pytest.mark.parametrize(
    "spec, extra, value",
    [
        (theme_specs.pacep_spec(n_prereq=2), {}, "15 m"),
        (
            theme_specs.mep_spec(n_prereq=2, doi_fill=37.5),
            {"mep_type": MEP_TYPE},
            "37.5 m",
        ),
    ],
    ids=["pacep", "mep"],
)
def test_fill_specs_say_what_they_fill_with(spec, extra, value):
    _, msgs = _choice_messages(lambda: _build(_data(SOME_MISSING, **extra), spec))
    assert len(msgs) == 1
    msg = msgs[0]
    assert f"'{spec.name}'" in msg and "2 of 5 data point(s) (40.0%)" in msg
    assert value in msg
    assert "Danish national model" in msg
    assert "missing_doi='omit' or 'raise'" in msg and "own spec" in msg
    assert "per cell" not in msg and "window pass" not in msg
    # Full doi: no message.
    _, msgs = _choice_messages(lambda: _build(_data(FULL, **extra), spec))
    assert msgs == []


def test_fill_message_does_not_change_the_grid(monkeypatch):
    spec = theme_specs.pacep_spec(n_prereq=2)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        g = _build(_data(SOME_MISSING), spec)
    monkeypatch.setattr(base, "_check_doi", lambda spec, data, n_layers: data)
    np.testing.assert_array_equal(g, _build(_data(SOME_MISSING), spec))


def test_pacep_with_omit_equals_removing_the_points_beforehand():
    spec = dataclasses.replace(theme_specs.pacep_spec(n_prereq=2), missing_doi="omit")
    with pytest.warns(GeoSigmaWarning, match="omitted"):
        g = _build(_data(SOME_MISSING), spec)
    keep = np.array([0, 2, 4])
    with warnings.catch_warnings():
        warnings.simplefilter("error", GeoSigmaWarning)
        warnings.filterwarnings(
            "ignore", message=r".*reducers .* are not used", category=GeoSigmaWarning
        )
        g_ref = _build(_data(SOME_MISSING, keep), spec)
    np.testing.assert_array_equal(g, g_ref)


# ---- ignored doi ------------------------------------------------------------


def test_ignored_doi_is_reported_with_the_mask_used_instead():
    spec = theme_specs.paces_spec(n_prereq=2)
    g, msgs = _choice_messages(lambda: _build(_data(SOME_MISSING), spec))
    assert len(msgs) == 1
    msg = msgs[0]
    assert "'PACES'" in msg and "doi for 3 of 5 data point(s)" in msg
    assert "ignored" in msg and "'18 < depth'" in msg and "own spec" in msg
    # The grid is the one without any doi column.
    with warnings.catch_warnings():
        warnings.simplefilter("error", GeoSigmaWarning)
        warnings.filterwarnings(
            "ignore", message=r".*reducers .* are not used", category=GeoSigmaWarning
        )
        np.testing.assert_array_equal(g, _build(_data(), spec))


@pytest.mark.parametrize("doi", [None, np.full(5, np.nan)], ids=["absent", "all_nan"])
def test_no_ignored_doi_message_without_doi_values(doi):
    _, msgs = _choice_messages(
        lambda: _build(_data(doi), theme_specs.paces_spec(n_prereq=2))
    )
    assert msgs == []


def test_spec_that_uses_doi_gets_no_ignored_doi_message():
    spec = theme_specs.fewtem_spec(n_prereq=2)
    _, msgs = _choice_messages(lambda: _build(_data(FULL), spec))
    assert msgs == []


# ---- resolve_doi ------------------------------------------------------------


def test_resolve_doi_reports_counts_and_fallback():
    doi = np.array([100.0, np.nan, np.nan, np.nan, 200.0])
    top = np.array([0.0, 40.0, np.nan, 80.0, 0.0])
    thick = np.array([0.0, 20.0, 15.0, 5.0, 0.0])
    with pytest.warns(ChoiceWarning) as rec:
        out = resolve_doi(doi, horizon_top=top, horizon_thickness=thick)
    msg = str(rec[0].message)
    assert "estimated doi for 2 of the 3 point(s) without one (5 in total)" in msg
    assert "1 stay NaN" in msg
    assert "fallback doi 150 m (the mean of the reported doi)" in msg
    assert "Danish MATLAB" in msg and "missing_doi='omit'" in msg
    np.testing.assert_array_equal(out, [100.0, 40.0, np.nan, 150.0, 200.0])


def test_resolve_doi_reports_the_fallback_source():
    with pytest.warns(ChoiceWarning, match=r"given as fallback_doi"):
        resolve_doi(np.array([np.nan, 10.0]), fallback_doi=99.0)
    with pytest.warns(ChoiceWarning, match=r"no doi was reported") as rec:
        resolve_doi(np.array([np.nan, np.nan]))
    assert "estimated doi for 2 of the 2" in str(rec[0].message)
    assert "no conductive horizon" in str(rec[0].message)


def test_resolve_doi_without_missing_values_is_silent():
    with warnings.catch_warnings():
        warnings.simplefilter("error", ChoiceWarning)
        resolve_doi(np.array([10.0, 20.0]))
