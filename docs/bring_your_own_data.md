# Bring your own data

GeoSigma's variance-map themes are model-agnostic: the engine never touches raw
data. It sees only the **locations** where a source informs a layer boundary and
the per-location **attributes** that govern the uncertainty there, and from those
plus the distance from each grid cell to the informed locations around it, it
computes the **variance of interpreting that boundary given this one type of
information**. At each cell and layer it uses the data point that gives the
lowest variance (choice 2).
Everything specific to a data type — a geophysical survey, a borehole, a
digitised interpretation — is expressed as a `ThemeSpec` and a small amount of
per-point preparation.

This document is the practitioner's guide to configuring a theme for your own
region and data. It is organised around the **distinct scientific choices** a
theme author must make. Each is a question that different geology or a different
data type could reasonably answer differently; none is an implementation detail.
There are fourteen, in three groups:

- **Part A — choices expressed in the `ThemeSpec`** (eight). The spec is a plain
  dataclass; these are its fields and the formulae it carries.
- **Part B — choices in the per-point preparation layer** (four). These are made
  *before* the spec is applied, when a raw source is turned into the point cloud
  and attributes the engine consumes.
- **Part C — the choices made at combination** (two). How uncertain the model is
  where no data say anything: the background variance (`prior`) that every
  combined variance map needs; and the depth floor, the smallest uncertainty a
  boundary may have at its depth.

Boreholes have a builder of their own (`build_well_theme`) rather than a
`ThemeSpec`, so they are covered separately in **Part D — boreholes**, including
the quality-rating convention that the borehole tables depend on.

For each choice you get: the **question** in plain terms, the **parameter(s)**
that express the answer, **how to reason about it** for your own setting, and the
**Danish answers** as worked illustrations. The Danish values are **calibrated to
the Danish national hydrostratigraphic model** (the DK-model). They are examples
of reasoning, not defaults: do not reuse them for another model without your own
justification. Their scientific justification
is the subject of a forthcoming publication — cited below as
**[methods citation]** (placeholder, to be filled on publication).

> **File formats are covered elsewhere.** How the point data, manifest, and
> complexity grid are laid out on disk — column conventions, the `attr__LNN`
> per-layer blocks, the complexity contract — is specified in
> [`theme_format.md`](theme_format.md). This document is about *what to put in
> them and why*, not their syntax; it cross-references rather than restates.

---

# Part A — choices expressed in the `ThemeSpec`

A `ThemeSpec` is the uncertainty model for one information source. Its fields are
the answers to choices 1–8. Two of its callables — `var0_fn` (*how certain is the
interpretation where the source sees the boundary?*) and `mask_fn` (*can the
source see the boundary at all?*) — are the model's two central knobs; the rest
tune the spatial behaviour around them.

> ### A design invariant: you do not weight themes
>
> A natural first question is *"how do I weight my themes against each other?"*
> You don't — and this is deliberate, not a missing feature. Themes combine as
> **Gaussian precision addition**: the final precision (1/variance) at a cell is
> the sum of the themes' precisions, `1 / Σ(1/θ)`. That sum is the correct
> posterior *only if each theme contributes independent information*. Introducing
> combination weights would assert that some evidence counts for more or less than
> its own stated precision — which breaks the independence the addition relies on
> and no longer corresponds to any posterior.
>
> A method's relative importance is therefore expressed **inside the theme, through
> the uncertainty it claims** — a smaller `var0`, a wider certainty plateau, a
> deeper reach all make a method count for more where it applies, exactly as much
> as its own physics warrants. If you find yourself wanting to down-weight a
> theme, the correct lever is to raise its claimed variance (choice 6) or tighten
> its reach (choice 7), not to add a weight. Get each theme's self-described
> uncertainty right and the combination takes care of itself.

## Choice 1 — Spatial support of a data point (search window)

**Question.** How far from a data point may its measurement be allowed to inform a
grid cell?

**Parameter.** `ThemeSpec.search_radius` — the half-width, in grid cells, of the
square window slid over the grid. The data points inside that window are the
candidates to inform the cell (which one is used is choice 2); beyond it a point
contributes nothing.

**Reasoning for your setting.** This is a statement about **data density and the
support of a single measurement**, expressed in cells, so it depends on your grid
resolution. A dense, areally-averaging survey justifies a wider window than sparse
point measurements; a method whose footprint is essentially a point argues for a
small radius. Set it large enough that the window rarely comes up
empty in areas you consider covered, but not so large that a measurement is
allowed to speak for ground it never sampled. (The correlation *range*, choice 3,
governs how fast certainty then decays with distance; `search_radius` only bounds
how far the search looks.)

Cells whose window turns up no point at all are the main source of the
`NODATA_VARIANCE` sentinel in a finished grid, and cells inside the window but
outside the plateau are the main source of `inf` — see *Two kinds of "no
information"* under choice 7 for why a grid full of both is normal.

**Danish illustration [methods citation].** PACES `search_radius = 1`; reflection
seismic `search_radius = 8`; the TEM methods and the borehole logs use `6`.

## Choice 2 — Which data point informs a cell (selection)

**Question.** Several data points can lie in a cell's window. Which one decides
the cell's variance for a given layer boundary?

**Parameter.** `ThemeSpec.selection`, `"min_variance"` (default) or `"nearest"`;
`selection:` in a YAML spec, or under `spec_options:` in a manifest for a
built-in spec ([`theme_format.md` §3.3](theme_format.md#33-spec_options-overriding-a-built-in-spec)).

- **`"min_variance"`** — the method of Madsen et al. (2026), Appendix A, Eq. 13:
  each cell takes "the lowest uncertainty from the contributing data points".
  For every layer, every point in the window that **reaches the layer** is
  evaluated with its own attributes: its own `var0` (choice 6), its own plateau
  half-width (choice 5) and the cell's correlation range (choice 3). The cell
  keeps the lowest variance. A point reaches a layer when the depth criterion
  (choice 7) does not exclude it, its boundary depth is known (a `NaN` depth
  means the point does not reach the layer), and the layer is active (choice 8).
- **`"nearest"`** — the method of the MATLAB code: the nearest point in the
  window is chosen once for all layers, and the depth criterion is applied to
  it afterwards. Where the nearest point does not reach a layer, the cell gets
  no information from this theme even if a point farther away does reach it.
  The validation harness uses this setting to reproduce the MATLAB grids.

**Reasoning for your setting.** Use `"min_variance"`. Two consequences are worth
knowing. A farther point can win over a nearer one when it is more precise —
a thinner inversion layer, a shallower boundary, a wider plateau — so a cell is
always informed by the best evidence in reach, not by the closest. And a point
that cannot see a boundary no longer hides one that can: under `"nearest"`, a
short borehole log or a shallow sounding next to a deeper one blanks the cells
around it for every boundary below its reach.

**Reducers (only with `"nearest"`).** Under `"nearest"`, several points can sit
at exactly the minimum distance, and their attributes must be reduced to one
value per cell: `ThemeSpec.reducers` maps each attribute to `"mean"`, `"min"`,
`"max"` or `"first"`. `"first"` takes the value from the first point (lowest
index) whose *window* contains the cell — used for a categorical label. Under
`"min_variance"` every point is evaluated with its own values, so reducers are
not used: a YAML spec then lists its attributes (`attributes: [depth, doi]`),
and a YAML spec that gives reducers anyway loads with a warning that they are
ignored.

**Danish illustration [methods citation].** GeoSigma uses `"min_variance"` for
all the Danish themes. The MATLAB reductions survive for `"nearest"`:
interpreted depth by `mean`, layer thickness by `min` for SkyTEM, `mean` for
many-layer and towed TEM and `max` for reflection seismic, the logs' reach by
`min`, and MEP's acquisition type by `first`. On the Jylland model the change
from `"nearest"` to `"min_variance"` lowers the standard deviation in a few
million cell-layers by typically a few decimetres, and gives information to
cells the nearest point used to blank; see
[`deviations_from_matlab.md`](deviations_from_matlab.md#point-selection-the-lowest-variance-reaching-point).

## Choice 3 — Correlation range vs geological complexity (and a deep-layer regime)

**Question.** How far does a boundary interpretation stay spatially correlated —
i.e. how quickly does certainty decay with distance — as a function of the *local
geological complexity*? And do deep layers follow a different rule from shallow
ones?

**Parameter.** `ThemeSpec.range_model` — a list of `RangeGroup(layers,
range_by_complexity)`. Each group covers a set of layers and gives the correlation
range for each complexity class (index 0 is the unused "unknown" slot; indices 1…K
are complexity classes low→high). A single group with `layers="all"` means one
regime for every layer; two groups split the layer axis into a shallow and a deep
regime. Complexity classes come from an optional class grid (see the complexity
contract in [`theme_format.md`](theme_format.md)); with no grid the engine assumes
uniform class 1 (the least complex).

**The map must lie on the model grid.** Supply a complexity map with the same
origin, cell size and number of cells as your model grid. GeoSigma does not
resample, shift, crop or pad it; it checks the alignment and stops with an error
if the map does not fit. Putting your map on the model grid is your preparation
step, done once: crop a larger map, shift it if its cell edges are offset by
part of a cell, or vote a finer or coarser map onto the model cells. The
Bjerringbro example's `data_prep/crop_complexity.py` shows both cases (a
half-cell shift as in the MATLAB code, and a majority vote where the most
complex class wins ties).

**Class order.** Inside GeoSigma a higher class is always more complex, and the
table is indexed that way. Your map may be coded the other way round, so whenever
you supply one from disk you must say which way it runs; there is no default. In
a manifest, write `complexity: {path: map.tif, order: higher_is_more_complex}`,
or `order: lower_is_more_complex` together with `n_classes: 4` (the number of
classes), and the values are reversed on loading. In a script, read the map with
`geosigma.themes.read_complexity_grid(path, order=..., n_classes=...)`; an array
you pass in directly (`complexity: external`, or `ThemeData(complexity=...)`) must
already be in the internal order. Check the legend of your source before you fill
this in: the Danish map's report numbers its classes from 1 = high to 4 = low,
but the file stores 5 minus that number, so the file is `higher_is_more_complex`.

**Reasoning for your setting.** Two decisions live here. First, **does correlation
length depend on geological complexity in your area, and how?** Where structure is
simple and layer-cake, interpretations stay correlated over long distances (a long
range); where geology is complex, they decorrelate quickly (a short range). If you
have a complexity classification, encode that dependence as the per-class table; if
you do not, use a single uniform range and declare `complexity: none`. Second,
**do deeper layers behave differently?** If a distinct deep stratigraphy (in
Denmark, the pre-Quaternary) has its own correlation behaviour, split the layers
into two `RangeGroup`s. The split index itself is a property of your model, not of
the theme.

**Danish illustration [methods citation].** Most themes use ranges of 500 / 400 / 250 /
100 m for complexity classes 1–4 (least to most complex), with a pre-Quaternary
override of 500 m for the deep layers; the gamma and resistivity logs use the same
range model as the other geophysical themes. Towed TEM instead uses a flat 100 m for
every class and depth.

## Choice 4 — The certainty decay kernel

**Question.** Once you are beyond the near-source plateau, *how* does certainty
fall off with distance — the shape of the decay curve?

**Parameter.** `ThemeSpec.cert_fun_name` — the **name** of a kernel in GeoSigma's
registry. A kernel maps `(dist, range_, width, sill)` to a certainty value; the
spec stores only the name so it stays serialisable to and from YAML.

A *certainty function* (kernel) is the decay model: given the distance from a cell
to a contributing data point, the effective correlation range, the plateau
half-width (choice 5), and the plateau certainty `sill = 1/var0` (choice 6), it
returns the certainty at that cell. GeoSigma ships these named kernels:

| Kernel | Inside the plateau (`dist <= width`) | Outside | Status |
|---|---|---|---|
| `kernel_with_point_tail` | `sill * exp(-1.5 dist² / range²)` | Gaussian tail centred on the data point, starting from the value at the edge | **Recommended**; used by the Danish specs |
| `FRAFA_apr2023` | flat, `sill` | Gaussian decay measured from the plateau edge | Used by PACES and reflection seismic |
| `ILM_oct2023` | `sill * exp(-3 dist² / range²)` | zero | MATLAB |
| `ILM_sep2023` | rises from the data point to `sill` at the edge (sign error) | zero | **Legacy**, validation only |
| `RBM_oct2023` | as `kernel_with_point_tail` | Gaussian tail with a jump at the edge | **Legacy**, validation only |

`kernel_with_point_tail` treats a sounding as 1D information at its x, y
location, like a borehole. Inside the sensitivity kernel the certainty decays
gently from the data point. Outside it, a Gaussian decay that is also centred on
the data point takes over from the kernel's value at the edge:

```
dist <= width:  sill * exp(-1.5 dist^2 / range^2)
dist >  width:  sill * exp(-1.5 width^2 / range^2) * exp(-3 (dist^2 - width^2) / range^2)
```

The value is continuous at the edge; the slope changes there (the tail decays
twice as fast as the kernel at `dist = width`).

The two legacy kernels are kept only to reproduce the MATLAB grids of the
national model. Asking for one raises an error unless the spec sets
`allow_legacy_cert_fun=True` (YAML: `allow_legacy_cert_fun: true`); see
[`deviations_from_matlab.md`](deviations_from_matlab.md).

**Reasoning for your setting.** If your data type or geological setting implies a
different decay assumption, register your own kernel and reference it by name — the
same mechanism the built-ins use. Register once at start-up:

```python
from geosigma.themes import register_certainty_function

def linear_falloff(dist, range_, width, sill):
    """Certainty falls linearly from `sill` at the plateau to zero at `range_`."""
    import numpy as np
    return sill * np.clip(1.0 - dist / range_, 0.0, None)

register_certainty_function("MYORG_jan2026", linear_falloff)  # NAME_MONYYYY
```

A kernel must declare exactly these four positional parameters, in order:

| argument | meaning |
|----------|---------|
| `dist`   | distance from the grid cell to a contributing data point |
| `range_` | effective correlation range (the decay length; from choice 3) |
| `width`  | plateau half-width — inside it the kernel does not decay (choice 5) |
| `sill`   | certainty at the plateau, `1 / var0` (choice 6) |

All arguments broadcast as numpy arrays, so a kernel evaluates a whole grid stack
at once. `register_certainty_function` validates the signature and raises
`TypeError` if it does not match, or `ValueError` if the name is already
registered (pass `overwrite=True` to replace deliberately). Then reference it from
the spec exactly like a built-in: `cert_fun_name="MYORG_jan2026"`. New library
kernels belong in `geosigma/themes/certainty_functions.py`, never scattered across
theme scripts.

**Danish illustration [methods citation].** PACES and reflection seismic use
`FRAFA_apr2023` (a flat plateau, Gaussian decay outside); the TEM, PACEP, MEP
and log themes use `kernel_with_point_tail`. The national MATLAB run used the
legacy `ILM_sep2023` for those themes.

## Choice 5 — The near-source plateau half-width

**Question.** Out to what distance is the source's certainty at full strength
before it begins to decay — and does that distance grow with the boundary's depth?

**Parameter.** `ThemeSpec.kernel_fn` — a callable on the attributes (each
point's own with `selection="min_variance"`, the reduced cell values with
`"nearest"`; choice 2) returning the plateau half-width `width` (the `width` argument the kernel receives).
It may return a constant or a value that varies per point (or cell).

**Reasoning for your setting.** The plateau is the neighbourhood in which you treat
the source as *directly* informative rather than extrapolated. A method that
genuinely averages over an area supports a wide plateau; a near-point method a
narrow one. Whether the plateau should **grow with depth** is a physical question:
if a method's lateral footprint widens with depth (as many soundings' do), a
depth-dependent width captures that; if not, a constant is right. Return a constant
for depth-independent support, or a function of `depth` for a footprint that
widens.

**Danish illustration [methods citation].** The gamma and resistivity logs use 0 (no
plateau, see below); PACES/PACEP/MEP a constant 75; reflection seismic a constant 1 (essentially no plateau). SkyTEM
uses `max(2·depth, 75)` and the other TEM methods `max(depth, 75)` — a plateau that
widens with depth.

> **Borehole logs: a geophysical measurement without a spatial footprint.** A gamma
> or resistivity log is a geophysical measurement made with an instrument in the
> borehole, not borehole (lithology) data, so the logs are handled like the other
> geophysical themes: the same engine, the same kernel (`kernel_with_point_tail`)
> and the same range model. The one thing that sets them apart is that the
> instrument's spatial sensitivity is negligible compared with the model grid: a
> log measures at its x, y location. Their plateau is therefore 0, and with
> `width = 0` the kernel is a pure Gaussian decay from the log,
> `sill · exp(-3 d² / range²)`. The log's own `var0` and its reach (`doi`, see
> choice 7) are unchanged. The national MATLAB run used a 150 m plateau and the
> graded range table in every layer; on Jutland the change raises the
> log-informed cell-layers from 454 957 to 680 589 (gamma and resistivity
> together) and lowers the median final standard deviation in the affected cells
> from 7.8 m to 4.6 m (see
> [deviations_from_matlab.md](deviations_from_matlab.md#borehole-logs-point-measurements-without-a-plateau)).

## Choice 6 — The base interpretation variance (`var0`)

**Question.** Where the source *does* see the boundary, how uncertain is the
interpreted depth — and does that uncertainty stay constant, or grow with depth,
layer thickness, or acquisition mode?

**Parameter.** `ThemeSpec.var0_fn` — a callable on the attributes (as for
choice 5) returning `var0` (the variance at the plateau; the kernel uses `sill = 1/var0`).
This is the magnitude of the source's claimed uncertainty and, per the design
invariant above, is where a method's relative importance is expressed.

**Reasoning for your setting.** This is the heart of the theme. There are two broad
archetypes. Some methods have sensitivity roughly **constant with depth** — a flat
`var0` (e.g. reflection picks whose quality does not degrade downward). Others
**degrade with depth** — `var0` grows as the boundary deepens (most electrical and
electromagnetic methods). Write the formula that your understanding of the method's
physics dictates; it may also depend on a layer's thickness (a thicker layer
interpreted more confidently) or on an acquisition mode. Calibrate its magnitude to
a real, defensible uncertainty in the units of the boundary (metres² of depth
variance) — because this number, not a weight, is what sets how much the method
counts in the combination.

**Danish illustration [methods citation].** Reflection seismic uses a constant
`(0.5·15)² = 56.25`; the gamma log a constant `2.25`; PACES a depth-growing
`(0.5·max(2, 0.25·depth))²`; the thickness-driven TEM methods `(0.5·1.2·thick)²`;
MEP switches formula by acquisition type (Wenner-2D vs other).

> **What `thick` is.** For the TEM family, `thick` is the thickness of the layer
> of the deterministic inversion model that holds the interpreted boundary, at
> the sounding where the interpreter placed the point. It is always > 0 and
> usually grows with depth, because the inversion model's layers get thicker
> with depth, so the uncertainty of an interpreted boundary grows with depth.
> It is **not** the thickness of the hydrostratigraphic layer, which is zero
> where a layer pinches out and would give `var0 = 0`, i.e. infinite certainty
> (`build_theme` warns about both). Write `NaN` where the boundary lies in the
> inversion model's half-space. Reflection seismic uses the field as a code
> (20 = not resolved, 10000 = resolved), and the national borehole-log inputs encode the
> log's reach in it (the log specs read the reach from `doi`). See [`theme_format.md` §2.4](theme_format.md#24-what-thick__l-means)
> for the full table.

## Choice 7 — Where the source can see the boundary (reach and shallow floor)

**Question.** Under what conditions does this source carry *no* usable information
about a boundary — because the boundary lies deeper than the method reached, or
shallower than it can resolve?

**Parameter.** `ThemeSpec.mask_fn` (`mask:` in YAML), the theme's **depth
criterion**: true where the source cannot see the boundary. With
`selection="min_variance"` (choice 2) it is evaluated on each point's own
attributes and decides which layers the point reaches; with `"nearest"` it is
evaluated on the nearest point's (reduced) attributes and blanks the cell. The
**shallow cutoff** is conceptually part of this same choice — the minimum depth
below which the source is untrustworthy — but in the current code it is
implemented as a sentinel *inside* `var0_fn` rather than in `mask_fn`.
*(Implementation note: this split is historical; unifying the shallow floor into
`mask_fn` is a v0.2.0 polish, deferred to avoid numeric changes near release —
see [`deferred_decisions.md`](deferred_decisions.md).)*

The depth criterion can take the reach from three places, and the spec decides
which:

- **a depth of investigation per data point**, the `doi` attribute
  (`doi < depth`, or `depth > doi`);
- **a fixed depth** for the whole method, written into the criterion (PACES:
  `depth > 18`), when the data carry no usable `doi`;
- **a fill rule** in a Python spec, for data points that lack `doi` (PACEP and
  MEP; see choice 9).

`doi` is therefore optional in the data format: a spec that does not read it
needs none, and a spec that reads it says what happens to points without one
(choice 9).

**Reasoning for your setting.** Every source has a domain of validity. The **deep
limit** is usually a depth-of-investigation or penetration: below it the signal no
longer constrains the boundary, so the cell must be no-information rather than
confidently wrong — mask where `reach < depth`. The **shallow limit** is where a
method loses resolution near the surface (a first-arrival blind zone, a minimum
layer thickness): below it, likewise, no information. State both honestly; masking
too little is worse than masking too much, because an overconfident wrong value
propagates into the combination as if it were evidence.

**Danish illustration [methods citation].** The TEM methods mask where the
depth-of-investigation is shallower than the boundary (`doi < depth`); the logs
mask boundaries deeper than the log's reach (`depth > doi`, with `doi` the log's
maximum depth, one value per log; see
[`theme_format.md` §2.4](theme_format.md#24-what-thick__l-means)); PACES uses a
fixed 18 m; reflection seismic masks cells whose resolution code is below 100
(20 = not resolved). Shallow floors vary by method — e.g. SkyTEM
excludes boundaries above 5 m, the resistivity log above 10 m.

### Two kinds of "no information": the sentinel and `inf`

A theme grid you have just built will normally contain **both** `100000` and
`inf`, often in large numbers. Neither is an error, and they are not the same
thing. A first build that comes out mostly `inf` reads like a failure; it is not.

`build_theme` computes `variance = 1 / cert`, so the two values are just the two
ways `cert` can vanish:

| value | cause | meaning |
|---|---|---|
| `NODATA_VARIANCE` (`100000`) | `cert` came out `NaN` — no data point anywhere in the cell's search window (choice 1), or an unknown complexity class — **or** `mask_fn` / `active_layers` fired (choices 7, 8) | the theme claims *near*-total ignorance, as a finite number |
| `inf` | `cert` came out exactly `0` | the theme claims *total* ignorance |

`cert` hits exactly zero when a data point **is** inside the search window but
its distance exceeds the plateau half-width (choice 5) under a plateau-limited
kernel. `ILM_oct2023` and the legacy `ILM_sep2023` — and the example kernel
below — are written in the multiplicative form `(dist <= width) * sill *
exp(...)`, which is literally `0 * something` outside the plateau. (This form is
deliberate and matches the MATLAB: see the note in
`geosigma/themes/certainty_functions.py`. The `np.where`-based kernels
`kernel_with_point_tail`, `FRAFA_apr2023` and `RBM_oct2023` never return an
analytic zero, but their Gaussian tail can still underflow to `0` at a large
enough `dist / range_`, giving the same `inf`.)

So `inf` cells are the annulus between the plateau edge and the search-window
edge. If nearly your whole grid is `inf`, the usual cause is a plateau that is
small relative to your cell size while `search_radius` is comparatively wide —
a statement your spec is making, not a bug. Widen the plateau only if the source
really is directly informative that far out.

**It is harmless downstream, and deliberately so.** Themes combine as parallel
precisions, `1 / Σ(1/θ)`, and `1/inf` is exactly `0`: an `inf` cell contributes
*no* precision, which is precisely the right behaviour for "this theme knows
nothing here". `combine_variances` handles it directly; nothing needs cleaning
up first. Note the asymmetry with the finite sentinel: `100000` contributes a
small but **non-zero** precision of `1e-5`, so a cell where all *N* themes are
at the sentinel combines to `100000 / N` rather than to infinity. That is
faithful to the reference implementation, which uses the same `100000`
throughout.

The one place `inf` does bite is **plotting** — it flattens any automatic colour
scale. Mask it out when you look at a grid:

```python
finite = np.isfinite(grid) & (grid < 100000.0)
plt.imshow(np.where(finite, grid, np.nan)[:, :, 0], origin="lower")
```

## Choice 8 — Which boundaries the source constrains at all (active layers)

**Question.** Does this source inform every modelled boundary, or only a specific
subset of them?

**Parameter.** `ThemeSpec.active_layers` — `None` (the default) means the source is
applied to every layer; otherwise an explicit set of layer indices, and all other
layers receive the no-information sentinel. When the set is derived from the data
it is usually carried as a manifest `spec_params` value (see
[`theme_format.md`](theme_format.md)).

**Reasoning for your setting.** Some methods, by their nature, only bear on certain
horizons — a method that images a specific reflector, a log run only over part of
the section. If yours is one, restrict it to those layers so it does not silently
claim (even as no-information) to speak about boundaries it never addressed. If the
subset is a property of *each dataset* rather than the method in general, compute it
during preparation and pass it through `spec_params`. Most themes leave this
`None`.

**Danish illustration [methods citation].** Reflection seismic is restricted to the
layers whose geophysical thickness exceeds 1000 m (a data-derived set); every other
theme applies to all modelled layers.

---

# Part B — choices in the per-point preparation layer

The preparation layer turns a raw source into the point cloud and attribute arrays
the engine consumes. It runs *before* the spec, in an **adapter** you write for
your data (see [`theme_format.md`](theme_format.md) for the file the adapter
produces). The four choices below are made here, not in the `ThemeSpec` — but they
are scientific choices all the same, and should be recorded in the bundle's
provenance notes.

## Choice 9 — Data points without a depth of investigation

**Question.** Some data points do not report the depth of investigation (`doi`)
that the theme's depth criterion needs. Leave them out, stop, or estimate a
value?

Three principles govern the answer. GeoSigma never makes up a `doi`: a value is
filled only when the theme's spec, or a function the user calls, says so, and
then it tells the user. The user is never left with a choice made for them
without knowing it. And the user never loses data without being told.

**Parameters.**

- `ThemeSpec.missing_doi` (`missing_doi:` in YAML, or under `spec_options:` in a
  manifest), checked per data point before any point is selected, and only for
  a spec that reads `doi`:
  - `"omit"` (default) — leave those points out, with a `GeoSigmaWarning`
    giving the theme, the number and the share of points.
  - `"raise"` — stop with an error before anything is computed.
  - `"fill"` — keep them and let the spec fill the `doi` with its
    `post_reduce_fn`. Python specs only; the built-in PACEP and MEP specs use
    it. The fill acts on each point (`selection="min_variance"`) or on the
    reduced cell values (`selection="nearest"`, as in MATLAB).

  A point counts as missing when it lacks `doi` in any layer.
- `ThemeSpec.max_missing_doi_fraction` (default `0.5`) — a guard against
  silent data loss. When a larger share of the points lacks `doi`, or the `doi`
  column is absent or empty, `"omit"` stops with an error instead: the column
  may be missing or named differently, or the method may need a fixed depth in
  its criterion instead (choice 7). Raise the threshold (up to `1.0`) when the
  loss is intended, e.g. `dataclasses.replace(spec, max_missing_doi_fraction=1.0)`
  or `max_missing_doi_fraction: 1.0` in YAML.
- `geosigma.preprocess.doi.resolve_doi` — estimates a missing `doi` per
  sounding, before the theme is built, from a *conductive horizon* sampled at
  each sounding's location: capped at the horizon's top where the horizon is
  thick (`min_horizon_thickness`), otherwise a regional fallback (the mean of
  the reported values, or `fallback_doi`; `fallback_when_empty` when nothing is
  reported). It is the rule of the Danish MATLAB code. Nothing in the library
  calls it for you: calling it is the user's choice, and the alternative to
  letting the theme omit those points.

**Messages, and how to silence them.** When a spec or a helper makes a choice
for you, GeoSigma sends a `ChoiceWarning` (a subclass of `GeoSigmaWarning`):
PACEP or MEP filling a missing `doi` (with the value used); a spec that does
not read `doi` while the data carry values (they are ignored, and the message
names the depth criterion used instead); and `resolve_doi` (how many values it
estimated, how many stay `NaN`, and the fallback). Silence just these with
`warnings.filterwarnings("ignore", category=ChoiceWarning)`; the warnings
about omitted data are plain `GeoSigmaWarning`s and stay on.

**Reasoning for your setting.** A filled `doi` is an interpretation, not a
measurement. If your source records `doi` for nearly all points, `"omit"` is the
honest default. If many points lack it, decide whether a physically motivated
estimate exists for your setting (call `resolve_doi`, or your own rule, in the
adapter, and record it in the bundle's provenance notes), whether the method
has a fixed reach (write it into the depth criterion), or whether the data
should be fixed at the source.

**Danish illustration [methods citation].** The airborne and few/many/towed TEM
converters call `resolve_doi` with the Palaeogene conductive clay as the horizon
(capped at the clay top where it is at least 10 m thick, otherwise the mean
recorded `doi`, or 150 m if none is recorded). PACEP fills a missing `doi` with
15 m and MEP with the mean of its recorded values, an interpretation inherited
from the Danish national model. PACES has no usable `doi` and uses a fixed
18 m.

## Choice 10 — Temporal currency filter

**Question.** Which observations are recent or relevant enough to include, rather
than superseded by later data or by the model epoch?

**Parameter.** A date filter in the adapter, comparing each observation's survey
year against the model year. The rule (and the column it reads) is recorded in the
bundle's `_notes` (see [`theme_format.md`](theme_format.md)).

**Reasoning for your setting.** Decide what "current" means for your compilation:
keep observations up to the model epoch, drop pre-standardisation vintages, or
whatever your data quality demands. The point is that the cut is an explicit,
recorded decision — a reader must be able to reproduce your row set — not an
incidental side effect of which files you happened to load.

**Danish illustration [methods citation].** Points are kept where the survey year does
not exceed the model year; reflection seismic and the borehole logs read the survey
year from a `d_year` column, the geophysical soundings from `m_year`.

## Choice 11 — De-duplicating coincident observations

**Question.** When several records share the same location, which one survives into
the point cloud?

**Parameter.** A de-duplication rule in the adapter, keyed on coordinates. The rule
is recorded in `_notes`.

**Reasoning for your setting.** Coincident records — re-processings, re-surveys,
duplicated exports — must be collapsed, and the rule is a real choice: keep the
most recent, keep the first, or average. Whatever you choose, apply it consistently
and record it, because it changes which measurement speaks for that location.

**Danish illustration [methods citation].** Records are de-duplicated on their `(x, y)`
coordinates, keeping the last occurrence (matching the reference pipeline's
unique-by-rows behaviour). The rule is the same for all ten themes.

## Choice 12 — Mapping source columns to attributes (and fixed-value overrides)

**Question.** Which raw column supplies each attribute the spec consumes — the
interpreted depth, a thickness, a depth-of-investigation, an acquisition type — and
is any attribute deliberately set to a fixed value rather than read from the data?

**Parameter.** The adapter's mapping from source columns into the `ThemeData`
attribute blocks (whose on-disk form is specified in
[`theme_format.md`](theme_format.md)), plus any constant overrides it writes.

**Reasoning for your setting.** This is where your data's idiosyncrasies are
absorbed so the spec can stay generic: pick the column that means "interpreted
boundary depth", the one that means "how deep the method saw", and so on, and name
them as the attributes the spec expects. Sometimes the right answer is a **constant,
not a column** — when a method's reach is effectively fixed, encoding it as a single
value is more honest than a spurious per-point column. Record which columns fed
which attributes (and whether they are raw or already processed) in the provenance
notes.

**Danish illustration [methods citation].** Interpreted depths come from the model's
per-layer depth array, and `thick` from the per-layer thickness of the inversion-model
layer holding each boundary (`dkm_odvthk_pos`; see
[`theme_format.md` §2.4](theme_format.md#24-what-thick__l-means)); the depth-of-investigation from a
`doilower` column; MEP's acquisition type from a `datasubtype` column (1 if it
begins "wen", else 0). The two borehole-log themes read UTM coordinates from
differently-named columns than the geophysical themes. PACES supplies only depth and
fixes its reach at a constant 18 m (expressed through the mask, choice 7) rather
than reading a per-sounding value.

---

# Part C — the choices made at combination

Parts A and B configure one information source at a time. Two choices belong to
none of them, because they are about the model rather than about any source, and
they are made once, when the themes are combined.

## Choice 13 — How uncertain is the model where no data say anything?

**Question.** Away from every data source, how far could each layer boundary of
the model plausibly be from where the model puts it? This is the uncertainty of
the model itself before any data are considered: its background variance, or
prior.

**Parameter.** The required `prior` argument of `combine_variances` (and
`--prior DIR` / `--no-prior` on the command line). It takes a
`(ny, nx, n_layers)` variance grid, in one of two forms:

- a **model theme**,
  `model_theme(class_grid, terrain, layer_bottoms, class_fmin={...}, depth_ramp={...})`:
  a background variance per layer that grows with depth and can differ between
  parts of the model (quality classes). Both arguments are required; there are
  no built-in defaults. `class_fmin` maps each quality class to its surface
  value. `depth_ramp` says how that value grows with depth: a `break_depth`
  [m], a `shallow_gradient` above the break and a `deep_gradient` below it (a
  continuous two-segment line; equal gradients give a single straight line);
- at minimum, a **constant background variance per layer**,
  `constant_prior(variance_per_layer, shape)`: the same variance at every cell of
  a layer.

`prior=None` is accepted, but it has to be written out: it states that the model
has no background uncertainty you are willing to put a number on.
`combine_variances` then warns (`GeoSigmaWarning`) wherever a cell is informed by
no theme, because those cells keep a value derived from the no-information
sentinel (`100000`, or `100000 / N` once `N` sentinel themes are combined; see
*Two kinds of "no information"* under choice 7). That value is an artefact, not a
variance, and it ruins every colour scale and every downstream use.

**Reasoning for your setting.** Ask what you would say about a boundary's depth
in a corner of the model with no boreholes and no geophysics. You still know
something: the model exists, it was built from regional geology and
interpretation, and its deeper boundaries are less certain than its shallower
ones. That knowledge is the prior. Typical inputs to the decision:

- **Depth.** Uncertainty almost always grows with depth below terrain, which is
  why a model theme ramps the variance with depth rather than holding it
  constant.
- **Model quality.** If parts of the model were built more carefully, or from
  better regional data, give them a lower background variance (separate quality
  classes in `class_grid`).
- **Scale.** Express the answer as a standard deviation in metres first ("this
  boundary could be ±15 m off here"), then square it; a variance is hard to judge
  by eye.

A constant per layer is the minimal honest answer when you cannot justify more
structure:

```python
import numpy as np
from geosigma.themes import combine_variances, constant_prior

# Background standard deviation per layer boundary [m], shallow to deep.
background_std = np.array([5.0, 10.0, 20.0])
prior = constant_prior(background_std**2, shape=(ny, nx))

final_variance = combine_variances(theme_grids, prior=prior)
```

**Prior versus hard bound.** It is tempting to get the same effect by clipping:
`np.minimum(combined, cap)`. The two are not the same.

| | Prior (model theme or `constant_prior`) | Hard bound (clipping) |
|---|---|---|
| How it enters | One more term in the precision sum: `1 / (Σ 1/θ + 1/σ²_prior)` | Applied after combining: `min(combined, cap)` |
| Upper limit | Automatic: the result can never exceed the prior | Exactly `cap`, by construction |
| Where data exist | Refines them slightly, as one more independent piece of information | Leaves them untouched |
| Where data are weak | Blends smoothly from data-dominated to prior-dominated | Abrupt kink where the combined value crosses `cap` |
| What it claims | That the model itself is information, with a stated uncertainty | Nothing; it only hides large values |

The prior is the statistically consistent choice: it is the same precision
addition that combines the themes (see the design invariant in Part A), applied
to one more source, namely the model. Clipping adds no information, says nothing
about how certain the model actually is, and introduces a discontinuity the
kriging stage cannot account for. GeoSigma therefore offers the prior and not
the clip.

**Danish model, for illustration only [methods citation].** The values below are
**calibrated to the Danish national hydrostratigraphic model**. They are not
defaults and should not be copied to another model without your own
justification. The Danish model uses a model theme (`get_modeltheme.m` in the
reference implementation): each cell belongs to one of six model-quality classes,
each class sets a surface value `f_min` between 10 and 20 m, and the value grows
by 0.3 m per metre of depth down to 50 m and by 0.15 m per metre below; the
variance is `(0.5 · ramp)²`. These values are available as
`geosigma.themes.DANISH_CLASS_FMIN` (the class values) and
`geosigma.themes.DANISH_DEPTH_RAMP` (`break_depth` 50, `shallow_gradient` 0.3,
`deep_gradient` 0.15), but `model_theme` never uses them unless you pass them
yourself.
The model theme is always part of the Danish combination, so inside the
modelled area the final variance map is bounded by it.

The model theme is a floor on **certainty**: no cell is less certain than the
prior. It is not a floor on variance; that is choice 14.

## Choice 14 — The depth floor: how certain can a boundary be at its depth?

**Question.** However close the data, is there a smallest uncertainty a layer
boundary can have at a given depth? Choice 13 bounds the variance from above;
this choice bounds it from below.

**Parameter.** The required keyword `fraction` of
`minimum_map(terrain, layer_bottoms, fraction=...)`, applied with
`apply_floor(combined, min_map)`; on the command line, `--floor-fraction F` or
`--no-floor` (one of the two is required). The floor is
`(fraction · depth below terrain)²`: with `fraction=0.01`, no boundary has a
standard deviation below 1 % of its depth. `fraction=0` (or `--no-floor`) means
no floor. There is no default.

**Why a floor.** The floor models uncertainty that builds up with depth in
boreholes. A borehole that deviates from the vertical, and depths measured
along it, put a deep boundary pick less precisely in place than a shallow one.
At the terrain this uncertainty is zero, so the floor is zero there and grows
linearly with depth. The floor also keeps very certain data points from locking
the layer boundaries in the Gaussian simulation: a cell with a near-zero
variance would force every realization through the same depth.

**Where it applies.** The floor is meant for the borehole theme, but like the
reference implementation (`Main.m`) GeoSigma applies it to the combined
variance. In practice it only changes cells driven by boreholes: elsewhere the
combined variance is already above it. If your borehole depths are measured
precisely (for example surveyed, near-vertical holes), a smaller fraction, or no
floor, may be the honest choice.

```python
from geosigma.themes import apply_floor, minimum_map

final = apply_floor(combined, minimum_map(terrain, bottoms, fraction=0.01))
```

**Danish model, for illustration only.** The Danish national model uses
`fraction = 0.01` (`get_minimum_map.m`), available as
`geosigma.themes.DANISH_VARIANCE_FLOOR_FRACTION`. It is not a default and is
used only if you pass it.

---

# Part D — boreholes

A borehole informs a layer boundary where it reaches it, and how much it is
trusted depends on how well it is described. That makes the borehole theme
different enough from the geophysical themes to have its own builder,
`geosigma.themes.build_well_theme` (MATLAB `get_well_theme.m`):

- each cell sums the certainty of up to three nearest boreholes inside the
  search window (`n_nearest = 3`, `search_radius = 6` cells), instead of using
  the single nearest location;
- the decay is a plain Gaussian, `sill · exp(-3 d² / range²)`, with no plateau;
- the range comes from the complexity class **at the borehole**, not at the
  cell;
- each layer has its own borehole list (the boreholes that were interpreted at,
  or reach, that boundary), and there are two lists per layer: interpreted
  ("snapped") boreholes and other database boreholes (in Denmark, Jupiter). The
  layer's variance is `1 / (snapped precision + database precision)`.

The per-layer lists are passed as `WellSet` objects. The choice that needs care
is the quality rating.

## The quality rating: 1 = best

**Convention.** Every borehole carries an integer quality class `q`, from
**1 = best (most reliable)** to **n = worst**, where `n` is the length of the
tables below. The base variance of a borehole at depth `z` below terrain is

```
var0 = K[q]² + (gradient[q] · z)²        sill = 1 / var0
```

with `K` (a depth-independent floor, in metres) and `gradient` (how fast the
uncertainty grows with depth) given per quality class, in the same order: index
0 is quality 1, the last index is the worst quality. The tables must therefore
**grow** from first to last entry, so that a worse borehole gets a larger
variance and counts for less. GeoSigma has no built-in tables; you pass them on
each `WellSet`. The same convention applies to the quality stamped into the
zero-thickness tie grid by `corr_map`.

**Reasoning for your setting.** Decide what separates a good borehole from a
poor one in your data: how the lithology was described (by a geologist, from
cuttings, from a driller's log), when it was drilled, whether it has been
checked against geophysics. Rank those into classes, best first, and give each
class a floor `K` and a gradient that reflect how far a boundary pick from such a
borehole could plausibly be off. Interpreted boreholes that the modeller has
already tied the surfaces to deserve smaller values than raw database boreholes.

**Danish tables, for illustration only [methods citation].** The Danish
national model uses four classes and different tables for the two borehole
lists (`get_well_theme.m`, values of 27 June 2023). They are calibrated to that
model and are not defaults:

| | Quality 1 (best) | 2 | 3 | 4 (worst) |
|---|---|---|---|---|
| Interpreted (snapped): `K` [m] | 0.15 | 1.0 | 2.0 | 2.5 |
| Interpreted (snapped): `gradient` | 0.010 | 0.015 | 0.035 | 0.050 |
| Jupiter: `K` [m] | 0.4 | 1.5 | 2.5 | 3.0 |
| Jupiter: `gradient` | 0.0125 | 0.0175 | 0.0375 | 0.0525 |

(The MATLAB source writes the gradients as `0.5 * [0.02 0.03 0.07 0.1]` and
`0.5 * [0.025 0.035 0.075 0.105]`.) The range table by complexity class is
`(100, 500, 400, 250, 100)` m for class 0 (unknown) to 4 (most complex), the
default `comp2range` of `build_well_theme`. If the rule differs with depth, pass
`range_model` instead: a list of `RangeGroup`s, one table per group of layers,
as for the geophysical themes. The Danish rule is
`danish_well_range_model(n_prereq)`: the graded table above for the Quaternary
layers and a flat 500 m for the pre-Quaternary layers. (MATLAB gets the same
500 m by giving the well theme an all-ones complexity map for those layers;
GeoSigma states it as a range table, so each well keeps its real class.)

> **Check the direction of your source's rating before you use it.** The
> builder only indexes the tables; it cannot tell a reversed scale from a
> correct one, and a reversed scale gives plausible-looking maps in which the
> best-described boreholes count least. Some sources rate boreholes the other
> way round (high = good). In the Danish national input data from 2022/23 the
> ratings were swapped: a sign error (a reversed comparison) in a
> data-preparation script that runs before GeoSigma turned good into bad and
> bad into good. The script has since been corrected. Neither the MATLAB code
> nor GeoSigma was at fault; the inputs were reversed. Before building the `WellSet`s,
> confirm on a few boreholes you know that the ones you trust most carry the
> lowest numbers, and convert the rating if they do not.

---

# A complete worked example

To show the whole path start to finish, here is a **fictional, non-Danish** theme:
`refraction_bedrock`, a seismic-refraction survey that picks the depth to bedrock in
an alluvial basin. Each sounding reports an interpreted bedrock depth and a
`spread_reach` — the maximum depth the spread length can resolve, its
depth-of-investigation analogue. Bedrock is a single deepening surface, so we treat
every modelled layer the same and use no complexity grid.

We make each of the fourteen choices explicitly.

```python
import numpy as np
from geosigma.themes import (
    ThemeData,
    ThemeSpec,
    RangeGroup,
    register_certainty_function,
    build_theme,
)

# --- Choice 4: certainty kernel -------------------------------------------
# Refraction certainty is high near a shot and falls off smoothly; we register
# a simple Gaussian-from-the-edge kernel under a NAME_MONYYYY name.
def acme_refraction_jan2026(dist, range_, width, sill):
    inside = dist <= width
    return inside * sill * np.exp(-3.0 * (dist - width) ** 2 / range_**2)

register_certainty_function("ACME_refraction_jan2026", acme_refraction_jan2026)

# --- Choices 5, 6, 7 as closures on the attributes (each point's own) ------
def var0(attrs):                       # Choice 6: uncertainty grows with depth
    depth = attrs["depth"]
    v = (0.5 * np.maximum(2.0, 0.20 * depth)) ** 2
    v[depth < 3.0] = 100000.0          # Choice 7 (shallow floor): blind zone < 3 m
    return v

def width(attrs):                      # Choice 5: constant 60 m plateau
    return np.full_like(attrs["depth"], 60.0)

def reach_mask(attrs):                 # Choice 7 (deep reach): below the spread DOI
    return attrs["spread_reach"] < attrs["depth"]

spec = ThemeSpec(
    name="refraction_bedrock",
    search_radius=3,                   # Choice 1: 3-cell support
    range_model=[                      # Choice 3: one regime, uniform 700 m range
        RangeGroup(layers="all", range_by_complexity=[0.0, 700.0]),
    ],                                 #   (index 0 unused; class 1 = 700 m)
    cert_fun_name="ACME_refraction_jan2026",   # Choice 4
    attributes=("depth", "spread_reach"),
    reducers={},                       # Choice 2: selection="min_variance"
                                       #   (the default) uses no reducers
    var0_fn=var0,                      # Choice 6
    kernel_fn=width,                   # Choice 5
    mask_fn=reach_mask,                # Choice 7 (deep reach)
    active_layers=None,                # Choice 8: informs every layer
)
```

## The data and the working grid

The spec is only half of the call. `build_theme` also needs a **`ThemeData`** —
the point cloud and its per-point attributes — plus the two 1-D **ascending**
coordinate axes of the working grid (`grid_x` east, `grid_y` north) and the
modelled-layer count.

In production you do not build `ThemeData` by hand: the adapter writes the
three-file bundle specified in [`theme_format.md`](theme_format.md) and the
loader returns the object, together with the layer count and provenance the
manifest records.

```python
from geosigma.themes import load_theme_data

loaded = load_theme_data("refraction_bedrock/manifest.yaml")
data, n_layers = loaded.data, loaded.n_layers
```

To keep this example runnable with no files on disk, we instead construct the
equivalent `ThemeData` inline — twelve synthetic soundings on a 1 km × 750 m grid
of 25 m cells, with three bedrock-ward boundaries:

```python
n_layers = 3
grid_x = np.arange(0.0, 1000.0, 25.0)   # 40 columns, 25 m cells, ascending east
grid_y = np.arange(0.0, 750.0, 25.0)    # 30 rows, ascending north

rng = np.random.default_rng(0)
n_points = 12
xs = rng.uniform(100.0, 900.0, n_points)
ys = rng.uniform(100.0, 650.0, n_points)

# Choice 12 (column mapping) lands here: each attribute the spec declares must
# be present, under the name the spec uses.
#
# "depth" is per-point AND per-layer, so it is (n_points, n_layers): three
# boundaries at roughly 20 / 45 / 80 m with sounding-to-sounding scatter.
depth = np.array([20.0, 45.0, 80.0]) + rng.normal(0.0, 4.0, (n_points, n_layers))

# "spread_reach" is a property of the sounding, not of the layer, so a 1-D
# (n_points,) array suffices — the engine broadcasts it across layers.
spread_reach = rng.uniform(60.0, 140.0, n_points)

data = ThemeData(
    xs=xs,
    ys=ys,
    attributes={"depth": depth, "spread_reach": spread_reach},
    complexity=None,          # choice 3: no complexity grid -> uniform class 1
)
```

With `complexity=None` (equivalently `complexity: none` in a manifest — choice
3's "no complexity grid"), the theme is built by handing the spec the data and
the working grid:

```python
grid = build_theme(data, spec, grid_x, grid_y, n_layers)
```

The result is a `(ny, nx, n_layers)` variance grid — here `(30, 40, 3)`. With
this seed it comes out as 557 cells carrying an interpretable variance (roughly
2–78 m², growing with depth as choice 6 dictates), 2588 cells at the
`NODATA_VARIANCE` sentinel — 2454 with no sounding in the search window, 134
beyond `spread_reach` — and 455 cells at `inf`, the ring of cells that have a
sounding in the window but lie outside its 60 m plateau. Twelve soundings over
1200 cells is sparse, so a grid dominated by those two is exactly what the spec
describes; see *Two kinds of "no information"* under choice 7.

With real data the synthetic block above is replaced by the bundle, and the
**preparation-layer choices (9–12)** are made in the adapter that writes it —
the three-file format specified in [`theme_format.md`](theme_format.md):

- **Choice 9 (attribute gaps).** `spread_reach` is measured for every sounding, so
  nothing needs filling. Were some missing and estimable from a known signal-limiting
  horizon, we would call `resolve_doi` in the adapter; a blanket constant fill
  would instead go in the spec's `post_reduce_fn` with `missing_doi="fill"`.
  Note that the `missing_doi` rule applies to the attribute named `doi`: a
  `NaN` in `spread_reach` makes the depth criterion false, so the sounding
  would count as reaching every boundary. Call the reach attribute `doi` to
  have such soundings left out (and reported) automatically.
- **Choice 10 (currency).** Keep soundings whose `campaign_year` does not exceed the
  model year.
- **Choice 11 (dedup).** Where re-shot lines coincide, keep the last occurrence at
  each `(x, y)`.
- **Choice 12 (column mapping).** Map the survey's `easting`/`northing` to the
  coordinate columns, its per-layer `bedrock_depth_*` picks to the `depth` block,
  and its `max_resolved_depth` to `spread_reach`; no fixed overrides.

That is a complete theme: eight spec choices in Python, four preparation choices in
the adapter, and a variance map out of `build_theme`.

The last choice is made when combining. Here the refraction survey is the only
theme, and the basin model's own uncertainty (**choice 13**) is stated as a
constant background standard deviation per boundary: 8, 15 and 25 m, deepening
with the boundaries.

```python
from geosigma.themes import combine_variances, constant_prior

prior = constant_prior(np.array([8.0, 15.0, 25.0]) ** 2, shape=grid.shape[:2])
final = combine_variances([grid], prior=prior)
```

The basin example has no terrain or layer surfaces, so it skips the depth floor
(**choice 14**). That is a choice too: refraction picks carry no borehole
deviation, and the stated uncertainties are left as they are. With surfaces, the
floor would be `apply_floor(final, minimum_map(terrain, bottoms, fraction=...))`.

Every cell of `final` now carries a finite variance no larger than the prior:
close to the refraction picks it is set by the survey, and far from them it
relaxes to the basin model's own uncertainty. There is no weighting anywhere,
because each theme's honesty about its own uncertainty, and the model's honesty
about its own, is what the combination needs (see the design invariant in
Part A).
