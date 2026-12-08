# Changelog

All notable changes to GeoSigma are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and the project aims to follow [Semantic Versioning](https://semver.org/).
GeoSigma has not had a release yet; everything below is unreleased work toward
v0.1.0 (the variance-map tool) and the v1.0.0 simulation previews.

## [Unreleased]

> **Results with the Danish specs deliberately differ from MATLAB.** The
> built-in Danish specs follow the published method and correct known errors in
> the MATLAB reference, so their variance maps are not identical to the MATLAB
> output. Every difference, with its effect on Jutland, is listed in
> [`docs/deviations_from_matlab.md`](docs/deviations_from_matlab.md). The
> validation against MATLAB still matches bit for bit, because it switches back
> to the MATLAB forms: `selection="nearest"`, the legacy kernels with
> `allow_legacy_cert_fun=True`, and the MATLAB masks and `var0`.

### Breaking changes

- **`combine_variances` requires `prior`.** Pass the model's background
  variance as a grid (a model theme, or `constant_prior(...)`), or write
  `prior=None` to combine the themes alone; `prior=None` warns where cells are
  informed by no theme.
- **`model_theme` requires `class_fmin` and `depth_ramp`.** There are no
  built-in defaults. The Danish values are available as the examples
  `DANISH_CLASS_FMIN` and `DANISH_DEPTH_RAMP`, used only when passed.
- **Borehole quality outside `1..n` raises `ValueError`.** `build_well_theme`
  checks that every quality is a finite integer from 1 (best) to the length of
  the quality tables; 0, NaN, negative, non-integer and too-large values used
  to index the tables silently.
- **A complexity map given by path needs `{path, order[, n_classes]}`.** A
  manifest's complexity grid must state its class order
  (`higher_is_more_complex` or `lower_is_more_complex`, the latter with
  `n_classes`); a bare path or a missing order raises.
- **`ILM_sep2023` and `RBM_oct2023` need the legacy flag.** They raise unless
  the spec sets `allow_legacy_cert_fun=True` (`allow_legacy_cert_fun: true` in
  YAML). `ILM_sep2023` has a sign error and `RBM_oct2023` jumps at the plateau
  edge. The Danish specs that used `ILM_sep2023` now use
  `kernel_with_point_tail`.
- **Borehole-log specs (GAMMALOG, RESLOG) use `doi` and plateau 0.** The
  log's reach is the per-point `doi`, and boundaries deeper than it are masked
  (`depth > doi`). A log is a point measurement, so its plateau half-width is 0,
  and it uses the geophysical two-regime range model.
- **Data points without `doi` are omitted (`missing_doi`).** For a spec that
  masks with `doi`, points that lack it are left out with a warning
  (`missing_doi="omit"`, the default), or stop the run (`"raise"`). If more
  than `max_missing_doi_fraction` (default 0.5) of the points lack `doi`, or
  the column is absent or empty, the run stops with a `ValueError`. GeoSigma
  never makes up a `doi`; only the Danish PACEP and MEP specs fill it
  (`"fill"`), and they say so.
- **`selection="min_variance"` is the default.** Each cell takes, per layer,
  the lowest variance among the points in its window that reach the layer,
  as in Madsen et al. (2026), Appendix A, Eq. 13. The MATLAB behaviour (the
  nearest point once for all layers, then the mask) is `selection="nearest"`.
  Tie reducers are used only by `"nearest"`.
- **Shallow boundaries are expressed in the mask, not as a placeholder
  `var0`.** The Danish SkyTEM, fewTEM, manyTEM, tTEM, GAMMALOG and RESLOG specs
  used to give boundaries above a fixed depth a `var0` of 10000 or 100000;
  that depth criterion is now part of the mask, so those cells carry no
  information from the theme.
- **YAML: `combine: nearest` is now `points_per_cell: 1`.** The old spelling
  still loads, with a warning.
- **`minimum_map` requires `fraction`.** The depth floor is
  `(fraction · depth below terrain)²`; the Danish value is the example
  `DANISH_VARIANCE_FLOOR_FRACTION` (0.01). The CLI's `combine` command
  requires `--floor-fraction F` or `--no-floor`.
- **INPOX follows the published transfer function.** `ext_vals` keys are
  renamed to the paper's symbols (`P0`, `L0`, `A`, `B`, `C`, `D`, `E`, `g`),
  `draw_points_inpox` returns one value unless `return_details=True`, and
  `visualize_transfer_function` no longer takes `dx`/`dy`.
- **Theme grid axes must be ascending.** `build_theme`, `build_well_theme`
  and `corr_map` raise on descending `grid_x`/`grid_y`.

### Added

- The variance-map tool (`geosigma.themes`): spec-driven theme engine,
  built-in Danish specs, YAML specs (`spec_io`), the three-file ThemeData
  format with manifests (`data_io`), parallel-precision combine, model theme,
  depth floor, GeoTIFF export, and the `python -m geosigma.themes combine`
  CLI.
- `constant_prior`, the minimal background variance per layer.
- `write_display_stack`: a GIS-ready `std_NN.tif` next to each
  `variance_NN.tif`, with no-information cells as no-data.
- `kernel_with_point_tail`, the recommended certainty function.
- `ThemeSpec.selection`, `ThemeSpec.missing_doi` and
  `ThemeSpec.max_missing_doi_fraction`, also settable in YAML and, for a
  built-in spec, in a manifest's `spec_options`.
- `ChoiceWarning`, a `GeoSigmaWarning` subclass sent when a spec or helper
  makes a choice the data do not (a filled or ignored `doi`, `resolve_doi`
  estimates), so it can be silenced on its own.
- Warnings for `thick <= 0`, `var0 <= 0` and `doi <= 0`, and for borehole
  quality tables that decrease from one class to the next.
- Per-layer range tables for the well theme (`range_model`,
  `danish_well_range_model`).
- `read_complexity_grid` and `orient_complexity` for complexity maps in either
  class order.
- The grid-metadata contract and loaders for GeoTIFF, ESRI ASCII and Surfer 7
  (`utils`), and `RegionConfig` for a model's layers and files.
- v1.0.0 previews in `examples/preview/`: range/sill estimation, SOM
  clustering, local kriging, realizations and layer stacking.
- A fully synthetic `examples/demo_variance_map.py`, and the Bjerringbro
  example with real Danish data (on its own branch).

### Changed

- License: ISC, with the MIT notice for the parts translated from mGstat in
  `THIRD_PARTY_NOTICES.md`.
- The model theme is described as a certainty floor (the prior): the combined
  variance can never exceed it.
- The core primitives moved to `geosigma.core` and are re-exported from
  `geosigma`.

### Fixed

- Gaussian variogram: the factor 3 of the practical range was missing, which
  inflated the correlation length by about 1.7.
- Kriging noise covariance: unit sill, as in MATLAB, instead of applying the
  cluster variance twice.
- Themes: NaN no longer overrides information from other themes (`np.fmax`,
  as MATLAB's `max`).
- Borehole logs: the depth mask now fires; in MATLAB it never did, so logs
  informed every boundary at full certainty.
- `ReadSurfer7`: non-square grids are no longer scrambled.
