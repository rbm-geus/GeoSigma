# -*- coding: utf-8 -*-
#
# GeoSigma — original work.
# Author:     Rasmus Bødker Madsen (rbm@geus.dk)
# Co-authors: Frederik Falk; Claude (Anthropic)
"""Demo: build per-layer variance maps end to end (the v0.1.0 tool).

Runs the standalone variance-map tool (``geosigma.themes``) from start to
finish on a small synthetic example, without any kriging:

1. Generate a **synthetic** hydrostratigraphic model: a terrain surface and
   ten layer bottoms on a 10 x 10 km grid.
2. Generate **synthetic** information sources on that grid:

   * ``droneTEM`` -- dense, shallow, airborne-style flight lines over the
     northern part of the area, using ``theme_specs/dronetem.spec.yaml``;
   * ``boreholes`` -- a few sparse, deep point sources over the whole area,
     using a spec defined inline below.

3. Build one variance theme per source, add the **model theme**, combine all
   of them as parallel precisions, and floor the result with the
   depth-dependent minimum map.
4. Write the combined variance stack as per-layer GeoTIFFs: the handoff files
   the kriging pipeline will consume (``variance_NN.tif``) and a GIS-ready
   standard-deviation copy (``std_NN.tif``, in metres). Then plot it.

The model theme is the **background variance**: the prior uncertainty of the
hydrostratigraphic model itself, at every cell, before any data are considered.
It is a fixed part of the method, not an optional extra. Because it enters the
combine like any other theme, the combined variance can never exceed it, so
cells that no data source reaches get the model's own uncertainty instead of
the no-information sentinel. Without it, those cells keep the sentinel
(``100000``, or ``100000 / N`` once ``N`` sentinel themes are combined). The
demo splits the area into two model-quality classes (west poorer, east
better). The model theme is passed to ``combine_variances`` as its required
``prior`` (choice 13 in ``docs/bring_your_own_data.md``).

Everything here is made up to show the workflow: the model, the data points
(their depths are read off the synthetic surfaces), the specs and the
model-theme values. droneTEM's ``thick`` is the thickness of the layer of a
synthetic inversion model that holds each boundary (see
``inversion_layer_thickness``). For the reasoning behind real specs, see
``docs/bring_your_own_data.md``.

Output goes to ``examples/output/demo_variance_map/`` (git-ignored).
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import gaussian_filter

from geosigma.themes import (
    NODATA_VARIANCE,
    ThemeData,
    apply_floor,
    build_theme,
    combine_variances,
    informed_mask,
    load_spec,
    load_spec_yaml,
    minimum_map,
    model_theme,
    write_display_stack,
    write_variance_stack,
)
from utils import grid_coordinates_from_esri_meta, make_grid_meta

HERE = Path(__file__).resolve().parent
DRONETEM_SPEC = HERE / "theme_specs" / "dronetem.spec.yaml"
OUT_DIR = HERE / "output" / "demo_variance_map"

rng = np.random.default_rng(42)


# ============================================================
# 1. A SYNTHETIC hydrostratigraphic model
# ============================================================
# 100 x 100 cells of 100 m (10 x 10 km). The theme engine works on ascending
# coordinate axes, so row 0 is the SOUTH edge; the GeoTIFFs are flipped to
# north-up when written.
meta = make_grid_meta(
    ncols=100,
    nrows=100,
    dx=100.0,
    xllcorner=500000.0,
    yllcorner=6200000.0,
    crs="EPSG:25832",
)
grid_x, grid_y, _, _ = grid_coordinates_from_esri_meta(meta)


def smooth_field(sigma_cells):
    """A smooth random field on the grid, scaled to [0, 1]."""
    f = gaussian_filter(rng.normal(size=(grid_y.size, grid_x.size)), sigma_cells)
    return (f - f.min()) / (f.max() - f.min())


# Terrain: hills cut by an east-west valley, scaled to 10-80 m.
yy = grid_y[:, None] - grid_y.mean()
terrain = smooth_field(6) - 0.4 * np.exp(-((yy / 700.0) ** 2))
terrain = 10.0 + 70.0 * (terrain - terrain.min()) / (terrain.max() - terrain.min())

# Ten layers below terrain: thin near the top, thicker with depth, each
# thickness varying smoothly between 0.4x and 1.6x its typical value.
TYPICAL_THICKNESS = [4, 6, 8, 10, 12, 15, 20, 30, 50, 120]  # m
thickness = np.stack(
    [t * (0.4 + 1.2 * smooth_field(8)) for t in TYPICAL_THICKNESS], axis=-1
)
cum_thickness = np.cumsum(thickness, axis=-1)

# Shallow boundaries drape the terrain; deeper ones follow a smooth regional
# surface instead, as real geological boundaries do. Each boundary blends the
# two with a weight that fades with its typical depth. Because the variances
# depend on depth below terrain, this is what lets hills and the valley show
# through in the deeper layers.
regional = gaussian_filter(terrain, 20, mode="nearest")
DRAPE_DEPTH = 20.0  # m; e-folding depth of the terrain imprint on boundaries
# Weight 1 for the top boundary (it drapes the terrain exactly), fading below.
typical_depth = np.cumsum(TYPICAL_THICKNESS)
drape = np.exp(-(typical_depth - typical_depth[0]) / DRAPE_DEPTH)
bottom_stack = drape * (terrain[:, :, None] - cum_thickness) + (1.0 - drape) * (
    regional[:, :, None] - cum_thickness
)
# Keep every boundary below terrain and below the one above it.
MIN_THICKNESS = 1.0  # m
bottom_stack[:, :, 0] = np.minimum(bottom_stack[:, :, 0], terrain - MIN_THICKNESS)
for k in range(1, bottom_stack.shape[2]):
    bottom_stack[:, :, k] = np.minimum(
        bottom_stack[:, :, k], bottom_stack[:, :, k - 1] - MIN_THICKNESS
    )
n_layers = bottom_stack.shape[2]

# Per-cell boundary depth below terrain, per layer.
depth_grid = terrain[:, :, None] - bottom_stack

# A synthetic 1D inversion model shared by every droneTEM sounding: 30 layers
# whose thickness grows geometrically with depth (2 m at the top, x1.1 per
# layer, ~330 m in total), as in a smooth TEM inversion. For the TEM family,
# ``thick__L*`` is the thickness of the INVERSION layer that holds the
# interpreted boundary, not the thickness of a hydrostratigraphic layer, so it
# is always > 0 and grows with depth.
INVERSION_INTERFACES = np.concatenate([[0.0], np.cumsum(2.0 * 1.1 ** np.arange(30))])


def inversion_layer_thickness(depth):
    """Thickness of the inversion layer that holds ``depth`` (m below terrain).

    Below the deepest interface the boundary lies in the half-space, which has
    no thickness: NaN, as in the ThemeData format.
    """
    depth = np.asarray(depth, dtype=float)
    thickness = np.diff(INVERSION_INTERFACES)
    k = np.searchsorted(INVERSION_INTERFACES, np.maximum(depth, 0.0), side="right") - 1
    inside = k < thickness.size
    return np.where(inside, thickness[np.minimum(k, thickness.size - 1)], np.nan)


print("Model: synthetic")
print(
    f"Grid: {terrain.shape[0]} x {terrain.shape[1]} cells @ {meta['dx']:.0f} m, "
    f"{n_layers} modelled layer boundaries"
)


def sample_at(xs, ys, grid):
    """Read a (ny, nx, n_layers) grid at the cells containing points (xs, ys)."""
    ix = np.clip(((xs - grid_x[0]) / meta["dx"] + 0.5).astype(int), 0, grid_x.size - 1)
    iy = np.clip(((ys - grid_y[0]) / meta["dy"] + 0.5).astype(int), 0, grid_y.size - 1)
    return grid[iy, ix]


# ============================================================
# 2. SYNTHETIC information sources
# ============================================================
x_min, x_max = grid_x[0], grid_x[-1]
y_min, y_max = grid_y[0], grid_y[-1]

# --- droneTEM: east-west flight lines every 100 m over the northern 60 % ---
# The spec's certainty kernel is zero beyond ~60 m, so lines must be dense.
line_ys = np.arange(y_min + 0.4 * (y_max - y_min), y_max, 100.0)
along = np.arange(x_min, x_max, 25.0)
drone_x = np.tile(along, line_ys.size) + rng.normal(0, 5, along.size * line_ys.size)
drone_y = np.repeat(line_ys, along.size) + rng.normal(0, 15, along.size * line_ys.size)
drone = ThemeData(
    xs=drone_x,
    ys=drone_y,
    attributes={
        "depth": sample_at(drone_x, drone_y, depth_grid),
        "thick": inversion_layer_thickness(sample_at(drone_x, drone_y, depth_grid)),
        # Depth of investigation per sounding (m below terrain).
        "doi": rng.uniform(60.0, 120.0, drone_x.size),
    },
)

# --- boreholes: 40 sparse points over the whole area ---
n_bh = 40
bh_x = rng.uniform(x_min, x_max, n_bh)
bh_y = rng.uniform(y_min, y_max, n_bh)
boreholes = ThemeData(
    xs=bh_x,
    ys=bh_y,
    attributes={
        "depth": sample_at(bh_x, bh_y, depth_grid),
        # For a borehole the "depth of investigation" is its total depth.
        "doi": rng.uniform(30.0, 250.0, n_bh),
    },
)

# Illustrative borehole spec, written inline in the same schema as the YAML
# files in theme_specs/. Not a calibrated uncertainty model.
borehole_spec = load_spec(
    {
        "name": "boreholes",
        "search_radius": 15,
        # Flat certainty plateau within `kernel` metres of a borehole, then a
        # Gaussian decay over `range` — so a borehole informs its whole window.
        "cert_fun": "FRAFA_apr2023",
        "attributes": ["depth", "doi"],
        "range_model": [{"layers": "all", "range_by_complexity": [400] * 5}],
        "var0": "(0.5 * maximum(1, 0.02 * depth))**2",
        "kernel": "50",
        "mask": "doi < depth",
    }
)
drone_spec = load_spec_yaml(DRONETEM_SPEC)

print(f"Synthetic sources: {drone_x.size} droneTEM soundings, {n_bh} boreholes")


# ============================================================
# 3. Build themes, add the model theme, combine, floor
# ============================================================
themes = {
    "droneTEM": build_theme(drone, drone_spec, grid_x, grid_y, n_layers),
    "boreholes": build_theme(boreholes, borehole_spec, grid_x, grid_y, n_layers),
}

# Model theme = background variance (the prior for the model's quality). Two
# quality classes here, split west/east, so the background visibly differs; a
# real model would map its own quality classes.
model_class = np.where(grid_x[None, :] < 0.5 * (x_min + x_max), 0, 1)
model_class = np.broadcast_to(model_class, terrain.shape)
# The class values and the depth ramp must be chosen explicitly; there are no
# defaults. Illustrative values: std = 0.5 * (f_min + gradient * depth), so the
# background std at the surface is 4 m in the west and 1.5 m in the east, and
# grows with depth (0.3 m per m down to 50 m, 0.15 m per m below).
themes["model"] = model_theme(
    model_class,
    terrain,
    bottom_stack,
    class_fmin={0: 8.0, 1: 3.0},
    depth_ramp={"break_depth": 50.0, "shallow_gradient": 0.3, "deep_gradient": 0.15},
)

data_themes = [themes["droneTEM"], themes["boreholes"]]
# `prior` is required: the model theme is the background the data refine.
combined = combine_variances(data_themes, prior=themes["model"])
# The depth floor is a choice too: here no boundary std is below 1 % of its
# depth below terrain (the Danish model's value, used for illustration).
final = apply_floor(combined, minimum_map(terrain, bottom_stack, fraction=0.01))

for name, grid in themes.items():
    informed = np.mean(grid < NODATA_VARIANCE, axis=(0, 1))
    print(
        f"  {name:10s} informed fraction per layer: "
        + " ".join(f"{f:.2f}" for f in informed)
    )


# ============================================================
# 4. Write the handoff format and plot
# ============================================================
# Flip back to north-up for the GeoTIFFs.
# Remove grids from earlier runs first, so a run with fewer layers leaves no
# stale variance_NN.tif / std_NN.tif behind.
for stale in [*OUT_DIR.glob("variance_*.tif"), *OUT_DIR.glob("std_*.tif")]:
    stale.unlink()
paths = write_variance_stack(np.flip(final, axis=0), meta, OUT_DIR)
write_display_stack(
    np.flip(final, axis=0),
    meta,
    OUT_DIR,
    informed=np.flip(informed_mask(data_themes + [themes["model"]]), axis=0),
)
print(f"Wrote {len(paths)} layers to {OUT_DIR}:")
print("  variance_NN.tif  handoff format for kriging (variance, sentinel kept)")
print("  std_NN.tif       for GIS viewing (standard deviation in m, -9999 = no data)")
print(
    "Combined variance never exceeds the model theme: "
    f"{bool(np.all(combined <= themes['model'] * (1 + 1e-12)))}"
)

extent = [x_min, x_max, y_min, y_max]

# log10(variance) on one shared scale; cells without information are grey.
cmap = plt.get_cmap("viridis").copy()
cmap.set_bad("lightgrey")
log_kw = dict(origin="lower", extent=extent, cmap=cmap, vmin=-1, vmax=3.5)


def no_info_masked(grid):
    """log10 of a theme grid, masking the sentinel and +inf (no information)."""
    return np.ma.masked_where(
        ~np.isfinite(grid) | (grid >= NODATA_VARIANCE), np.log10(grid)
    )


fig, axs = plt.subplots(2, 5, figsize=(21, 8.5))

ax = axs[0, 0]
# Grey terrain so the coloured data locations stand out.
im = ax.imshow(terrain, origin="lower", extent=extent, cmap="Greys_r")
TEM_STYLE = dict(ls="", marker=".", color="#0072B2", mew=0)
BH_STYLE = dict(ls="", marker="^", color="#E69F00", mec="k", mew=0.6, ms=6)
ax.plot(drone_x, drone_y, ms=0.8, **TEM_STYLE)
ax.plot(bh_x, bh_y, **BH_STYLE)
ax.set_xlim(extent[0], extent[1])
ax.set_ylim(extent[2], extent[3])
ax.set_title("Terrain + data locations", fontsize=10)
ax.legend(
    handles=[
        plt.Line2D([], [], ms=6, label="droneTEM soundings", **TEM_STYLE),
        plt.Line2D([], [], label="boreholes", **BH_STYLE),
    ],
    loc="lower right",
    fontsize=8,
    framealpha=0.9,
)
fig.colorbar(im, ax=ax, label="Elevation [m]")

panels = [
    (axs[0, 1], themes["droneTEM"][:, :, 0], "droneTEM theme, layer 1"),
    (axs[0, 2], themes["boreholes"][:, :, 0], "Borehole theme, layer 1"),
    (axs[0, 3], themes["model"][:, :, 0], "Model theme (prior), layer 1"),
    (axs[1, 0], final[:, :, 0], "Combined + floor, layer 1"),
    (axs[1, 1], final[:, :, 3], "Combined + floor, layer 4"),
    (axs[1, 2], final[:, :, 7], "Combined + floor, layer 8"),
    (axs[1, 3], final[:, :, n_layers - 1], f"Combined + floor, layer {n_layers}"),
]
STD_CONTOURS = [5.0]  # m
for ax, grid, title in panels:
    im = ax.imshow(no_info_masked(grid), **log_kw)
    ax.set_title(title, fontsize=10)
    fig.colorbar(im, ax=ax, label="log10 variance [m²]")
    if title.startswith("Combined"):
        # The 5 m standard-deviation contour on the combined map.
        ax.contour(
            grid_x,
            grid_y,
            np.sqrt(grid),
            levels=STD_CONTOURS,
            colors="w",
            linewidths=0.8,
        )

ax = axs[0, 4]
layers = np.arange(1, n_layers + 1)
ax.plot(layers, np.median(themes["model"], axis=(0, 1)), "s--", label="model theme")
ax.plot(layers, np.median(final, axis=(0, 1)), "o-", label="combined + floor")
ax.set_yscale("log")
ax.set_xlabel("Layer")
ax.set_ylabel("Median variance [m²]")
ax.set_title("Median variance per layer", fontsize=10)
ax.legend(fontsize=8)

ax = axs[1, 4]
ax.axis("off")
ax.text(
    0,
    0.5,
    "Grey = no information from that source.\n\n"
    "White contour on the combined maps:\n"
    "std = 5 m.\n\n"
    "The model theme bounds the combined\n"
    "variance, so every cell of the final\n"
    "map carries a finite uncertainty.\n\n"
    "Exported per layer:\n"
    "  variance_NN.tif  (handoff to kriging)\n"
    "  std_NN.tif       (std in m, for GIS)",
    fontsize=10,
    va="center",
)

for ax in [a for a in axs.ravel() if a not in (axs[0, 4], axs[1, 4])]:
    ax.set_xticks([])
    ax.set_yticks([])

fig.suptitle(
    "GeoSigma v0.1.0 variance maps — a synthetic example "
    "(illustrative values, not a calibrated uncertainty model)"
)
plt.tight_layout()
plt.show()
