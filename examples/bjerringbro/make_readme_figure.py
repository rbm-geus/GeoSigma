"""Draw the compact README figure for the Bjerringbro example.

Run ``python geosigma_dk_workflow.py`` first: this script reads the std grids
it writes to ``output/variance_maps/``. The figure is saved to
``docs/images/bjerringbro_variance_map.png`` in the repository root.

Left panel: terrain with the data locations (SkyTEM, ground TEM, PACES,
boreholes). Other panels: the combined standard deviation for three layer
boundaries on one shared colour scale.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import rasterio  # noqa: E402

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
STD_DIR = HERE / "output" / "variance_maps"
TERRAIN = REPO / "examples" / "data" / "Jutland_hydrostrat_model" / "top_surface.tif"
OUT_PNG = REPO / "docs" / "images" / "bjerringbro_variance_map.png"

#: (1-based layer number, panel title): a Quaternary boundary, the base of the
#: Quaternary and a deep pre-Quaternary boundary (see data/FohmLayers.csv).
LAYERS = [
    (4, "layer 4, Quaternary clay"),
    (10, "layer 10, base of the Quaternary"),
    (13, "layer 13, Palaeogene clay"),
]
STD_VMAX = 35.0  # m, shared by the std panels (as in the QA figure)


def read_grid(path):
    """Return (array with no-data as NaN, imshow extent) of a north-up raster."""
    with rasterio.open(path) as src:
        z = src.read(1).astype(float)
        if src.nodata is not None:
            z[z == src.nodata] = np.nan
        b = src.bounds
    return z, [b.left, b.right, b.bottom, b.top]


def main():
    if not (STD_DIR / "std_01.tif").exists():
        raise SystemExit(f"{STD_DIR} has no std grids; run geosigma_dk_workflow.py")

    terrain, ext = read_grid(TERRAIN)
    std = {n: read_grid(STD_DIR / f"std_{n:02d}.tif")[0] for n, _ in LAYERS}

    geo = HERE / "geofysik"
    skytem = pd.read_csv(geo / "skytem" / "skytem_points.csv", usecols=["x", "y"])
    tem = pd.read_csv(geo / "fewtem" / "fewtem_points.csv", usecols=["x", "y"])
    paces = pd.read_csv(geo / "paces" / "paces_points.csv", usecols=["x", "y"])
    wells = pd.read_csv(HERE / "boringer" / "wells.csv")
    wells = wells.drop_duplicates("well_id")[["x", "y"]]

    fig, axs = plt.subplots(
        1, 1 + len(LAYERS), figsize=(15.5, 4.6), layout="constrained"
    )

    ax = axs[0]
    im = ax.imshow(terrain, extent=ext, cmap="gray", vmin=np.nanmin(terrain))
    fig.colorbar(im, ax=ax, shrink=0.85, label="Elevation [m]")
    ax.scatter(
        tem.x,
        tem.y,
        s=16,
        marker="s",
        c="#9467bd",
        ec="k",
        lw=0.4,
        label="ground TEM soundings",
    )
    ax.scatter(paces.x, paces.y, s=3, c="#2ca02c", lw=0, label="PACES soundings")
    ax.scatter(skytem.x, skytem.y, s=5, c="#1f77b4", lw=0, label="SkyTEM soundings")
    ax.scatter(
        wells.x,
        wells.y,
        s=42,
        marker="^",
        c="orange",
        ec="k",
        lw=0.6,
        label="boreholes",
    )
    ax.set_xlim(ext[:2])
    ax.set_ylim(ext[2:])
    ax.set_title("Terrain + data locations", fontsize=10)
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.02),
        ncol=2,
        fontsize=8,
        markerscale=1.6,
        frameon=False,
    )

    for ax, (n, title) in zip(axs[1:], LAYERS):
        im = ax.imshow(std[n], extent=ext, cmap="viridis", vmin=0, vmax=STD_VMAX)
        ax.set_title(f"Combined std: {title}", fontsize=10)
    fig.colorbar(im, ax=axs[1:], shrink=0.85, extend="max", label="std [m]")

    for ax in axs:
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_aspect("equal")
    fig.suptitle(
        "GeoSigma variance maps — Bjerringbro, 10 × 10 km, real data", fontsize=11
    )
    OUT_PNG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PNG, dpi=90)
    print(f"Saved {OUT_PNG}")


if __name__ == "__main__":
    main()
