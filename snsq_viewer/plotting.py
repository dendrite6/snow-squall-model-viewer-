from __future__ import annotations

import os
import cartopy.crs as ccrs
import cartopy.feature as cfeature
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap
import numpy as np

from .config import (
    CONUS_CITIES,
    MAP_EXTENT,
    OUTLOOK_BOUNDS,
    OUTLOOK_COLORS,
    PROB_BOUNDS,
    PROB_COLORS,
    SNSQ_BOUNDS,
    SNSQ_COLORS,
)

_PROJ = ccrs.LambertConformal(central_longitude=-100.0, central_latitude=38.5)
_DATA_CRS = ccrs.PlateCarree()


def _discrete_cmap(bounds: list[float], colors: list[str]) -> tuple[ListedColormap, BoundaryNorm]:
    cmap = ListedColormap(colors)
    norm = BoundaryNorm(bounds, cmap.N, clip=True)
    return cmap, norm


def _add_roads_feature(ax) -> None:
    """Add major North American roadways when available in the runner/cache."""
    for name in ("roads_north_america", "roads"):
        try:
            feat = cfeature.NaturalEarthFeature(
                category="cultural",
                name=name,
                scale="10m",
                facecolor="none",
                edgecolor="#64748b",
                linewidth=0.45,
                alpha=0.45,
            )
            ax.add_feature(feat, zorder=3)
            return
        except Exception:
            continue


def _add_basemap(ax, extent=MAP_EXTENT, show_cities: bool = True) -> None:
    lon_min, lon_max, lat_min, lat_max = extent
    ax.set_extent(extent, crs=_DATA_CRS)

    ax.add_feature(cfeature.LAND, facecolor="#f8fafc", zorder=0)
    ax.add_feature(cfeature.OCEAN, facecolor="#e2e8f0", zorder=0)
    ax.add_feature(cfeature.LAKES, facecolor="#e2e8f0", edgecolor="#94a3b8", linewidth=0.4, zorder=1)

    counties = cfeature.NaturalEarthFeature(
        category="cultural",
        name="admin_2_counties_lakes",
        scale="10m",
        facecolor="none",
        edgecolor="#94a3b8",
        linewidth=0.35,
        alpha=0.28,
    )
    try:
        ax.add_feature(counties, zorder=2)
    except Exception:
        pass

    _add_roads_feature(ax)
    ax.add_feature(cfeature.STATES, edgecolor="#334155", linewidth=0.75, zorder=4)
    ax.add_feature(cfeature.COASTLINE, edgecolor="#0f172a", linewidth=0.85, zorder=5)
    ax.add_feature(cfeature.BORDERS, edgecolor="#475569", linewidth=0.65, zorder=5)

    if show_cities:
        for city, (clon, clat) in CONUS_CITIES.items():
            if lon_min <= clon <= lon_max and lat_min <= clat <= lat_max:
                ax.plot(clon, clat, "ko", markersize=2.4, transform=_DATA_CRS, zorder=6)
                txt = ax.text(
                    clon + 0.18,
                    clat + 0.12,
                    city,
                    fontsize=7.2,
                    color="#0f172a",
                    transform=_DATA_CRS,
                    zorder=7,
                )
                txt.set_path_effects([])


def _mask_snsq(field: np.ndarray, min_val: float = 0.25) -> np.ma.MaskedArray:
    arr = np.asarray(field, dtype=np.float32)
    return np.ma.masked_where(~np.isfinite(arr) | (arr < min_val), arr)


def _plot_refs_snsq_stat(
    lons: np.ndarray,
    lats: np.ndarray,
    field: np.ndarray,
    title: str,
    out_path: str,
    cbar_label: str = "SNSQ Parameter",
) -> None:
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    masked = _mask_snsq(field, min_val=0.25)
    cmap, norm = _discrete_cmap(SNSQ_BOUNDS, SNSQ_COLORS)

    fig = plt.figure(figsize=(13.5, 7.6), dpi=140)
    ax = fig.add_subplot(1, 1, 1, projection=_PROJ)
    _add_basemap(ax, extent=MAP_EXTENT, show_cities=True)

    mesh = ax.pcolormesh(
        lons,
        lats,
        masked,
        cmap=cmap,
        norm=norm,
        shading="auto",
        transform=_DATA_CRS,
        zorder=3,
    )
    cbar = fig.colorbar(mesh, ax=ax, orientation="horizontal", pad=0.05, shrink=0.82, aspect=42)
    cbar.set_label(cbar_label, fontsize=9.5, fontweight="bold")
    cbar.set_ticks(SNSQ_BOUNDS)

    ax.set_title(title, fontsize=11.5, fontweight="bold", pad=10)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def generate_refs_ensemble_plots(ens_win: dict, out_root: str = "docs/maps") -> list[str]:
    """Generate REFS/ensemble 24-hr max, mean, and exceedance probability plots."""
    lons = np.asarray(ens_win["lons"], dtype=np.float32)
    lats = np.asarray(ens_win["lats"], dtype=np.float32)
    ref_dt = ens_win["init_dt"]
    step_tag = f"f{ens_win['start_offset_hr']:03d}_f{ens_win['end_offset_hr']:03d}"
    out_dir = os.path.join(out_root, "refs_ensemble", ref_dt.strftime("%Y%m%d_%HZ"), step_tag)
    os.makedirs(out_dir, exist_ok=True)

    saved: list[str] = []
    init_str = f"{ref_dt:%Y-%m-%d %H}Z"
    win_str = f"F{ens_win['start_offset_hr']:03d}-F{ens_win['end_offset_hr']:03d}"

    if "snsq_max" in ens_win and ens_win["snsq_max"] is not None:
        p_max = os.path.join(out_dir, f"refs_snsq_max_{step_tag}.png")
        _plot_refs_snsq_stat(
            lons,
            lats,
            ens_win["snsq_max"],
            f"REFS Ensemble Max SNSQ (>=0.25) | Init {init_str} | {win_str}",
            p_max,
            cbar_label="Max SNSQ (masked < 0.25)",
        )
        saved.append(p_max)

    if "snsq_mean" in ens_win and ens_win["snsq_mean"] is not None:
        p_mean = os.path.join(out_dir, f"refs_snsq_mean_{step_tag}.png")
        _plot_refs_snsq_stat(
            lons,
            lats,
            ens_win["snsq_mean"],
            f"REFS Ensemble Mean SNSQ (>=0.25) | Init {init_str} | {win_str}",
            p_mean,
            cbar_label="Mean SNSQ (masked < 0.25)",
        )
        saved.append(p_mean)

    probs = ens_win.get("probs") or {}
    prob_cmap, prob_norm = _discrete_cmap(PROB_BOUNDS, PROB_COLORS)
    for thresh, prob_grid in sorted(probs.items()):
        tag = str(thresh).replace(".", "p")
        p_prob = os.path.join(out_dir, f"refs_prob_gt_{tag}_{step_tag}.png")
        arr = np.ma.masked_where(~np.isfinite(prob_grid) | (prob_grid <= 0.0), prob_grid)

        fig = plt.figure(figsize=(13.5, 7.6), dpi=140)
        ax = fig.add_subplot(1, 1, 1, projection=_PROJ)
        _add_basemap(ax, extent=MAP_EXTENT, show_cities=True)

        mesh = ax.pcolormesh(
            lons,
            lats,
            arr,
            cmap=prob_cmap,
            norm=prob_norm,
            shading="auto",
            transform=_DATA_CRS,
            zorder=3,
        )
        cbar = fig.colorbar(mesh, ax=ax, orientation="horizontal", pad=0.05, shrink=0.82, aspect=42)
        cbar.set_label(f"P(SNSQ >= {thresh})", fontsize=9.5, fontweight="bold")
        cbar.set_ticks(PROB_BOUNDS)

        ax.set_title(f"REFS Prob SNSQ >= {thresh} | Init {init_str} | {win_str}", fontsize=11.5, fontweight="bold", pad=10)
        fig.tight_layout()
        fig.savefig(p_prob, bbox_inches="tight")
        plt.close(fig)
        saved.append(p_prob)

    return saved


def generate_deterministic_plots(run_data: dict, out_root: str = "docs/maps") -> list[str]:
    """Generate deterministic SNSQ plots using the updated basemap and >= 0.25 mask."""
    lons = np.asarray(run_data["lons"], dtype=np.float32)
    lats = np.asarray(run_data["lats"], dtype=np.float32)
    model_key = str(run_data["model_key"]).lower()
    init_dt = run_data["init_dt"]
    init_tag = init_dt.strftime("%Y%m%d_%HZ")
    out_dir = os.path.join(out_root, model_key, init_tag)
    os.makedirs(out_dir, exist_ok=True)

    steps = run_data.get("steps") or {}
    fields = run_data.get("fields") or {}

    saved: list[str] = []
    if steps:
        for fxx, diag in sorted(steps.items()):
            if not isinstance(diag, dict) or "snsq" not in diag:
                continue
            out_path = os.path.join(out_dir, f"{model_key}_{init_tag}_snsq_f{int(fxx):03d}.png")
            _plot_refs_snsq_stat(
                lons,
                lats,
                diag["snsq"],
                f"{model_key.upper()} SNSQ (>=0.25) | Init {init_dt:%Y-%m-%d %H}Z | F{int(fxx):03d}",
                out_path,
            )
            saved.append(out_path)
    else:
        for fxx, field in sorted(fields.items()):
            out_path = os.path.join(out_dir, f"{model_key}_{init_tag}_snsq_f{int(fxx):03d}.png")
            _plot_refs_snsq_stat(
                lons,
                lats,
                field,
                f"{model_key.upper()} SNSQ (>=0.25) | Init {init_dt:%Y-%m-%d %H}Z | F{int(fxx):03d}",
                out_path,
            )
            saved.append(out_path)
    return saved


def generate_snow_squall_outlook_plots(olk: dict, out_root: str) -> list[str]:
    """Generate categorical snow squall outlook plots on the shared basemap."""
    lons = np.asarray(olk["lons"], dtype=np.float32)
    lats = np.asarray(olk["lats"], dtype=np.float32)
    init_tag = olk["init_dt"].strftime("%Y%m%d_%HZ")
    base = out_root if os.path.basename(os.path.normpath(out_root)) == "outlook" else os.path.join(out_root, "outlook")
    out_dir = os.path.join(base, init_tag)
    os.makedirs(out_dir, exist_ok=True)

    cat = np.ma.masked_where(olk["category"] <= 0, olk["category"])
    cmap, norm = _discrete_cmap(OUTLOOK_BOUNDS, OUTLOOK_COLORS)

    out_path = os.path.join(out_dir, f"snsq_outlook_{olk['day_tag']}_{init_tag}.png")
    fig = plt.figure(figsize=(13.5, 7.6), dpi=140)
    ax = fig.add_subplot(1, 1, 1, projection=_PROJ)
    _add_basemap(ax, extent=MAP_EXTENT, show_cities=True)

    mesh = ax.pcolormesh(
        lons,
        lats,
        cat,
        cmap=cmap,
        norm=norm,
        shading="auto",
        transform=_DATA_CRS,
        zorder=3,
    )
    cbar = fig.colorbar(mesh, ax=ax, orientation="horizontal", pad=0.05, shrink=0.6, aspect=30, ticks=[1, 2])
    cbar.ax.set_xticklabels(["Possible", "Likely"])

    ax.set_title(
        f"{olk['day_label']} | Init {olk['init_dt']:%Y-%m-%d %H}Z | N={olk['n_members']}",
        fontsize=11.5,
        fontweight="bold",
        pad=10,
    )
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return [out_path]
