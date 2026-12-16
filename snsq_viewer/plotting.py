from datetime import datetime, timedelta
import os
import cartopy.crs as ccrs
import cartopy.feature as cfeature
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap
import numpy as np
from scipy.ndimage import gaussian_filter

from .config import (
    COMPOSITE_WINDOWS,
    MAP_EXTENT,
    PROB_BOUNDS,
    PROB_COLORS,
    PROB_THRESHOLDS,
    SNSQ_BOUNDS,
    SNSQ_COLORS,
)

SNSQ_CMAP = ListedColormap(SNSQ_COLORS)
SNSQ_NORM = BoundaryNorm(SNSQ_BOUNDS, SNSQ_CMAP.N)

PROB_CMAP = ListedColormap(PROB_COLORS)
PROB_NORM = BoundaryNorm(PROB_BOUNDS, PROB_CMAP.N)


def _base_map_axes(figsize=(13, 8.5), dpi=150):
    fig = plt.figure(figsize=figsize, dpi=dpi)
    ax = plt.axes(projection=ccrs.LambertConformal(central_longitude=-100.0, central_latitude=38.5))
    ax.set_extent(MAP_EXTENT, crs=ccrs.PlateCarree())

    ax.add_feature(cfeature.LAND, edgecolor="none", facecolor="#f5f5f5")
    ax.add_feature(cfeature.OCEAN, edgecolor="none", facecolor="#d9f0f2")
    ax.add_feature(cfeature.COASTLINE, linewidth=0.8, edgecolor="#333333")
    ax.add_feature(cfeature.BORDERS, linewidth=0.8, edgecolor="#333333")
    ax.add_feature(cfeature.STATES, linewidth=0.5, edgecolor="#555555")

    urban = cfeature.NaturalEarthFeature(
        category="cultural",
        name="urban_areas",
        scale="50m",
        facecolor="#cccccc",
        edgecolor="#999999",
        linewidth=0.3,
        alpha=0.55,
    )
    roads = cfeature.NaturalEarthFeature(
        category="cultural",
        name="roads_north_america",
        scale="10m",
        facecolor="none",
        edgecolor="#e65c00",
        linewidth=0.7,
        alpha=0.2,
    )
    ax.add_feature(urban)
    ax.add_feature(roads)
    return fig, ax


def _overlay_theta_and_mslp(ax, lons: np.ndarray, lats: np.ndarray, theta_k: np.ndarray | None, mslp_hpa: np.ndarray | None):
    """Overlay surface potential temperature (theta, K) and MSL pressure (hPa) baroclinic contours."""
    pc = ccrs.PlateCarree()
    if theta_k is not None:
        theta_smooth = gaussian_filter(theta_k, sigma=1.5)
        cs_th = ax.contour(
            lons,
            lats,
            theta_smooth,
            levels=np.arange(250.0, 315.0, 3.0),
            colors="#b2182b",
            linewidths=0.75,
            linestyles="--",
            transform=pc,
        )
        ax.clabel(cs_th, fmt="%d K", fontsize=7, inline=True)

    if mslp_hpa is not None:
        mslp_smooth = gaussian_filter(mslp_hpa, sigma=2.0)
        cs_p = ax.contour(
            lons,
            lats,
            mslp_smooth,
            levels=np.arange(960.0, 1050.0, 4.0),
            colors="#111111",
            linewidths=1.0,
            transform=pc,
        )
        ax.clabel(cs_p, fmt="%d", fontsize=7.5, inline=True)


def plot_snsq_grid(
    lons: np.ndarray,
    lats: np.ndarray,
    snsq_grid: np.ndarray,
    theta_grid: np.ndarray | None,
    mslp_grid: np.ndarray | None,
    title: str,
    subtitle: str,
    out_path: str,
    sigma: float = 1.5,
):
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig, ax = _base_map_axes()

    smoothed = gaussian_filter(np.asarray(snsq_grid, dtype=float), sigma=sigma)
    if np.ma.isMaskedArray(snsq_grid):
        smoothed = np.ma.masked_where(np.ma.getmaskarray(snsq_grid), smoothed)

    cs = ax.contourf(
        lons,
        lats,
        smoothed,
        levels=SNSQ_BOUNDS,
        cmap=SNSQ_CMAP,
        norm=SNSQ_NORM,
        transform=ccrs.PlateCarree(),
        alpha=0.82,
        extend="max",
    )

    _overlay_theta_and_mslp(ax, lons, lats, theta_grid, mslp_grid)

    cbar = plt.colorbar(
        cs,
        ax=ax,
        orientation="horizontal",
        pad=0.05,
        shrink=0.78,
        aspect=42,
        ticks=SNSQ_BOUNDS[:-1],
    )
    cbar.set_label("Snow Squall Parameter (unitless; 0-2 km RH < 60% masked)", fontsize=9.5, weight="bold")
    cbar.ax.tick_params(labelsize=8)

    ax.set_title(f"{title}\n{subtitle}", fontsize=11.5, fontweight="bold", pad=10)
    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def generate_deterministic_plots(run_data: dict, out_root: str = "docs/maps"):
    """
    Generate 1-hr step maps, 1-hr/3-hr/6-hr/24-hr composites, and full-runtime
    maximum composite maps for a deterministic model (RRFS, HRRR, GFS).
    """
    model_key = run_data["model_key"]
    label = run_data["label"]
    init_dt: datetime = run_data["init_dt"]
    lats = run_data["lats"]
    lons = run_data["lons"]
    steps: dict[int, dict[str, np.ndarray]] = run_data["steps"]

    model_dir = os.path.join(out_root, model_key, init_dt.strftime("%Y%m%d_%HZ"))
    sorted_fxx = sorted(steps.keys())

    # 1. 1-hr forecast hour maps (and 1-hr composites)
    for fxx in sorted_fxx:
        d = steps[fxx]
        vtime = init_dt + timedelta(hours=fxx)
        plot_snsq_grid(
            lons,
            lats,
            d["snsq_masked"],
            d["theta_sfc"],
            d["mslp"],
            title=f"{label} Snow Squall Parameter (1-hr Step F{fxx:03d}) — Init {init_dt:%Y-%m-%d %H}Z",
            subtitle=f"Valid {vtime:%Y-%m-%d %H:%M UTC} | Contours: Theta (K, dashed red), MSLP (hPa, solid black)",
            out_path=os.path.join(model_dir, "1hr", f"snsq_{model_key}_{init_dt:%Y%m%d%H}_f{fxx:03d}.png"),
        )

    # 2. Multi-hour composites: 1-hr, 3-hr, 6-hr, 24-hr
    for win_name, win_hours in COMPOSITE_WINDOWS.items():
        if win_name == "1hr":
            continue
        win_dir = os.path.join(model_dir, win_name)
        for start_fxx in range(0, max(sorted_fxx) + 1, win_hours):
            end_fxx = start_fxx + win_hours
            window_snsq = [
                steps[k]["snsq"] for k in sorted_fxx if start_fxx <= k < end_fxx
            ]
            if not window_snsq:
                continue
            window_mask = np.logical_and.reduce(
                [steps[k]["rh_0_2km"] < 60.0 for k in sorted_fxx if start_fxx <= k < end_fxx]
            )
            comp_max = np.ma.masked_where(
                window_mask, np.nanmax(np.stack(window_snsq, axis=0), axis=0)
            )
            anchor_step = max([k for k in sorted_fxx if start_fxx <= k < end_fxx])
            v_start = init_dt + timedelta(hours=start_fxx)
            v_end = init_dt + timedelta(hours=end_fxx)
            plot_snsq_grid(
                lons,
                lats,
                comp_max,
                steps[anchor_step]["theta_sfc"],
                steps[anchor_step]["mslp"],
                title=f"{label} {win_name.upper()} Max Composite SNSQ — Init {init_dt:%Y-%m-%d %H}Z",
                subtitle=f"Window {v_start:%m/%d %H}Z to {v_end:%m/%d %H}Z | Theta & MSLP at F{anchor_step:03d}",
                out_path=os.path.join(win_dir, f"comp_{win_name}_f{start_fxx:03d}_f{end_fxx:03d}.png"),
            )

    # 3. Full runtime maximum composite
    all_snsq = np.stack([steps[k]["snsq"] for k in sorted_fxx], axis=0)
    all_mask = np.logical_and.reduce([steps[k]["rh_0_2km"] < 60.0 for k in sorted_fxx])
    full_max = np.ma.masked_where(all_mask, np.nanmax(all_snsq, axis=0))
    last_fxx = sorted_fxx[-1]
    v_end_full = init_dt + timedelta(hours=last_fxx)

    plot_snsq_grid(
        lons,
        lats,
        full_max,
        steps[last_fxx]["theta_sfc"],
        steps[last_fxx]["mslp"],
        title=f"{label} Full Runtime Max Composite SNSQ (F000-F{last_fxx:03d}) — Init {init_dt:%Y-%m-%d %H}Z",
        subtitle=f"Valid through {v_end_full:%Y-%m-%d %H:%M UTC} | Contours: Theta (K) & MSLP (hPa)",
        out_path=os.path.join(model_dir, "full_runtime", f"comp_full_{model_key}_{init_dt:%Y%m%d%H}.png"),
    )


def generate_refs_ensemble_plots(ens_data: dict, out_root: str = "docs/maps"):
    """Plot REFS (M01-M05 + RRFS + HRRR + lagged runs) 24-hr mean, max, and exceedance probabilities."""
    lats = ens_data["lats"]
    lons = ens_data["lons"]
    v_start: datetime = ens_data["valid_start"]
    v_end: datetime = ens_data["valid_end"]
    n_mem = ens_data["n_members"]

    ens_dir = os.path.join(out_root, "refs_ensemble", v_start.strftime("%Y%m%d_%HZ"))
    os.makedirs(ens_dir, exist_ok=True)
    window_str = f"24-hr Window: {v_start:%Y-%m-%d %H}Z to {v_end:%Y-%m-%d %H}Z (N={n_mem} members)"

    # 24-hr Ensemble Mean
    plot_snsq_grid(
        lons,
        lats,
        ens_data["ens_mean"],
        None,
        None,
        title="REFS Ensemble (M01-M05 + RRFS + HRRR + Lagged) 24-hr Mean SNSQ",
        subtitle=window_str,
        out_path=os.path.join(ens_dir, "refs_24hr_mean.png"),
    )

    # 24-hr Ensemble Max
    plot_snsq_grid(
        lons,
        lats,
        ens_data["ens_max"],
        None,
        None,
        title="REFS Ensemble (M01-M05 + RRFS + HRRR + Lagged) 24-hr Max SNSQ",
        subtitle=window_str,
        out_path=os.path.join(ens_dir, "refs_24hr_max.png"),
    )

    # Exceedance probabilities: >0.1, >0.5, >1.0, >2.0, >3.0, >4.0, >5.0
    for thresh in PROB_THRESHOLDS:
        prob_grid = gaussian_filter(np.asarray(ens_data["probs"][thresh], dtype=float), sigma=1.5)
        fig, ax = _base_map_axes()
        cs = ax.contourf(
            lons,
            lats,
            prob_grid,
            levels=PROB_BOUNDS,
            cmap=PROB_CMAP,
            norm=PROB_NORM,
            transform=ccrs.PlateCarree(),
            alpha=0.85,
        )
        cbar = plt.colorbar(
            cs,
            ax=ax,
            orientation="horizontal",
            pad=0.05,
            shrink=0.78,
            aspect=42,
            ticks=PROB_BOUNDS,
        )
        cbar.set_label(f"Probability of 24-hr SNSQ > {thresh:.1f}", fontsize=9.5, weight="bold")
        cbar.ax.tick_params(labelsize=8)
        ax.set_title(
            f"REFS Ensemble 24-hr Probability SNSQ > {thresh:.1f}\n{window_str}",
            fontsize=11.5,
            fontweight="bold",
            pad=10,
        )
        plt.tight_layout()
        tag = f"{thresh:.1f}".replace(".", "p")
        plt.savefig(os.path.join(ens_dir, f"refs_24hr_prob_gt_{tag}.png"), bbox_inches="tight")
        plt.close(fig)
