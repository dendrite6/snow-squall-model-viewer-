from datetime import datetime, timedelta, timezone
import glob
import os
import shutil
import tempfile
import zipfile
import numpy as np
from scipy.interpolate import RegularGridInterpolator
from scipy.ndimage import distance_transform_edt, gaussian_filter

from .config import (
    MAP_EXTENT,
    OUTLOOK_BASE_SIGMA,
    OUTLOOK_BOOST_GATE_WIDTH,
    OUTLOOK_CLIM_DIR,
    OUTLOOK_CLIM_WEIGHT,
    OUTLOOK_CORE_MASK_THRESH,
    OUTLOOK_FINAL_SMOOTH_SIGMA,
    OUTLOOK_HIGH_MASK_THRESH,
    OUTLOOK_INCLUDE_DETERMINISTIC,
    OUTLOOK_INIT_HOUR,
    OUTLOOK_LIKELY_THRESH,
    OUTLOOK_MAX_BOOSTED_PROB,
    OUTLOOK_MEMBERS,
    OUTLOOK_NEG_CLIM_WEIGHT,
    OUTLOOK_POSSIBLE_THRESH,
    OUTLOOK_PROB_FLOOR_FOR_BOOST,
    OUTLOOK_SMOOTH_SIGMA,
    OUTLOOK_WINDOWS,
    OUTLOOK_ZERO_BUFFER_MILES,
    OUTLOOK_ZERO_BUFFER_TAPER_MILES,
)


def _smoothstep(edge0: float, edge1: float, x: np.ndarray) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float32)
    if edge1 <= edge0:
        return (arr >= edge1).astype(np.float32)
    t = np.clip((arr - edge0) / (edge1 - edge0), 0.0, 1.0)
    return (t * t * (3.0 - 2.0 * t)).astype(np.float32)


def distance_miles_from_mask(
    mask: np.ndarray,
    grid_lons: np.ndarray,
    grid_lats: np.ndarray,
) -> np.ndarray:
    """Approximate local distance (miles) from True cells on a lon/lat mesh."""
    mask_bool = np.asarray(mask, dtype=bool)
    if not np.any(mask_bool):
        return np.full(mask_bool.shape, np.inf, dtype=np.float32)

    lat_mean = float(np.nanmean(grid_lats))
    lon_vals = np.unique(np.round(grid_lons[0, :], 8))
    lat_vals = np.unique(np.round(grid_lats[:, 0], 8))

    dlon = float(np.median(np.diff(lon_vals))) if len(lon_vals) > 1 else 0.1
    dlat = float(np.median(np.diff(lat_vals))) if len(lat_vals) > 1 else 0.1

    miles_per_deg_lat = 68.97
    miles_per_deg_lon = 69.17 * np.cos(np.deg2rad(lat_mean))

    sampling = (abs(dlat) * miles_per_deg_lat, abs(dlon) * miles_per_deg_lon)
    return distance_transform_edt(~mask_bool, sampling=sampling).astype(np.float32)


def compute_outlook_weight_field(
    clim_norm: np.ndarray,
    grid_lons: np.ndarray,
    grid_lats: np.ndarray,
    pos_weight: float = OUTLOOK_CLIM_WEIGHT,
    neg_weight: float = OUTLOOK_NEG_CLIM_WEIGHT,
    base_sigma: float = OUTLOOK_BASE_SIGMA,
    core_thresh: float = OUTLOOK_CORE_MASK_THRESH,
    high_thresh: float = OUTLOOK_HIGH_MASK_THRESH,
    buffer_miles: float = OUTLOOK_ZERO_BUFFER_MILES,
    buffer_taper_miles: float = OUTLOOK_ZERO_BUFFER_TAPER_MILES,
    final_smooth_sigma: float = OUTLOOK_FINAL_SMOOTH_SIGMA,
) -> np.ndarray:
    """Compute a symmetric signed climatology weight field with a ~75-mi neutral halo."""
    base = np.nan_to_num(
        np.asarray(clim_norm, dtype=np.float32),
        nan=0.0,
        posinf=1.0,
        neginf=0.0,
    )
    base = np.clip(base, 0.0, 1.0)
    if float(np.max(base)) <= 0.0:
        return np.zeros(grid_lons.shape, dtype=np.float32)

    clim_s = gaussian_filter(base, sigma=base_sigma) if base_sigma > 0 else base

    to_zero = _smoothstep(core_thresh * 0.5, core_thresh * 2.5, clim_s)
    signed = neg_weight * (1.0 - to_zero)

    to_pos = _smoothstep(core_thresh, high_thresh, clim_s)
    pos_curve = pos_weight * np.power(clim_s, 0.45)
    signed = signed + to_pos * pos_curve

    core_mask = clim_s >= core_thresh
    dist_mi = distance_miles_from_mask(core_mask, grid_lons, grid_lats)
    halo_factor = 1.0 - _smoothstep(
        buffer_miles,
        buffer_miles + max(buffer_taper_miles, 1e-3),
        dist_mi,
    )
    negative_part = np.minimum(signed, 0.0)
    lifted_negative = negative_part * (1.0 - halo_factor)
    signed = np.where(signed < 0.0, lifted_negative, signed)

    if final_smooth_sigma > 0:
        signed = gaussian_filter(signed, sigma=final_smooth_sigma)

    signed = np.nan_to_num(signed, nan=0.0)
    return np.clip(signed, neg_weight, pos_weight).astype(np.float32)


def load_climatology_footprint(
    clim_dir: str = OUTLOOK_CLIM_DIR,
    extent: list[float] | tuple[float, float, float, float] = MAP_EXTENT,
    nx: int = 560,
    ny: int = 240,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load warning shapefiles or wwa_*.zip archives and return (lons, lats, clim_norm)."""
    lon_min, lon_max, lat_min, lat_max = extent
    grid_lons, grid_lats = np.meshgrid(
        np.linspace(lon_min, lon_max, nx),
        np.linspace(lat_min, lat_max, ny),
    )
    clim_counts = np.zeros((ny, nx), dtype=np.float32)

    if not os.path.isdir(clim_dir):
        return grid_lons, grid_lats, clim_counts

    tmp_extract = tempfile.mkdtemp(prefix="snsq_wwa_")
    try:
        zip_files = sorted(glob.glob(os.path.join(clim_dir, "**", "wwa_*.zip"), recursive=True))
        for zp in zip_files:
            stem = os.path.splitext(os.path.basename(zp))[0]
            out_sub = os.path.join(tmp_extract, stem)
            os.makedirs(out_sub, exist_ok=True)
            with zipfile.ZipFile(zp, "r") as zf:
                zf.extractall(out_sub)

        shp_files = sorted(glob.glob(os.path.join(clim_dir, "**", "*.shp"), recursive=True))
        shp_files.extend(sorted(glob.glob(os.path.join(tmp_extract, "**", "*.shp"), recursive=True)))

        if shp_files:
            try:
                import geopandas as gpd
                import pandas as pd
                from shapely.geometry import box
                from rasterio import features
                from affine import Affine

                domain_poly = box(lon_min, lat_min, lon_max, lat_max)
                transform = Affine.translation(lon_min, lat_max) * Affine.scale(
                    (lon_max - lon_min) / nx,
                    -(lat_max - lat_min) / ny,
                )

                gdfs = []
                for path in shp_files:
                    gdf = gpd.read_file(path)
                    if gdf.empty:
                        continue
                    if gdf.crs is None:
                        gdf = gdf.set_crs("EPSG:4326")
                    else:
                        gdf = gdf.to_crs("EPSG:4326")
                    gdf = gdf[gdf.geometry.notnull() & ~gdf.geometry.is_empty]
                    gdf = gdf[gdf.intersects(domain_poly)]
                    if not gdf.empty:
                        gdfs.append(gdf[["geometry"]])

                if gdfs:
                    all_warnings = pd.concat(gdfs, ignore_index=True)
                    shapes = ((geom, 1) for geom in all_warnings.geometry if geom is not None)
                    rasterized = features.rasterize(
                        shapes=shapes,
                        out_shape=(ny, nx),
                        transform=transform,
                        fill=0,
                        merge_alg=features.MergeAlg.add,
                        dtype=np.float32,
                    )
                    clim_counts = np.flipud(rasterized)
            except Exception as exc:
                print(f"[WARN] Climatology rasterization skipped: {type(exc).__name__}: {exc}", flush=True)
    finally:
        shutil.rmtree(tmp_extract, ignore_errors=True)

    max_val = float(np.max(clim_counts)) if clim_counts.size else 0.0
    clim_norm = (clim_counts / max_val).astype(np.float32) if max_val > 0 else clim_counts
    return grid_lons, grid_lats, clim_norm


def regrid_climatology_to_target(
    src_lons: np.ndarray,
    src_lats: np.ndarray,
    clim_norm: np.ndarray,
    target_lons: np.ndarray,
    target_lats: np.ndarray,
) -> np.ndarray:
    """Interpolate a regular lon/lat climatology field onto the forecast target grid."""
    src_x = np.asarray(src_lons[0, :], dtype=np.float64)
    src_y = np.asarray(src_lats[:, 0], dtype=np.float64)
    if src_y[0] > src_y[-1]:
        src_y = src_y[::-1]
        values = np.asarray(clim_norm[::-1, :], dtype=np.float32)
    else:
        values = np.asarray(clim_norm, dtype=np.float32)

    interp = RegularGridInterpolator(
        (src_y, src_x),
        values,
        method="linear",
        bounds_error=False,
        fill_value=0.0,
    )
    pts = np.column_stack([np.asarray(target_lats).ravel(), np.asarray(target_lons).ravel()])
    out = interp(pts).reshape(target_lons.shape)
    return np.clip(np.nan_to_num(out, nan=0.0), 0.0, 1.0).astype(np.float32)


def apply_signed_climatology_weighting(
    prob_grid: np.ndarray,
    weight_field: np.ndarray,
    prob_floor_for_boost: float = OUTLOOK_PROB_FLOOR_FOR_BOOST,
    boost_gate_width: float = OUTLOOK_BOOST_GATE_WIDTH,
    max_boosted_prob: float = OUTLOOK_MAX_BOOSTED_PROB,
) -> np.ndarray:
    """Apply signed weighting with a gated positive boost and a ceiling on borderline spikes."""
    prob = np.clip(np.nan_to_num(np.asarray(prob_grid, dtype=np.float32), nan=0.0), 0.0, 1.0)
    weights = np.nan_to_num(np.asarray(weight_field, dtype=np.float32), nan=0.0)

    has_clim = float(np.max(np.abs(weights))) > 0.0
    if not has_clim:
        return prob.astype(np.float32)

    pos_weights = np.maximum(weights, 0.0)
    neg_weights = np.minimum(weights, 0.0)

    if boost_gate_width > 0:
        gate = _smoothstep(prob_floor_for_boost, prob_floor_for_boost + boost_gate_width, prob)
    else:
        gate = (prob >= prob_floor_for_boost).astype(np.float32)

    effective_boost = pos_weights * gate
    weighted = prob + effective_boost + neg_weights

    capped_boost = np.minimum(weighted, max_boosted_prob)
    weighted = np.where(
        (prob < OUTLOOK_LIKELY_THRESH) & (effective_boost > 0.0),
        capped_boost,
        weighted,
    )
    return np.clip(weighted, 0.0, 1.0).astype(np.float32)


def classify_outlook_categories(
    weighted_prob: np.ndarray,
    possible_thresh: float = OUTLOOK_POSSIBLE_THRESH,
    likely_thresh: float = OUTLOOK_LIKELY_THRESH,
    likely_prob_gt2: np.ndarray | None = None,
    likely_prob_gt3: np.ndarray | None = None,
) -> np.ndarray:
    """Map outlook probabilities into categories (0, 1, 2); Likely requires SNSQ > 2 and > 3."""
    cats = np.zeros(weighted_prob.shape, dtype=np.int32)
    cats = np.where(weighted_prob >= possible_thresh, 1, cats)

    if likely_prob_gt2 is not None and likely_prob_gt3 is not None:
        gt2 = np.clip(np.nan_to_num(np.asarray(likely_prob_gt2, dtype=np.float32), nan=0.0), 0.0, 1.0)
        gt3 = np.clip(np.nan_to_num(np.asarray(likely_prob_gt3, dtype=np.float32), nan=0.0), 0.0, 1.0)
        likely_mask = (gt2 >= likely_thresh) & (gt3 >= likely_thresh)
    elif likely_prob_gt2 is not None:
        gt2 = np.clip(np.nan_to_num(np.asarray(likely_prob_gt2, dtype=np.float32), nan=0.0), 0.0, 1.0)
        likely_mask = gt2 >= likely_thresh
    elif likely_prob_gt3 is not None:
        gt3 = np.clip(np.nan_to_num(np.asarray(likely_prob_gt3, dtype=np.float32), nan=0.0), 0.0, 1.0)
        likely_mask = gt3 >= likely_thresh
    else:
        likely_mask = weighted_prob >= likely_thresh

    cats = np.where(likely_mask, 2, cats)
    return cats


def _derive_probs_from_det_runs(
    det_runs: dict, init_dt: datetime
) -> tuple[
    np.ndarray | None,
    np.ndarray | None,
    dict[str, np.ndarray],
    dict[str, np.ndarray],
    dict[str, np.ndarray],
]:
    ref_lons = ref_lats = None
    probs: dict[str, np.ndarray] = {}
    probs_gt2: dict[str, np.ndarray] = {}
    probs_gt3: dict[str, np.ndarray] = {}

    for run in det_runs.values():
        if not isinstance(run, dict):
            continue
        if ref_lons is None and "lons" in run:
            ref_lons = np.asarray(run["lons"], dtype=np.float32)
        if ref_lats is None and "lats" in run:
            ref_lats = np.asarray(run["lats"], dtype=np.float32)
        for key in ("member_probs_by_window", "outlook_probs_by_window"):
            if isinstance(run.get(key), dict):
                for day_tag, arr in run[key].items():
                    probs.setdefault(day_tag, np.asarray(arr, dtype=np.float32))

    if ref_lons is None or ref_lats is None:
        return None, None, probs, probs_gt2, probs_gt3

    for day_tag, start_hr, end_hr, _ in OUTLOOK_WINDOWS:
        win_grids = []
        win_gt2 = []
        win_gt3 = []
        for run in det_runs.values():
            if not isinstance(run, dict):
                continue
            run_init = run.get("init_dt") or init_dt
            steps = run.get("steps") or {}
            step_vals = []
            step_gt2 = []
            step_gt3 = []
            for fxx, diag in steps.items():
                vhr = (run_init - init_dt).total_seconds() / 3600.0 + float(fxx)
                if start_hr <= vhr < end_hr and isinstance(diag, dict) and "snsq" in diag:
                    snsq = np.asarray(diag["snsq"], dtype=np.float32)
                    step_vals.append((snsq >= 1.0).astype(np.float32))
                    step_gt2.append((snsq > 2.0).astype(np.float32))
                    step_gt3.append((snsq > 3.0).astype(np.float32))
            if step_vals:
                win_grids.append(np.max(np.stack(step_vals, axis=0), axis=0))
            if step_gt2:
                win_gt2.append(np.max(np.stack(step_gt2, axis=0), axis=0))
            if step_gt3:
                win_gt3.append(np.max(np.stack(step_gt3, axis=0), axis=0))
        if day_tag not in probs and win_grids:
            probs[day_tag] = np.mean(np.stack(win_grids, axis=0), axis=0).astype(np.float32)
        if win_gt2:
            probs_gt2[day_tag] = np.mean(np.stack(win_gt2, axis=0), axis=0).astype(np.float32)
        if win_gt3:
            probs_gt3[day_tag] = np.mean(np.stack(win_gt3, axis=0), axis=0).astype(np.float32)

    return ref_lons, ref_lats, probs, probs_gt2, probs_gt3


def _extract_grid_and_probs(
    det_runs: dict | None,
    member_probs_by_window: dict[str, np.ndarray] | None,
    lons: np.ndarray | None,
    lats: np.ndarray | None,
    init_dt: datetime,
    allow_refetch: bool,
) -> tuple[
    np.ndarray,
    np.ndarray,
    dict[str, np.ndarray],
    dict[str, np.ndarray],
    dict[str, np.ndarray],
]:
    probs = dict(member_probs_by_window or {})
    probs_gt2: dict[str, np.ndarray] = {}
    probs_gt3: dict[str, np.ndarray] = {}
    grid_lons, grid_lats = lons, lats

    if isinstance(det_runs, dict) and det_runs:
        dlon, dlat, dprobs, dgt2, dgt3 = _derive_probs_from_det_runs(det_runs, init_dt)
        if grid_lons is None:
            grid_lons = dlon
        if grid_lats is None:
            grid_lats = dlat
        for k, v in dprobs.items():
            probs.setdefault(k, v)
        probs_gt2.update(dgt2)
        probs_gt3.update(dgt3)

    if (not probs) and allow_refetch:
        from .ensemble import build_refs_24hr_ensemble_windows

        ref_utc = init_dt.astimezone(timezone.utc) if init_dt.tzinfo else init_dt.replace(tzinfo=timezone.utc)
        ens_windows = build_refs_24hr_ensemble_windows(
            reference_dt=ref_utc,
            det_runs={},
            step_offsets_hours=[12, 36],
            window_hours=24,
            include_deterministic=True,
        )
        for day_tag, win in zip(("day1", "day2"), ens_windows):
            if grid_lons is None:
                grid_lons = np.asarray(win["lons"], dtype=np.float32)
            if grid_lats is None:
                grid_lats = np.asarray(win["lats"], dtype=np.float32)
            win_probs = win.get("probs") or {}
            p_map = win_probs.get(1.0)
            if p_map is not None:
                probs[day_tag] = np.asarray(np.ma.filled(p_map, 0.0), dtype=np.float32)
            if 2.0 in win_probs:
                probs_gt2[day_tag] = np.asarray(np.ma.filled(win_probs[2.0], 0.0), dtype=np.float32)
            if 3.0 in win_probs:
                probs_gt3[day_tag] = np.asarray(np.ma.filled(win_probs[3.0], 0.0), dtype=np.float32)

    if grid_lons is None or grid_lats is None:
        lon_min, lon_max, lat_min, lat_max = MAP_EXTENT
        grid_lons, grid_lats = np.meshgrid(
            np.linspace(lon_min, lon_max, 560),
            np.linspace(lat_min, lat_max, 240),
        )

    return (
        np.asarray(grid_lons, dtype=np.float32),
        np.asarray(grid_lats, dtype=np.float32),
        probs,
        probs_gt2,
        probs_gt3,
    )


def build_snow_squall_outlooks(
    init_dt: datetime,
    lons: np.ndarray | None = None,
    lats: np.ndarray | None = None,
    member_probs_by_window: dict[str, np.ndarray] | None = None,
    n_members: int | None = None,
    clim_dir: str = OUTLOOK_CLIM_DIR,
    det_runs: dict | list | None = None,
    members: list[str] | None = None,
    include_deterministic: bool = OUTLOOK_INCLUDE_DETERMINISTIC,
    force_hour: bool = False,
    allow_refetch: bool = False,
    **kwargs,
) -> list[dict]:
    """Build Day 1 and Day 2 snow squall outlook products (00Z by default, or forced)."""
    _ = kwargs
    if init_dt.hour != OUTLOOK_INIT_HOUR and not force_hour:
        return []

    det_dict = det_runs if isinstance(det_runs, dict) else None
    grid_lons, grid_lats, probs_by_window, probs_gt2, probs_gt3 = _extract_grid_and_probs(
        det_dict, member_probs_by_window, lons, lats, init_dt, allow_refetch
    )
    if not probs_by_window:
        return []

    resolved_members = list(members) if members is not None else list(OUTLOOK_MEMBERS)
    resolved_n_members = (
        int(n_members)
        if n_members is not None
        else len(resolved_members) + (2 if include_deterministic else 0)
    )

    src_lons, src_lats, clim_norm = load_climatology_footprint(clim_dir=clim_dir)
    clim_on_grid = regrid_climatology_to_target(src_lons, src_lats, clim_norm, grid_lons, grid_lats)
    clim_smooth = gaussian_filter(clim_on_grid, sigma=OUTLOOK_SMOOTH_SIGMA)
    weight_field = compute_outlook_weight_field(clim_smooth, grid_lons, grid_lats)

    outputs: list[dict] = []
    for day_tag, start_hr, end_hr, day_label in OUTLOOK_WINDOWS:
        raw_prob = probs_by_window.get(day_tag)
        if raw_prob is None:
            continue

        weighted_prob = apply_signed_climatology_weighting(raw_prob, weight_field)
        gt2_raw = probs_gt2.get(day_tag)
        gt3_raw = probs_gt3.get(day_tag)
        weighted_gt2 = (
            apply_signed_climatology_weighting(gt2_raw, weight_field) if gt2_raw is not None else None
        )
        weighted_gt3 = (
            apply_signed_climatology_weighting(gt3_raw, weight_field) if gt3_raw is not None else None
        )
        category = classify_outlook_categories(
            weighted_prob,
            likely_prob_gt2=weighted_gt2,
            likely_prob_gt3=weighted_gt3,
        )

        outputs.append(
            {
                "day_tag": day_tag,
                "day_label": day_label,
                "init_dt": init_dt,
                "valid_start": init_dt + timedelta(hours=start_hr),
                "valid_end": init_dt + timedelta(hours=end_hr),
                "lons": grid_lons,
                "lats": grid_lats,
                "raw_prob": raw_prob,
                "clim_smooth": clim_smooth,
                "weight_field": weight_field,
                "weighted_prob": weighted_prob,
                "category": category,
                "n_members": resolved_n_members,
            }
        )
    return outputs
