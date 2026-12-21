from datetime import datetime, timedelta
import glob
import os
import tempfile
import zipfile
import numpy as np
from scipy.ndimage import gaussian_filter

from .config import (
    OUTLOOK_CLIM_DIR,
    OUTLOOK_CLIM_WEIGHT,
    OUTLOOK_INCLUDE_DETERMINISTIC,
    OUTLOOK_INIT_HOUR,
    OUTLOOK_MEMBERS,
    OUTLOOK_SMOOTH_SIGMA,
    OUTLOOK_WINDOWS,
    REFS_MEMBERS,
)
from .ensemble import _det_window_max, _regrid_to_ref, _try_refs_member_grid_cached, clear_ensemble_caches

HRRR_ENSEMBLE_MAX_FXX = 48
ALLOWED_OUTLOOK_HOURS = (0, 6)
_DET_NAME_TO_KEY = {
    "HRRR": "hrrr",
    "HREF": "hrrr",
    "RRFS": "rrfs",
}


def _hrrr_valid_for_window(
    det_runs: dict[str, dict] | None,
    start_fxx: int,
    end_fxx: int,
    max_fxx: int = HRRR_ENSEMBLE_MAX_FXX,
) -> bool:
    if start_fxx >= max_fxx or end_fxx > max_fxx:
        return False
    if not isinstance(det_runs, dict):
        return False
    hrrr_run = det_runs.get("hrrr")
    if not hrrr_run:
        return False
    steps = hrrr_run.get("steps") or {}
    return any(0 <= int(fxx) <= max_fxx for fxx in steps.keys())


def _rasterize_warning_shapefiles(
    lons: np.ndarray,
    lats: np.ndarray,
    clim_dir: str = OUTLOOK_CLIM_DIR,
) -> np.ndarray:
    freq = np.zeros(lats.shape, dtype=np.float32)
    if not clim_dir or not os.path.isdir(clim_dir):
        return freq

    try:
        import shapefile
        from matplotlib.path import Path
    except Exception:
        return freq

    lon_min, lon_max = float(np.min(lons)), float(np.max(lons))
    lat_min, lat_max = float(np.min(lats)), float(np.max(lats))
    pts = np.column_stack([lons.ravel(), lats.ravel()])

    shp_paths: list[str] = []
    temp_dirs: list[tempfile.TemporaryDirectory] = []

    for zip_path in sorted(glob.glob(os.path.join(clim_dir, "*.zip"))):
        if "(1)." in os.path.basename(zip_path):
            continue
        tdir = tempfile.TemporaryDirectory()
        temp_dirs.append(tdir)
        try:
            with zipfile.ZipFile(zip_path, "r") as zf:
                zf.extractall(tdir.name)
            shp_paths.extend(glob.glob(os.path.join(tdir.name, "*.shp")))
        except Exception:
            continue

    shp_paths.extend(sorted(glob.glob(os.path.join(clim_dir, "*.shp"))))

    loaded_any = False
    for shp_path in shp_paths:
        if not os.path.isfile(shp_path) or os.path.getsize(shp_path) < 120:
            continue
        try:
            sf = shapefile.Reader(shp_path)
            if len(sf) == 0:
                continue
            for sr in sf.shapeRecords():
                geom = sr.shape
                if geom.shapeType == shapefile.NULL or not geom.points:
                    continue
                bbox = geom.bbox
                if bbox[2] < lon_min or bbox[0] > lon_max or bbox[3] < lat_min or bbox[1] > lat_max:
                    continue
                parts = list(geom.parts) + [len(geom.points)]
                poly_mask = np.zeros(pts.shape[0], dtype=bool)
                for i in range(len(parts) - 1):
                    ring = np.asarray(geom.points[parts[i]:parts[i + 1]], dtype=np.float64)
                    if len(ring) >= 3:
                        poly_mask |= Path(ring).contains_points(pts)
                if np.any(poly_mask):
                    freq.ravel()[poly_mask] += 1.0
                    loaded_any = True
        except Exception:
            continue

    for tdir in temp_dirs:
        tdir.cleanup()

    if not loaded_any:
        return freq

    freq = gaussian_filter(freq, sigma=max(1.0, OUTLOOK_SMOOTH_SIGMA))
    max_val = float(np.max(freq))
    if max_val > 0.0:
        freq = np.clip(freq / max_val, 0.0, 1.0)
    return freq.astype(np.float32)


def _split_outlook_membership(
    members: list[str] | None,
    include_deterministic: bool,
) -> tuple[list[tuple[str, str]], list[str]]:
    default_pool = OUTLOOK_MEMBERS if OUTLOOK_MEMBERS else REFS_MEMBERS
    raw_items = members if members is not None else default_pool

    det_models: list[tuple[str, str]] = []
    refs_members: list[str] = []
    seen_det: set[str] = set()
    seen_refs: set[str] = set()

    for item in raw_items:
        token = str(item).strip().upper()
        if not token:
            continue
        if token in _DET_NAME_TO_KEY:
            m_key = _DET_NAME_TO_KEY[token]
            label = "HRRR" if m_key == "hrrr" else "RRFS"
            if include_deterministic and m_key not in seen_det:
                seen_det.add(m_key)
                det_models.append((m_key, label))
        elif token not in seen_refs:
            seen_refs.add(token)
            refs_members.append(token)

    if include_deterministic and not det_models:
        det_models = [("hrrr", "HRRR"), ("rrfs", "RRFS")]

    return det_models, refs_members


def build_snow_squall_outlooks(
    init_dt: datetime,
    det_runs: dict[str, dict],
    members: list[str] | None = None,
    include_deterministic: bool = OUTLOOK_INCLUDE_DETERMINISTIC,
    clim_dir: str = OUTLOOK_CLIM_DIR,
    clim_weight: float = OUTLOOK_CLIM_WEIGHT,
    smooth_sigma: float = OUTLOOK_SMOOTH_SIGMA,
    force_hour: bool = False,
    allow_refetch: bool = False,
) -> list[dict]:
    allowed_hours = (
        (OUTLOOK_INIT_HOUR,)
        if OUTLOOK_INIT_HOUR not in ALLOWED_OUTLOOK_HOURS
        else ALLOWED_OUTLOOK_HOURS
    )
    if init_dt.hour not in allowed_hours and not force_hour:
        print(
            f"[INFO] Skipping Snow Squall Outlook: init {init_dt:%Y-%m-%d %H}Z is not in {allowed_hours}.",
            flush=True,
        )
        return []

    cycle_tag = f"{init_dt.hour:02d}Z"
    valid_window = os.environ.get("OUTLOOK_VALID_WINDOW", "12Z-12Z")
    det_candidates, active_refs_members = _split_outlook_membership(
        members=members,
        include_deterministic=include_deterministic,
    )
    outlooks: list[dict] = []
    clim_cache: dict[tuple[int, int], np.ndarray] = {}
    member_step_cache: dict[tuple[datetime, str, int], tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None] = {}
    det_window_cache: dict[tuple[str, datetime, datetime, bool], tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None] = {}

    for day_tag, start_fxx, end_fxx, day_label in OUTLOOK_WINDOWS:
        win_start = init_dt + timedelta(hours=start_fxx)
        win_end = init_dt + timedelta(hours=end_fxx)
        print(
            f"[INFO] Outlook {day_tag} ({day_label}, cycle={cycle_tag}, valid={valid_window}): "
            f"F{start_fxx:03d}-F{end_fxx:03d} include_det={include_deterministic} allow_refetch={allow_refetch}",
            flush=True,
        )

        ref_lats = ref_lons = None
        raw_entries: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
        member_labels: list[str] = []

        if include_deterministic and det_candidates:
            include_hrrr = _hrrr_valid_for_window(det_runs, start_fxx, end_fxx)
            if start_fxx >= HRRR_ENSEMBLE_MAX_FXX or end_fxx > HRRR_ENSEMBLE_MAX_FXX:
                print(
                    f"[INFO] Outlook {day_tag}: phasing out HRRR past F{HRRR_ENSEMBLE_MAX_FXX:03d}.",
                    flush=True,
                )

            for m_key, m_model in det_candidates:
                if m_key == "hrrr" and not include_hrrr:
                    continue
                det_key = (m_key, win_start, win_end, allow_refetch)
                if det_key not in det_window_cache:
                    det_window_cache[det_key] = _det_window_max(
                        det_runs,
                        m_key,
                        init_dt,
                        win_start,
                        win_end,
                        fetch_fallback=allow_refetch,
                    )
                det_res = det_window_cache[det_key]
                if det_res is not None:
                    glat, glon, max_2d, valid_2d = det_res
                    if ref_lats is None or ref_lons is None:
                        ref_lats, ref_lons = glat, glon
                    raw_entries.append((glon, glat, max_2d, valid_2d))
                    member_labels.append(f"{m_model}_{init_dt:%H}Z")
                    print(f"[INFO] Outlook {day_tag}: added {m_model}", flush=True)

        for mem in active_refs_members:
            mem_max_2d: np.ndarray | None = None
            mem_valid_2d: np.ndarray | None = None
            mem_lats = mem_lons = None
            valid_steps = 0

            for fxx in range(start_fxx, end_fxx):
                step_key = (init_dt, mem, fxx)
                if step_key not in member_step_cache:
                    member_step_cache[step_key] = _try_refs_member_grid_cached(init_dt, fxx, mem)
                res = member_step_cache[step_key]
                if res is None:
                    continue
                glat, glon, gsnsq, gvalid = res
                if ref_lats is None or ref_lons is None:
                    ref_lats, ref_lons = glat, glon
                if mem_lats is None or mem_lons is None:
                    mem_lats, mem_lons = glat, glon
                    mem_max_2d = np.zeros(mem_lats.shape, dtype=np.float32)
                    mem_valid_2d = np.zeros(mem_lats.shape, dtype=bool)

                aligned_gsnsq = _regrid_to_ref(glon, glat, gsnsq, mem_lons, mem_lats)
                aligned_gvalid = (
                    _regrid_to_ref(glon, glat, gvalid.astype(np.float32), mem_lons, mem_lats) > 0.5
                )
                mem_max_2d = np.maximum(mem_max_2d, np.maximum(0.0, aligned_gsnsq))
                mem_valid_2d |= aligned_gvalid
                valid_steps += 1

            if (
                valid_steps > 0
                and mem_lats is not None
                and mem_lons is not None
                and mem_max_2d is not None
                and mem_valid_2d is not None
            ):
                raw_entries.append((mem_lons, mem_lats, mem_max_2d, mem_valid_2d))
                member_labels.append(f"REFS_{mem}_{init_dt:%H}Z")
                print(
                    f"[INFO] Outlook {day_tag}: added REFS_{mem} ({valid_steps} steps)",
                    flush=True,
                )

        if not raw_entries or ref_lats is None or ref_lons is None:
            print(f"[WARN] No members available for {day_label}; skipping.", flush=True)
            continue

        aligned = [
            g
            if (
                glon.shape == ref_lons.shape
                and glat.shape == ref_lats.shape
                and np.allclose(glon, ref_lons)
                and np.allclose(glat, ref_lats)
            )
            else _regrid_to_ref(glon, glat, g, ref_lons, ref_lats)
            for glon, glat, g, _ in raw_entries
        ]
        aligned_valid = [
            v
            if (
                glon.shape == ref_lons.shape
                and glat.shape == ref_lats.shape
                and np.allclose(glon, ref_lons)
                and np.allclose(glat, ref_lats)
            )
            else (_regrid_to_ref(glon, glat, v.astype(np.float32), ref_lons, ref_lats) > 0.5)
            for glon, glat, _, v in raw_entries
        ]
        stacked = np.stack(aligned, axis=0)
        any_valid = np.logical_or.reduce(np.stack(aligned_valid, axis=0), axis=0)

        p_gt_1 = np.mean((stacked > 1.0).astype(np.float32), axis=0)
        p_gt_2 = np.mean((stacked > 2.0).astype(np.float32), axis=0)
        p_gt_3 = np.mean((stacked > 3.0).astype(np.float32), axis=0)

        grid_key = ref_lats.shape
        if grid_key not in clim_cache:
            clim_cache[grid_key] = _rasterize_warning_shapefiles(ref_lons, ref_lats, clim_dir=clim_dir)
        clim_norm = clim_cache[grid_key]

        p_gt_1_adj = gaussian_filter(
            np.clip(p_gt_1 * (1.0 + clim_weight * clim_norm), 0.0, 1.0), sigma=smooth_sigma
        )
        p_gt_2_adj = gaussian_filter(
            np.clip(p_gt_2 * (1.0 + clim_weight * clim_norm), 0.0, 1.0), sigma=smooth_sigma
        )
        p_gt_3_adj = gaussian_filter(
            np.clip(p_gt_3 * (1.0 + clim_weight * clim_norm), 0.0, 1.0), sigma=smooth_sigma
        )

        possible = (p_gt_1_adj > 0.60) | (p_gt_3_adj > 0.50)
        likely = (p_gt_2_adj > 0.50) | (p_gt_3_adj > 0.80)

        category = np.zeros(ref_lats.shape, dtype=np.int32)
        category[possible] = 1
        category[likely] = 2

        outlooks.append({
            "day_tag": day_tag,
            "day_label": day_label,
            "cycle": cycle_tag,
            "valid_window": valid_window,
            "init_dt": init_dt,
            "start_fxx": start_fxx,
            "end_fxx": end_fxx,
            "valid_start": win_start,
            "valid_end": win_end,
            "lats": ref_lats,
            "lons": ref_lons,
            "n_members": stacked.shape[0],
            "member_labels": member_labels,
            "category": np.ma.masked_where(~any_valid, category),
        })
        print(f"[INFO] Outlook {day_tag} ({cycle_tag}): complete (n_members={stacked.shape[0]}).", flush=True)

    member_step_cache.clear()
    det_window_cache.clear()
    clear_ensemble_caches(clear_nn=False)
    return outlooks
