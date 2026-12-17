from datetime import datetime, timedelta
from herbie import Herbie
import numpy as np

from .config import (
    ENSEMBLE_STEP_OFFSETS_HOURS,
    ENSEMBLE_WINDOW_HOURS,
    LAG_OFFSETS_HOURS,
    PROB_THRESHOLDS,
    REFS_MEMBERS,
    synoptic_candidates,
)

_GRID_CACHE: dict[tuple, tuple[np.ndarray, np.ndarray, np.ndarray] | None] = {}
_NN_INDEX_CACHE: dict[tuple, np.ndarray] = {}


def _sanitize_2d(arr: np.ndarray, fill_val: float = 0.0) -> np.ndarray:
    out = np.asarray(arr, dtype=np.float32)
    while out.ndim > 2:
        out = out[0]
    return np.nan_to_num(out, nan=fill_val, posinf=fill_val, neginf=fill_val)


def _regrid_to_ref(
    src_lons: np.ndarray,
    src_lats: np.ndarray,
    src_grid: np.ndarray,
    dst_lons: np.ndarray,
    dst_lats: np.ndarray,
) -> np.ndarray:
    src_arr = _sanitize_2d(src_grid, fill_val=0.0)
    if (
        src_arr.shape == dst_lats.shape
        and np.asarray(src_lons).shape == dst_lons.shape
        and np.asarray(src_lats).shape == dst_lats.shape
        and np.allclose(src_lons, dst_lons, atol=1e-2)
        and np.allclose(src_lats, dst_lats, atol=1e-2)
    ):
        return src_arr

    src_lat_f = np.asarray(src_lats, dtype=np.float32).ravel()
    src_lon_f = np.asarray(src_lons, dtype=np.float32).ravel()
    dst_lat_f = np.asarray(dst_lats, dtype=np.float32).ravel()
    dst_lon_f = np.asarray(dst_lons, dtype=np.float32).ravel()

    cache_key = (
        src_lat_f.shape,
        float(src_lat_f[0]),
        float(src_lat_f[-1]),
        float(src_lon_f[0]),
        float(src_lon_f[-1]),
        dst_lat_f.shape,
        float(dst_lat_f[0]),
        float(dst_lat_f[-1]),
        float(dst_lon_f[0]),
        float(dst_lon_f[-1]),
    )
    nn_idx = _NN_INDEX_CACHE.get(cache_key)
    if nn_idx is None:
        nn_idx = np.empty(dst_lat_f.shape, dtype=np.int64)
        chunk = 2000
        for start in range(0, dst_lat_f.size, chunk):
            end = min(start + chunk, dst_lat_f.size)
            d2 = (src_lat_f[:, None] - dst_lat_f[None, start:end]) ** 2 + (
                src_lon_f[:, None] - dst_lon_f[None, start:end]
            ) ** 2
            nn_idx[start:end] = np.argmin(d2, axis=0)
        _NN_INDEX_CACHE[cache_key] = nn_idx

    out = src_arr.ravel()[nn_idx].reshape(dst_lats.shape)
    return _sanitize_2d(out, fill_val=0.0)


def _member_candidates(member: str) -> list:
    digits = "".join(ch for ch in str(member) if ch.isdigit())
    cands = []
    if digits:
        num = int(digits)
        cands.extend([f"m{num:03d}", num, f"m{num:02d}"])
    low = str(member).lower()
    if low not in cands:
        cands.append(low)
    return cands


def _try_grid_cached(
    model: str,
    products: list[str],
    init_dt: datetime,
    fxx: int,
    member: str | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    from .physics import compute_snsq_and_diagnostics

    mem_key = str(member).lower() if member is not None else None
    cache_key = (model, tuple(products), init_dt.strftime("%Y%m%d%H"), int(fxx), mem_key)
    if cache_key in _GRID_CACHE:
        return _GRID_CACHE[cache_key]

    date_str = init_dt.strftime("%Y-%m-%d %H:00")
    member_list = _member_candidates(member) if member is not None else [None]

    for m_cand in member_list:
        for prod in products:
            try:
                kwargs = dict(
                    model=model,
                    product=prod,
                    fxx=fxx,
                    priority=["aws", "nomads", "google"],
                    verbose=False,
                )
                if m_cand is not None:
                    kwargs["member"] = m_cand

                H = Herbie(date_str, **kwargs)
                if getattr(H, "grib", None) is None:
                    continue
                ds_list = H.xarray(
                    "(TMP|RH|UGRD|VGRD|PRES):(surface|2 m above ground|10 m above ground|800 mb)",
                    remove_grib=True,
                )
                ds = ds_list[0] if isinstance(ds_list, list) and ds_list else ds_list
                if ds is None:
                    continue
                diag = compute_snsq_and_diagnostics(ds)
                result = (
                    np.asarray(ds["latitude"].values, dtype=np.float32),
                    np.asarray(ds["longitude"].values, dtype=np.float32),
                    _sanitize_2d(diag["snsq"], fill_val=0.0),
                )
                _GRID_CACHE[cache_key] = result
                return result
            except Exception:
                continue

    _GRID_CACHE[cache_key] = None
    return None


def _det_window_max(
    det_runs: dict[str, dict],
    m_key: str,
    model_name: str,
    products: list[str],
    syn_dt: datetime,
    win_start: datetime,
    win_end: datetime,
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    run = det_runs.get(m_key)
    if run is not None and run.get("init_dt") == syn_dt:
        window_grids = []
        for fxx, diag in run.get("steps", {}).items():
            vtime = run["init_dt"] + timedelta(hours=fxx)
            if win_start <= vtime < win_end:
                window_grids.append(_sanitize_2d(diag["snsq"], fill_val=0.0))
        if window_grids:
            return (
                np.asarray(run["lats"], dtype=np.float32),
                np.asarray(run["lons"], dtype=np.float32),
                np.maximum(0.0, np.max(np.stack(window_grids, axis=0), axis=0)),
            )

    start_fxx = max(0, int((win_start - syn_dt).total_seconds() // 3600))
    end_fxx = int((win_end - syn_dt).total_seconds() // 3600)
    step_grids = []
    ref_lats = ref_lons = None

    for fxx in range(start_fxx, end_fxx + 1):
        vtime = syn_dt + timedelta(hours=fxx)
        if not (win_start <= vtime < win_end):
            continue
        res = _try_grid_cached(model_name, products, syn_dt, fxx, member=None)
        if res is not None:
            glat, glon, gsnsq = res
            if ref_lats is None or ref_lons is None:
                ref_lats, ref_lons = glat, glon
            step_grids.append(_regrid_to_ref(glon, glat, gsnsq, ref_lons, ref_lats))

    if not step_grids or ref_lats is None or ref_lons is None:
        return None
    return ref_lats, ref_lons, np.maximum(0.0, np.max(np.stack(step_grids, axis=0), axis=0))


def build_refs_24hr_ensemble_windows(
    reference_dt: datetime,
    det_runs: dict[str, dict],
    step_offsets_hours: list[int] = ENSEMBLE_STEP_OFFSETS_HOURS,
    window_hours: int = ENSEMBLE_WINDOW_HOURS,
) -> list[dict]:
    """
    Build 24-hr ensemble windows (mean, max, exceedance probabilities) stepped every 6 hours
    up to +60h from reference_dt using current & lagged HRRR/RRFS plus REFS M01-M05.
    """
    syn_runs = synoptic_candidates(reference_dt, max_lookback_runs=max(LAG_OFFSETS_HOURS) // 6 + 1)
    syn_runs = [dt for dt in syn_runs if dt.hour in (0, 6, 12, 18)][: len(LAG_OFFSETS_HOURS)]

    windows_out: list[dict] = []

    for offset_hr in step_offsets_hours:
        win_start = reference_dt + timedelta(hours=offset_hr)
        win_end = win_start + timedelta(hours=window_hours)

        ref_lats = None
        ref_lons = None
        raw_entries: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
        member_labels: list[str] = []

        # 1. HRRR and RRFS across current & lagged synoptic runs
        for syn_dt in syn_runs:
            for m_key, m_model, m_prods in [
                ("hrrr", "hrrr", ["prs", "sfc"]),
                ("rrfs", "rrfs", ["prs", "prslev"]),
            ]:
                det_res = _det_window_max(det_runs, m_key, m_model, m_prods, syn_dt, win_start, win_end)
                if det_res is not None:
                    glat, glon, max_2d = det_res
                    if ref_lats is None or ref_lons is None:
                        ref_lats, ref_lons = glat, glon
                    raw_entries.append((glon, glat, max_2d))
                    member_labels.append(f"{m_model.upper()}_{syn_dt:%H}Z")

        # 2. REFS M01-M05 across current & lagged synoptic runs
        for syn_dt in syn_runs:
            for mem in REFS_MEMBERS:
                start_fxx = max(0, int((win_start - syn_dt).total_seconds() // 3600))
                end_fxx = int((win_end - syn_dt).total_seconds() // 3600)
                step_grids = []
                mem_lats = mem_lons = None

                for fxx in range(start_fxx, end_fxx + 1):
                    vtime = syn_dt + timedelta(hours=fxx)
                    if not (win_start <= vtime < win_end):
                        continue
                    res = None
                    for mdl, prods in [
                        ("rrfs", ["prslevnomads", "2dfldnomads", "prslev", "prs"]),
                        ("refs", ["prslev", "prs", "mean", "spread"]),
                    ]:
                        res = _try_grid_cached(mdl, prods, syn_dt, fxx, member=mem)
                        if res is not None:
                            break
                    if res is not None:
                        glat, glon, gsnsq = res
                        if ref_lats is None or ref_lons is None:
                            ref_lats, ref_lons = glat, glon
                        if mem_lats is None or mem_lons is None:
                            mem_lats, mem_lons = glat, glon
                        step_grids.append(_regrid_to_ref(glon, glat, gsnsq, mem_lons, mem_lats))

                if step_grids and mem_lats is not None and mem_lons is not None:
                    max_2d = np.maximum(0.0, np.max(np.stack(step_grids, axis=0), axis=0))
                    raw_entries.append((mem_lons, mem_lats, max_2d))
                    member_labels.append(f"REFS_{mem}_{syn_dt:%H}Z")

        if not raw_entries or ref_lats is None or ref_lons is None:
            print(f"[WARN] No ensemble members available for +{offset_hr:02d}h..+{offset_hr+window_hours:02d}h")
            continue

        aligned = [_regrid_to_ref(glon, glat, g, ref_lons, ref_lats) for glon, glat, g in raw_entries]
        stacked = np.stack(aligned, axis=0)

        ens_mean = np.mean(stacked, axis=0)
        ens_max = np.max(stacked, axis=0)
        probs = {
            thresh: np.mean((stacked > thresh).astype(np.float32), axis=0)
            for thresh in PROB_THRESHOLDS
        }

        print(
            f"[INFO] 24-hr window +{offset_hr:02d}h..+{offset_hr+window_hours:02d}h: "
            f"N={stacked.shape[0]} members -> {member_labels}"
        )

        windows_out.append(
            {
                "lats": ref_lats,
                "lons": ref_lons,
                "ens_mean": ens_mean,
                "ens_max": ens_max,
                "probs": probs,
                "n_members": stacked.shape[0],
                "member_labels": member_labels,
                "init_dt": reference_dt,
                "start_offset_hr": offset_hr,
                "end_offset_hr": offset_hr + window_hours,
                "valid_start": win_start,
                "valid_end": win_end,
            }
        )

    return windows_out
