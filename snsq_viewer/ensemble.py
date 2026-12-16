from datetime import datetime, timedelta
from herbie import Herbie
import numpy as np

from .config import LAG_OFFSETS_HOURS, PROB_THRESHOLDS, REFS_MEMBERS, synoptic_candidates


def _sanitize_2d(arr: np.ndarray, fill_val: float = 0.0) -> np.ndarray:
    out = np.asarray(arr, dtype=float)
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

    src_lat_f = np.asarray(src_lats, dtype=float).ravel()
    src_lon_f = np.asarray(src_lons, dtype=float).ravel()
    dst_lat_f = np.asarray(dst_lats, dtype=float).ravel()
    dst_lon_f = np.asarray(dst_lons, dtype=float).ravel()
    src_vals = src_arr.ravel()

    out = np.zeros(dst_lat_f.shape, dtype=float)
    chunk = 2000
    for start in range(0, dst_lat_f.size, chunk):
        end = min(start + chunk, dst_lat_f.size)
        d2 = (src_lat_f[:, None] - dst_lat_f[None, start:end]) ** 2 + (
            src_lon_f[:, None] - dst_lon_f[None, start:end]
        ) ** 2
        out[start:end] = src_vals[np.argmin(d2, axis=0)]
    return _sanitize_2d(out.reshape(dst_lats.shape), fill_val=0.0)


def _try_refs_member_grid(
    init_dt: datetime,
    member: str,
    fxx: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """
    Attempt to retrieve a REFS member (M01-M05) SNSQ grid via Herbie.
    Returns (lats, lons, snsq_2d) or None if unavailable in the active archive.
    """
    from .physics import compute_snsq_and_diagnostics

    date_str = init_dt.strftime("%Y-%m-%d %H:00")
    for prod in ["prslev", "prs", "mean", "spread"]:
        try:
            H = Herbie(
                date_str,
                model="refs",
                product=prod,
                member=member.lower(),
                fxx=fxx,
                priority=["aws", "nomads", "google"],
                verbose=False,
            )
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
            return (
                np.asarray(ds["latitude"].values, dtype=float),
                np.asarray(ds["longitude"].values, dtype=float),
                _sanitize_2d(diag["snsq"], fill_val=0.0),
            )
        except Exception:
            continue
    return None


def build_refs_24hr_ensemble(
    reference_dt: datetime,
    det_runs: dict[str, dict],
    target_valid_start: datetime,
) -> dict | None:
    """
    Assemble a 24-hr ensemble over [target_valid_start, target_valid_start + 24h)
    combining REFS members M01-M05, RRFS, and HRRR across synoptic initialization
    times (including previous time-lagged synoptic runs).
    """
    target_valid_end = target_valid_start + timedelta(hours=24)
    syn_runs = synoptic_candidates(reference_dt, max_lookback_runs=max(LAG_OFFSETS_HOURS) // 6 + 1)
    syn_runs = [dt for dt in syn_runs if dt.hour in (0, 6, 12, 18)][: len(LAG_OFFSETS_HOURS)]

    ref_lats = None
    ref_lons = None
    raw_entries: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    member_labels: list[str] = []

    # 1. Include deterministic RRFS & HRRR synoptic runs in the 24-hr window
    for m_key in ("rrfs", "hrrr"):
        run = det_runs.get(m_key)
        if not run:
            continue
        if ref_lats is None:
            ref_lats, ref_lons = np.asarray(run["lats"], dtype=float), np.asarray(run["lons"], dtype=float)
        window_grids = []
        for fxx, diag in run["steps"].items():
            vtime = run["init_dt"] + timedelta(hours=fxx)
            if target_valid_start <= vtime < target_valid_end:
                window_grids.append(_sanitize_2d(diag["snsq"], fill_val=0.0))
        if window_grids:
            max_2d = np.maximum(0.0, np.max(np.stack(window_grids, axis=0), axis=0))
            raw_entries.append((np.asarray(run["lons"], dtype=float), np.asarray(run["lats"], dtype=float), max_2d))
            member_labels.append(f"{run['label']}_{run['init_dt']:%H}Z")

    # 2. Include REFS M01-M05 across current and previous time-lagged synoptic runs
    for syn_dt in syn_runs:
        for mem in REFS_MEMBERS:
            step_grids = []
            start_fxx = max(0, int((target_valid_start - syn_dt).total_seconds() // 3600))
            end_fxx = int((target_valid_end - syn_dt).total_seconds() // 3600)
            mem_lats = mem_lons = None
            for fxx in range(start_fxx, end_fxx + 1):
                res = _try_refs_member_grid(syn_dt, mem, fxx)
                if res is not None:
                    glat, glon, gsnsq = res
                    if ref_lats is None:
                        ref_lats, ref_lons = glat, glon
                    if mem_lats is None:
                        mem_lats, mem_lons = glat, glon
                    step_grids.append(_regrid_to_ref(glon, glat, gsnsq, mem_lons, mem_lats))
            if step_grids and mem_lats is not None and mem_lons is not None:
                max_2d = np.maximum(0.0, np.max(np.stack(step_grids, axis=0), axis=0))
                raw_entries.append((mem_lons, mem_lats, max_2d))
                member_labels.append(f"REFS_{mem}_{syn_dt:%H}Z")

    if not raw_entries or ref_lats is None or ref_lons is None:
        return None

    aligned = [_regrid_to_ref(glon, glat, g, ref_lons, ref_lats) for glon, glat, g in raw_entries]
    stacked = np.stack(aligned, axis=0)  # shape: (n_members, ny, nx)

    ens_mean = np.mean(stacked, axis=0)
    ens_max = np.max(stacked, axis=0)
    ens_min = np.min(stacked, axis=0)

    probs = {
        thresh: np.mean((stacked > thresh).astype(float), axis=0)
        for thresh in PROB_THRESHOLDS
    }

    print(f"REFS 24-hr ensemble assembled with N={stacked.shape[0]} members: {member_labels}")

    return {
        "lats": ref_lats,
        "lons": ref_lons,
        "ens_mean": ens_mean,
        "ens_max": ens_max,
        "ens_min": ens_min,
        "probs": probs,
        "n_members": stacked.shape[0],
        "member_labels": member_labels,
        "valid_start": target_valid_start,
        "valid_end": target_valid_end,
    }
