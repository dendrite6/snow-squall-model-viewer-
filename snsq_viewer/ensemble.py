from datetime import datetime, timedelta
from herbie import Herbie
import numpy as np

from .config import LAG_OFFSETS_HOURS, PROB_THRESHOLDS, REFS_MEMBERS, synoptic_candidates
from .models import _open_forecast_dataset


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
    for prod in ["prslev", "mean", "spread"]:
        try:
            H = Herbie(
                date_str,
                model="refs",
                product=prod,
                member=member.lower(),
                fxx=fxx,
                priority=["aws", "nomads"],
                verbose=False,
            )
            if H.grib is None:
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
                np.asarray(ds["latitude"].values),
                np.asarray(ds["longitude"].values),
                np.asarray(diag["snsq"], dtype=float),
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

    Computes:
      - 24-hr ensemble mean SNSQ
      - 24-hr ensemble max SNSQ
      - Exceedance probabilities for >0.1, >0.5, >1.0, >2.0, >3.0, >4.0, >5.0
    """
    target_valid_end = target_valid_start + timedelta(hours=24)
    syn_runs = synoptic_candidates(reference_dt, max_lookback_runs=max(LAG_OFFSETS_HOURS) // 6 + 1)
    syn_runs = [dt for dt in syn_runs if dt.hour in (0, 6, 12, 18)][: len(LAG_OFFSETS_HOURS)]

    ref_lats = None
    ref_lons = None
    member_24hr_maxima: list[np.ndarray] = []
    member_labels: list[str] = []

    # 1. Include deterministic RRFS & HRRR synoptic runs (current + time-lagged)
    for m_key in ("rrfs", "hrrr"):
        run = det_runs.get(m_key)
        if not run:
            continue
        if ref_lats is None:
            ref_lats, ref_lons = run["lats"], run["lons"]
        window_grids = []
        for fxx, diag in run["steps"].items():
            vtime = run["init_dt"] + timedelta(hours=fxx)
            if target_valid_start <= vtime < target_valid_end:
                window_grids.append(diag["snsq"])
        if window_grids:
            member_24hr_maxima.append(np.nanmax(np.stack(window_grids, axis=0), axis=0))
            member_labels.append(f"{run['label']}_{run['init_dt']:%H}Z")

    # 2. Include REFS M01-M05 across current and previous time-lagged synoptic runs
    for syn_dt in syn_runs:
        for mem in REFS_MEMBERS:
            step_grids = []
            # Check hourly/3-hourly lead times whose valid time falls in the 24-hr window
            start_fxx = max(0, int((target_valid_start - syn_dt).total_seconds() // 3600))
            end_fxx = int((target_valid_end - syn_dt).total_seconds() // 3600)
            for fxx in range(start_fxx, end_fxx + 1):
                res = _try_refs_member_grid(syn_dt, mem, fxx)
                if res is not None:
                    glat, glon, gsnsq = res
                    if ref_lats is None:
                        ref_lats, ref_lons = glat, glon
                    if gsnsq.shape == ref_lats.shape:
                        step_grids.append(gsnsq)
            if step_grids:
                member_24hr_maxima.append(np.nanmax(np.stack(step_grids, axis=0), axis=0))
                member_labels.append(f"REFS_{mem}_{syn_dt:%H}Z")

    if not member_24hr_maxima or ref_lats is None or ref_lons is None:
        return None

    stacked = np.stack(member_24hr_maxima, axis=0)  # shape: (n_members, ny, nx)
    ens_mean = np.nanmean(stacked, axis=0)
    ens_max = np.nanmax(stacked, axis=0)

    probs = {
        thresh: np.nanmean((stacked > thresh).astype(float), axis=0)
        for thresh in PROB_THRESHOLDS
    }

    return {
        "lats": ref_lats,
        "lons": ref_lons,
        "ens_mean": ens_mean,
        "ens_max": ens_max,
        "probs": probs,
        "n_members": stacked.shape[0],
        "member_labels": member_labels,
        "valid_start": target_valid_start,
        "valid_end": target_valid_end,
    }
