from collections import OrderedDict
from datetime import datetime, timedelta
import gc
from herbie import Herbie
import numpy as np

from .config import (
    DETERMINISTIC_MODELS,
    ENSEMBLE_STEP_OFFSETS_HOURS,
    ENSEMBLE_WINDOW_HOURS,
    PROB_THRESHOLDS,
    REFS_MEMBER_PRODUCTS,
    REFS_MEMBERS,
    latest_synoptic_dt,
)

_GRID_CACHE: dict[tuple, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None] = {}
_NN_INDEX_CACHE: OrderedDict[tuple, np.ndarray] = OrderedDict()
_NN_CACHE_MAX_ENTRIES = 64


def clear_ensemble_caches(clear_nn: bool = False) -> None:
    _GRID_CACHE.clear()
    if clear_nn:
        _NN_INDEX_CACHE.clear()
    gc.collect()


def _sanitize_2d(arr: np.ndarray, fill_val: float = 0.0) -> np.ndarray:
    out = np.asarray(arr, dtype=np.float32)
    while out.ndim > 2:
        out = out[0]
    return np.nan_to_num(out, nan=fill_val, posinf=fill_val, neginf=fill_val)


def _to_list(obj):
    if obj is None:
        return []
    return obj if isinstance(obj, list) else [obj]


def _regrid_to_ref(
    src_lons: np.ndarray,
    src_lats: np.ndarray,
    src_grid: np.ndarray,
    dst_lons: np.ndarray,
    dst_lats: np.ndarray,
    fill_val: float = 0.0,
) -> np.ndarray:
    src_arr = _sanitize_2d(src_grid, fill_val=fill_val)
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
    if nn_idx is not None:
        _NN_INDEX_CACHE.move_to_end(cache_key)
    else:
        nn_idx = np.empty(dst_lat_f.shape, dtype=np.int64)
        chunk = 2000
        for start in range(0, dst_lat_f.size, chunk):
            end = min(start + chunk, dst_lat_f.size)
            d2 = (src_lat_f[:, None] - dst_lat_f[None, start:end]) ** 2 + (
                src_lon_f[:, None] - dst_lon_f[None, start:end]
            ) ** 2
            nn_idx[start:end] = np.argmin(d2, axis=0)
        _NN_INDEX_CACHE[cache_key] = nn_idx
        while len(_NN_INDEX_CACHE) > _NN_CACHE_MAX_ENTRIES:
            _NN_INDEX_CACHE.popitem(last=False)

    out = src_arr.ravel()[nn_idx].reshape(dst_lats.shape)
    return _sanitize_2d(out, fill_val=fill_val)


def _primary_member(member: str | int) -> int | str:
    if isinstance(member, int):
        return member
    digits = "".join(ch for ch in str(member) if ch.isdigit())
    if digits:
        return int(digits)
    return str(member).lower()


def _try_refs_member_grid_cached(
    init_dt: datetime,
    fxx: int,
    member: str | int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
    from .physics import compute_snsq_from_refs_datasets

    mem_int = _primary_member(member)
    cache_key = ("refs_merged", init_dt.strftime("%Y%m%d%H"), int(fxx), mem_int)
    if cache_key in _GRID_CACHE:
        return _GRID_CACHE[cache_key]

    date_str = init_dt.strftime("%Y-%m-%d %H:00")
    H_prs = H_2d = prs_ds = d2_ds = None
    try:
        H_prs = Herbie(
            date_str,
            model="rrfs",
            product=REFS_MEMBER_PRODUCTS[0],
            member=mem_int,
            fxx=fxx,
            priority=["aws", "nomads"],
            verbose=False,
        )
        H_2d = Herbie(
            date_str,
            model="rrfs",
            product=REFS_MEMBER_PRODUCTS[1],
            member=mem_int,
            fxx=fxx,
            priority=["aws", "nomads"],
            verbose=False,
        )
        if getattr(H_prs, "grib", None) is None or getattr(H_2d, "grib", None) is None:
            _GRID_CACHE[cache_key] = None
            return None

        prs_ds = _to_list(
            H_prs.xarray(
                "(TMP|RH|UGRD|VGRD):(surface|2 m above ground|10 m above ground|800 mb|850 mb|925 mb|700 mb)",
                remove_grib=True,
            )
        )
        d2_ds = _to_list(
            H_2d.xarray(
                "(TMP|RH|UGRD|VGRD|PRES|PRMSL|MSLMA):(surface|2 m above ground|10 m above ground|mean sea level)",
                remove_grib=True,
            )
        )

        lats, lons, diag = compute_snsq_from_refs_datasets(prs_ds, d2_ds)
        valid_mask = ~np.ma.getmaskarray(diag["snsq_masked"])
        result = (
            np.asarray(lats, dtype=np.float32),
            np.asarray(lons, dtype=np.float32),
            _sanitize_2d(diag["snsq"], fill_val=0.0),
            np.asarray(valid_mask, dtype=bool),
        )
        _GRID_CACHE[cache_key] = result
        return result
    except Exception:
        _GRID_CACHE[cache_key] = None
        return None
    finally:
        del prs_ds, d2_ds, H_prs, H_2d


def _try_det_grid_cached(
    m_key: str,
    syn_dt: datetime,
    fxx: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
    from .models import VAR_SEARCH_PATTERN, _load_rrfs_det_step
    from .physics import compute_snsq_and_diagnostics

    cfg = DETERMINISTIC_MODELS.get(m_key)
    if cfg is None or fxx > int(cfg.get("max_fxx", 84)):
        return None

    cache_key = ("det_snsq", m_key, syn_dt.strftime("%Y%m%d%H"), int(fxx))
    if cache_key in _GRID_CACHE:
        return _GRID_CACHE[cache_key]

    if m_key == "rrfs":
        loaded = _load_rrfs_det_step(syn_dt, fxx)
        if loaded is not None:
            lats, lons, diag = loaded
            valid_mask = ~np.ma.getmaskarray(diag["snsq_masked"])
            res = (
                np.asarray(lats, dtype=np.float32),
                np.asarray(lons, dtype=np.float32),
                _sanitize_2d(diag["snsq"], fill_val=0.0),
                np.asarray(valid_mask, dtype=bool),
            )
            _GRID_CACHE[cache_key] = res
            return res

    date_str = syn_dt.strftime("%Y-%m-%d %H:00")
    H = ds_list = None
    try:
        for prod in cfg["products"]:
            H = Herbie(
                date_str,
                model=cfg["herbie_model"],
                product=prod,
                fxx=fxx,
                priority=cfg["priorities"],
                verbose=False,
            )
            if getattr(H, "grib", None) is None:
                continue
            ds_list = _to_list(H.xarray(VAR_SEARCH_PATTERN, remove_grib=True))
            for candidate in ds_list:
                if candidate is None or "latitude" not in candidate or "longitude" not in candidate:
                    continue
                try:
                    diag = compute_snsq_and_diagnostics(candidate)
                    valid_mask = ~np.ma.getmaskarray(diag["snsq_masked"])
                    result = (
                        np.asarray(candidate["latitude"].values, dtype=np.float32),
                        np.asarray(candidate["longitude"].values, dtype=np.float32),
                        _sanitize_2d(diag["snsq"], fill_val=0.0),
                        np.asarray(valid_mask, dtype=bool),
                    )
                    _GRID_CACHE[cache_key] = result
                    return result
                except Exception:
                    continue
    except Exception:
        pass
    finally:
        del ds_list, H

    _GRID_CACHE[cache_key] = None
    return None


def _det_window_max(
    det_runs: dict[str, dict],
    m_key: str,
    syn_dt: datetime,
    win_start: datetime,
    win_end: datetime,
    fetch_fallback: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
    run = det_runs.get(m_key)
    if run is not None and run.get("init_dt") == syn_dt:
        window_grids = []
        window_valid = []
        for fxx, diag in run.get("steps", {}).items():
            vtime = run["init_dt"] + timedelta(hours=fxx)
            if win_start <= vtime < win_end:
                grid = _sanitize_2d(diag["snsq"], fill_val=0.0)
                valid = (
                    ~np.ma.getmaskarray(diag["snsq_masked"])
                    if "snsq_masked" in diag
                    else np.ones(grid.shape, dtype=bool)
                )
                window_grids.append(grid)
                window_valid.append(np.asarray(valid, dtype=bool))
        if window_grids:
            max_2d = np.maximum(0.0, np.max(np.stack(window_grids, axis=0), axis=0))
            any_valid = np.logical_or.reduce(window_valid)
            return (
                np.asarray(run["lats"], dtype=np.float32),
                np.asarray(run["lons"], dtype=np.float32),
                max_2d,
                any_valid,
            )

    if not fetch_fallback:
        return None

    start_fxx = max(0, int((win_start - syn_dt).total_seconds() // 3600))
    end_fxx = int((win_end - syn_dt).total_seconds() // 3600)
    step_grids = []
    step_valids = []
    ref_lats = ref_lons = None

    for fxx in range(start_fxx, end_fxx + 1):
        vtime = syn_dt + timedelta(hours=fxx)
        if not (win_start <= vtime < win_end):
            continue
        res = _try_det_grid_cached(m_key, syn_dt, fxx)
        if res is None:
            continue
        glat, glon, gsnsq, gvalid = res
        if ref_lats is None or ref_lons is None:
            ref_lats, ref_lons = glat, glon
        step_grids.append(_regrid_to_ref(glon, glat, gsnsq, ref_lons, ref_lats))
        step_valids.append(
            _regrid_to_ref(glon, glat, gvalid.astype(np.float32), ref_lons, ref_lats) > 0.5
        )

    if not step_grids or ref_lats is None or ref_lons is None:
        return None
    return (
        ref_lats,
        ref_lons,
        np.maximum(0.0, np.max(np.stack(step_grids, axis=0), axis=0)),
        np.logical_or.reduce(step_valids),
    )


def build_refs_24hr_ensemble_windows(
    reference_dt: datetime,
    det_runs: dict[str, dict],
    step_offsets_hours: list[int] = ENSEMBLE_STEP_OFFSETS_HOURS,
    window_hours: int = ENSEMBLE_WINDOW_HOURS,
    members: list[str] | None = None,
    include_deterministic: bool = True,
) -> list[dict]:
    """
    Build 24-hr 7-member ensemble windows (HRRR + RRFS + REFS M01-M05) for the current
    synoptic cycle (no time lagging).
    """
    current_syn_dt = latest_synoptic_dt(reference_dt)
    active_members = members if members is not None else REFS_MEMBERS
    windows_out: list[dict] = []

    for offset_hr in step_offsets_hours:
        win_start = reference_dt + timedelta(hours=offset_hr)
        win_end = win_start + timedelta(hours=window_hours)
        print(
            f"[INFO] Starting 24-hr ensemble window +{offset_hr:02d}h..+{offset_hr+window_hours:02d}h "
            f"(current cycle {current_syn_dt:%Y-%m-%d %H}Z only)",
            flush=True,
        )

        ref_lats = None
        ref_lons = None
        raw_entries: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
        member_labels: list[str] = []

        if include_deterministic:
            for m_key, m_model in [("hrrr", "HRRR"), ("rrfs", "RRFS")]:
                det_res = _det_window_max(
                    det_runs, m_key, current_syn_dt, win_start, win_end, fetch_fallback=True
                )
                if det_res is not None:
                    glat, glon, max_2d, valid_2d = det_res
                    if ref_lats is None or ref_lons is None:
                        ref_lats, ref_lons = glat, glon
                    raw_entries.append((glon, glat, max_2d, valid_2d))
                    member_labels.append(f"{m_model}_{current_syn_dt:%H}Z")
                    print(
                        f"[INFO] Window +{offset_hr:02d}h..+{offset_hr+window_hours:02d}h: added {m_model}_{current_syn_dt:%H}Z",
                        flush=True,
                    )

        for mem in active_members:
            print(
                f"[INFO] Window +{offset_hr:02d}h..+{offset_hr+window_hours:02d}h: fetching REFS {mem}...",
                flush=True,
            )
            start_fxx = max(1, int((win_start - current_syn_dt).total_seconds() // 3600))
            end_fxx = int((win_end - current_syn_dt).total_seconds() // 3600)
            step_grids = []
            step_valids = []
            mem_lats = mem_lons = None

            for idx, fxx in enumerate(range(start_fxx, end_fxx + 1), start=1):
                vtime = current_syn_dt + timedelta(hours=fxx)
                if not (win_start <= vtime < win_end):
                    continue
                res = _try_refs_member_grid_cached(current_syn_dt, fxx, mem)
                if res is not None:
                    glat, glon, gsnsq, gvalid = res
                    if ref_lats is None or ref_lons is None:
                        ref_lats, ref_lons = glat, glon
                    if mem_lats is None or mem_lons is None:
                        mem_lats, mem_lons = glat, glon
                    step_grids.append(_regrid_to_ref(glon, glat, gsnsq, mem_lons, mem_lats))
                    step_valids.append(
                        _regrid_to_ref(glon, glat, gvalid.astype(np.float32), mem_lons, mem_lats) > 0.5
                    )
                if idx % 6 == 0:
                    print(
                        f"[INFO] Window +{offset_hr:02d}h..+{offset_hr+window_hours:02d}h: "
                        f"REFS {mem} progress f{fxx:02d} ({len(step_grids)} valid so far)",
                        flush=True,
                    )

            if step_grids and mem_lats is not None and mem_lons is not None:
                max_2d = np.maximum(0.0, np.max(np.stack(step_grids, axis=0), axis=0))
                valid_2d = np.logical_or.reduce(step_valids)
                raw_entries.append((mem_lons, mem_lats, max_2d, valid_2d))
                member_labels.append(f"REFS_{mem}_{current_syn_dt:%H}Z")
                print(
                    f"[INFO] Window +{offset_hr:02d}h..+{offset_hr+window_hours:02d}h: REFS {mem} added ({len(step_grids)} steps)",
                    flush=True,
                )
            else:
                print(
                    f"[INFO] Window +{offset_hr:02d}h..+{offset_hr+window_hours:02d}h: REFS {mem} had no steps",
                    flush=True,
                )
            del step_grids, step_valids
            gc.collect()

        if not raw_entries or ref_lats is None or ref_lons is None:
            print(
                f"[WARN] No ensemble members available for +{offset_hr:02d}h..+{offset_hr+window_hours:02d}h",
                flush=True,
            )
            clear_ensemble_caches(clear_nn=False)
            continue

        aligned = [_regrid_to_ref(glon, glat, g, ref_lons, ref_lats) for glon, glat, g, _ in raw_entries]
        aligned_valid = [
            _regrid_to_ref(glon, glat, v.astype(np.float32), ref_lons, ref_lats) > 0.5
            for glon, glat, _, v in raw_entries
        ]
        stacked = np.stack(aligned, axis=0)
        any_valid_member = np.logical_or.reduce(np.stack(aligned_valid, axis=0), axis=0)

        ens_mean = np.ma.masked_where(~any_valid_member, np.mean(stacked, axis=0))
        ens_max = np.ma.masked_where(~any_valid_member, np.max(stacked, axis=0))
        probs = {
            thresh: np.ma.masked_where(
                ~any_valid_member, np.mean((stacked > thresh).astype(np.float32), axis=0)
            )
            for thresh in PROB_THRESHOLDS
        }

        print(
            f"[INFO] Completed 24-hr window +{offset_hr:02d}h..+{offset_hr+window_hours:02d}h: "
            f"N={stacked.shape[0]} members -> {member_labels}",
            flush=True,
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

        del raw_entries, aligned, aligned_valid, stacked
        clear_ensemble_caches(clear_nn=False)

    return windows_out
