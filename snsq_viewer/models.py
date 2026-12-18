from datetime import datetime, timedelta, timezone
import gc
from herbie import Herbie
import numpy as np

from .config import (
    DETERMINISTIC_MODELS,
    REFS_MEMBER_PRODUCTS,
    latest_synoptic_dt,
)
from .physics import (
    compute_snsq_and_diagnostics,
    compute_snsq_from_refs_datasets,
)

VAR_SEARCH_PATTERN = (
    "(TMP|RH|UGRD|VGRD|PRES|PRMSL|MSLMA):"
    "(surface|2 m above ground|10 m above ground|mean sea level|800 mb|850 mb|925 mb|700 mb)"
)

REFS_PRS_PATTERN = (
    "(TMP|RH|UGRD|VGRD):"
    "(surface|2 m above ground|10 m above ground|800 mb|850 mb|925 mb|700 mb)"
)

REFS_2D_PATTERN = (
    "(TMP|RH|UGRD|VGRD|PRES|PRMSL|MSLMA):"
    "(surface|2 m above ground|10 m above ground|mean sea level)"
)


def _to_list(obj):
    if obj is None:
        return []
    return obj if isinstance(obj, list) else [obj]


def _resolve_init_dt(model_key: str, explicit_init_dt: datetime | None = None) -> datetime:
    if explicit_init_dt is not None:
        dt = explicit_init_dt
        if dt.tzinfo is None:
            return dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)
    return latest_synoptic_dt(datetime.now(timezone.utc))


def _load_rrfs_det_step(init_dt: datetime, fxx: int):
    cfg = DETERMINISTIC_MODELS["rrfs"]
    date_str = init_dt.strftime("%Y-%m-%d %H:00")
    prs_prod, d2_prod = REFS_MEMBER_PRODUCTS[0], REFS_MEMBER_PRODUCTS[1]

    H_prs = H_2d = prs_ds = d2_ds = None
    try:
        H_prs = Herbie(
            date_str,
            model=cfg["herbie_model"],
            product=prs_prod,
            fxx=fxx,
            priority=cfg["priorities"],
            verbose=False,
        )
        H_2d = Herbie(
            date_str,
            model=cfg["herbie_model"],
            product=d2_prod,
            fxx=fxx,
            priority=cfg["priorities"],
            verbose=False,
        )
        if getattr(H_prs, "grib", None) is None or getattr(H_2d, "grib", None) is None:
            return None

        prs_ds = _to_list(H_prs.xarray(REFS_PRS_PATTERN, remove_grib=True))
        d2_ds = _to_list(H_2d.xarray(REFS_2D_PATTERN, remove_grib=True))
        if not prs_ds and not d2_ds:
            return None

        lats, lons, diag = compute_snsq_from_refs_datasets(prs_ds, d2_ds)
        return np.asarray(lats, dtype=np.float32), np.asarray(lons, dtype=np.float32), diag
    except Exception:
        return None
    finally:
        del prs_ds, d2_ds, H_prs, H_2d


def _load_det_step_fallback(model_key: str, init_dt: datetime, fxx: int):
    cfg = DETERMINISTIC_MODELS[model_key]
    date_str = init_dt.strftime("%Y-%m-%d %H:00")

    for prod in cfg["products"]:
        H = ds_list = None
        try:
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
                    lats = np.asarray(candidate["latitude"].values, dtype=np.float32)
                    lons = np.asarray(candidate["longitude"].values, dtype=np.float32)
                    return lats, lons, diag
                except Exception:
                    continue
        except Exception:
            continue
        finally:
            del ds_list, H
    return None


def _forecast_hours_for_model(model_key: str) -> list[int]:
    cfg = DETERMINISTIC_MODELS[model_key]
    max_fxx = int(cfg.get("max_fxx", 48))
    if model_key == "rrfs":
        # 3-hourly cadence for RRFS deterministic keeps runtime and memory bounded
        hours = list(range(0, max_fxx + 1, 3))
        if max_fxx not in hours:
            hours.append(max_fxx)
        return hours
    return list(range(0, max_fxx + 1))


def run_deterministic_model(
    model_key: str,
    explicit_init_dt: datetime | None = None,
) -> dict | None:
    if model_key not in DETERMINISTIC_MODELS:
        raise ValueError(f"Unknown deterministic model: {model_key}")

    cfg = DETERMINISTIC_MODELS[model_key]
    init_dt = _resolve_init_dt(model_key, explicit_init_dt=explicit_init_dt)
    fxx_list = _forecast_hours_for_model(model_key)

    steps: dict[int, dict] = {}
    ref_lats = ref_lons = None

    for fxx in fxx_list:
        loaded = None
        if model_key == "rrfs":
            loaded = _load_rrfs_det_step(init_dt, fxx)
        if loaded is None:
            loaded = _load_det_step_fallback(model_key, init_dt, fxx)
        if loaded is None:
            continue

        lats, lons, diag = loaded
        if ref_lats is None or ref_lons is None:
            ref_lats, ref_lons = lats, lons
        steps[fxx] = diag

        if fxx % 12 == 0:
            raw = np.asarray(diag.get("snsq", 0.0), dtype=np.float32)
            print(
                f"[INFO] {cfg['label']} {init_dt:%Y-%m-%d %H}Z F{fxx:03d}: "
                f"max_snsq={float(np.nanmax(raw)):.2f}",
                flush=True,
            )
        gc.collect()

    if not steps or ref_lats is None or ref_lons is None:
        print(f"[WARN] No deterministic steps retrieved for {cfg['label']} ({init_dt:%Y-%m-%d %H}Z).", flush=True)
        return None

    return {
        "model_key": model_key,
        "label": cfg["label"],
        "init_dt": init_dt,
        "valid_end": init_dt + timedelta(hours=max(steps.keys())),
        "lats": ref_lats,
        "lons": ref_lons,
        "steps": steps,
    }
