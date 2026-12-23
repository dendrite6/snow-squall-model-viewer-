from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any

from herbie import Herbie
import numpy as np

from snsq_viewer.config import DETERMINISTIC_MODELS, REFS_MEMBER_PRODUCTS, latest_synoptic_dt
from snsq_viewer.physics import (
    compute_snsq_and_diagnostics,
    compute_snsq_from_hrrr_datasets,
    compute_snsq_from_refs_datasets,
)

HRRR_LEVEL_FILTER = (
    r"(surface|2 m above ground|10 m above ground|mean sea level|800 mb|850 mb|925 mb)"
)
VAR_SEARCH_PATTERN = rf"(TMP|RH|UGRD|VGRD|PRES|MSLMA):{HRRR_LEVEL_FILTER}"
HRRR_PRS_PATTERN = (
    r"(TMP|RH|UGRD|VGRD):(?:800 mb|850 mb|925 mb|2 m above ground|10 m above ground)"
)
HRRR_SFC_PATTERN = (
    r"(TMP|RH|UGRD|VGRD|PRES|MSLMA):"
    r"(?:surface|2 m above ground|10 m above ground|mean sea level)"
)
REFS_PRS_PATTERN = (
    r"(TMP|RH|UGRD|VGRD|HGT):"
    r"(?:surface|2 m above ground|10 m above ground|1000 mb|950 mb|925 mb|900 mb|850 mb|800 mb)"
)
REFS_2D_PATTERN = (
    r"(TMP|RH|UGRD|VGRD|PRES|MSLMA):"
    r"(?:surface|2 m above ground|10 m above ground|mean sea level)"
)

RRFS_PRODUCT_PAIRS: tuple[tuple[str, str], ...] = (
    (REFS_MEMBER_PRODUCTS[0], REFS_MEMBER_PRODUCTS[1]),
    ("prslev", "2dfld"),
)


def _to_list(x: Any) -> list[Any]:
    if x is None:
        return []
    return x if isinstance(x, list) else [x]


def _extract_mslp_hpa(datasets: list[Any]) -> np.ndarray | None:
    for ds in datasets:
        if ds is None:
            continue
        for key in ("mslma", "prmsl", "mslet"):
            if key in ds:
                arr = np.asarray(ds[key].values, dtype=np.float32)
                while arr.ndim > 2:
                    arr = arr[0]
                if np.any(np.isfinite(arr)):
                    return (arr / 100.0 if np.nanmean(arr) > 2000.0 else arr).astype(np.float32)
    return None


def _load_hrrr_det_step(init_dt: datetime, fxx: int):
    cfg = DETERMINISTIC_MODELS["hrrr"]
    date_str = init_dt.strftime("%Y-%m-%d %H:00")
    priorities = cfg["priorities"]

    H_prs = H_sfc = prs_ds = sfc_ds = None
    try:
        H_prs = Herbie(
            date_str,
            model=cfg["herbie_model"],
            product="prs",
            fxx=fxx,
            priority=priorities,
            verbose=False,
        )
        H_sfc = Herbie(
            date_str,
            model=cfg["herbie_model"],
            product="sfc",
            fxx=fxx,
            priority=priorities,
            verbose=False,
        )
        prs_ds = (
            _to_list(H_prs.xarray(HRRR_PRS_PATTERN, remove_grib=True))
            if getattr(H_prs, "grib", None) is not None
            else []
        )
        sfc_ds = (
            _to_list(H_sfc.xarray(HRRR_SFC_PATTERN, remove_grib=True))
            if getattr(H_sfc, "grib", None) is not None
            else []
        )
        if not prs_ds and not sfc_ds:
            print(f"[WARN] HRRR F{fxx:03d}: missing prs and sfc datasets.", flush=True)
            return None

        lats, lons, diag = compute_snsq_from_hrrr_datasets(prs_ds, sfc_ds)
        mslp = _extract_mslp_hpa(sfc_ds + prs_ds)
        if mslp is not None and "mslp_hpa" not in diag:
            diag["mslp_hpa"] = mslp
        raw = np.asarray(diag.get("snsq", 0.0), dtype=np.float32)
        if not np.any(np.isfinite(raw)):
            return None
        return np.asarray(lats, dtype=np.float32), np.asarray(lons, dtype=np.float32), diag
    except Exception as exc:
        print(f"[WARN] HRRR F{fxx:03d} merged load failed ({type(exc).__name__}: {exc})", flush=True)
        return None
    finally:
        del prs_ds, sfc_ds, H_prs, H_sfc


def _load_rrfs_det_step(init_dt: datetime, fxx: int):
    cfg = DETERMINISTIC_MODELS["rrfs"]
    date_str = init_dt.strftime("%Y-%m-%d %H:00")
    priorities = cfg["priorities"]

    for prs_prod, d2_prod in RRFS_PRODUCT_PAIRS:
        H_prs = H_2d = prs_ds = d2_ds = None
        try:
            H_prs = Herbie(
                date_str,
                model=cfg["herbie_model"],
                product=prs_prod,
                fxx=fxx,
                priority=priorities,
                verbose=False,
            )
            H_2d = Herbie(
                date_str,
                model=cfg["herbie_model"],
                product=d2_prod,
                fxx=fxx,
                priority=priorities,
                verbose=False,
            )
            if getattr(H_prs, "grib", None) is None or getattr(H_2d, "grib", None) is None:
                continue

            prs_ds = _to_list(H_prs.xarray(REFS_PRS_PATTERN, remove_grib=True))
            d2_ds = _to_list(H_2d.xarray(REFS_2D_PATTERN, remove_grib=True))
            if not prs_ds and not d2_ds:
                continue

            lats, lons, diag = compute_snsq_from_refs_datasets(prs_ds, d2_ds)
            mslp = _extract_mslp_hpa(d2_ds + prs_ds)
            if mslp is not None and "mslp_hpa" not in diag:
                diag["mslp_hpa"] = mslp
            raw = np.asarray(diag.get("snsq", 0.0), dtype=np.float32)
            if np.any(np.isfinite(raw)):
                return np.asarray(lats, dtype=np.float32), np.asarray(lons, dtype=np.float32), diag
        except Exception as exc:
            print(
                f"[WARN] RRFS F{fxx:03d} ({prs_prod}+{d2_prod}) failed ({type(exc).__name__}: {exc})",
                flush=True,
            )
        finally:
            del prs_ds, d2_ds, H_prs, H_2d

    return None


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
            for ds in ds_list:
                if ds is None or "latitude" not in ds or "longitude" not in ds:
                    continue
                try:
                    diag = compute_snsq_and_diagnostics(ds)
                    mslp = _extract_mslp_hpa([ds])
                    if mslp is not None and "mslp_hpa" not in diag:
                        diag["mslp_hpa"] = mslp
                    lats = np.asarray(ds["latitude"].values, dtype=np.float32)
                    lons = np.asarray(ds["longitude"].values, dtype=np.float32)
                    lons = np.where(lons > 180.0, lons - 360.0, lons).astype(np.float32)
                    return lats, lons, diag
                except Exception:
                    continue
        except Exception as exc:
            print(f"[WARN] {model_key.upper()} {prod} F{fxx:03d} fallback failed: {exc}", flush=True)
        finally:
            del ds_list, H
    return None


def load_deterministic_step(model_key: str, init_dt: datetime, fxx: int):
    if model_key == "hrrr":
        res = _load_hrrr_det_step(init_dt, fxx)
        if res is not None:
            return res
    elif model_key == "rrfs":
        res = _load_rrfs_det_step(init_dt, fxx)
        if res is not None:
            return res
    return _load_det_step_fallback(model_key, init_dt, fxx)


def run_deterministic_model(
    model_key: str,
    explicit_init_dt: datetime | None = None,
    reference_dt: datetime | None = None,
    forecast_hours: list[int] | None = None,
) -> dict | None:
    cfg = DETERMINISTIC_MODELS.get(model_key)
    if cfg is None:
        return None

    if explicit_init_dt is not None:
        init_dt = (
            explicit_init_dt.astimezone(timezone.utc).replace(tzinfo=None)
            if explicit_init_dt.tzinfo
            else explicit_init_dt
        )
    else:
        ref_dt = reference_dt if reference_dt is not None else datetime.now(timezone.utc)
        ref_utc = ref_dt.astimezone(timezone.utc) if ref_dt.tzinfo else ref_dt.replace(tzinfo=timezone.utc)
        init_dt = latest_synoptic_dt(ref_utc).replace(tzinfo=None)

    max_fxx = int(cfg.get("max_fxx", 84))
    step_hours = int(cfg.get("step_hours", 3))

    if forecast_hours is None:
        fxx_list = list(range(0, max_fxx + 1, step_hours))
    else:
        fxx_list = [int(f) for f in forecast_hours if 0 <= int(f) <= max_fxx]

    steps: dict[int, dict] = {}
    ref_lats = ref_lons = None

    for fxx in fxx_list:
        print(f"[INFO] {model_key.upper()} F{fxx:03d}...", flush=True)
        loaded = load_deterministic_step(model_key, init_dt, fxx)
        if loaded is None:
            continue
        lats, lons, diag = loaded
        if ref_lats is None or ref_lons is None:
            ref_lats = np.asarray(lats, dtype=np.float32)
            ref_lons = np.asarray(lons, dtype=np.float32)
        steps[fxx] = diag
        raw = np.asarray(diag.get("snsq", 0.0), dtype=np.float32)
        print(
            f"[INFO] {model_key.upper()} F{fxx:03d} ok (max_snsq={np.nanmax(raw):.3f})",
            flush=True,
        )

    if not steps or ref_lats is None or ref_lons is None:
        print(f"[WARN] {model_key.upper()} {init_dt:%Y-%m-%d %H}Z: no valid forecast steps.", flush=True)
        return None

    label = str(cfg.get("label", model_key.upper()))
    max_fxx_loaded = max(steps.keys())
    return {
        "model": model_key,
        "model_key": model_key,
        "label": label,
        "init_dt": init_dt,
        "valid_end": init_dt + timedelta(hours=max_fxx_loaded),
        "lats": ref_lats,
        "lons": ref_lons,
        "steps": steps,
    }
