from __future__ import annotations

import logging
import warnings
from datetime import datetime
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np
import xarray as xr
from herbie import Herbie

logger = logging.getLogger(__name__)

HRRR_SFC_FILTERS: List[Dict[str, Any]] = [
    {"shortName": "2t", "typeOfLevel": "heightAboveGround", "level": 2},
    {"shortName": "10u", "typeOfLevel": "heightAboveGround", "level": 10},
    {"shortName": "10v", "typeOfLevel": "heightAboveGround", "level": 10},
    {"shortName": "gust", "typeOfLevel": "surface"},
    {"shortName": "vis", "typeOfLevel": "surface"},
    {"shortName": "prate", "typeOfLevel": "surface"},
    {"shortName": "cape", "typeOfLevel": "surface"},
]

HRRR_PRS_FILTERS: List[Dict[str, Any]] = [
    {"shortName": "r", "typeOfLevel": "isobaricInhPa"},
    {"shortName": "t", "typeOfLevel": "isobaricInhPa"},
    {"shortName": "u", "typeOfLevel": "isobaricInhPa"},
    {"shortName": "v", "typeOfLevel": "isobaricInhPa"},
]

RRFS_PRS_FILTERS: List[Dict[str, Any]] = [
    {"shortName": "r", "typeOfLevel": "isobaricInhPa"},
    {"shortName": "t", "typeOfLevel": "isobaricInhPa"},
    {"shortName": "u", "typeOfLevel": "isobaricInhPa"},
    {"shortName": "v", "typeOfLevel": "isobaricInhPa"},
]

RRFS_2D_FILTERS: List[Dict[str, Any]] = [
    {"shortName": "2t"},
    {"shortName": "10u"},
    {"shortName": "10v"},
    {"shortName": "gust"},
    {"shortName": "vis"},
    {"shortName": "prate"},
    {"shortName": "cape"},
]


def _normalize_var_name(name: str) -> str:
    aliases = {
        "t2m": "t2m",
        "2t": "t2m",
        "u10": "u10",
        "10u": "u10",
        "v10": "v10",
        "10v": "v10",
        "gust": "gust",
        "i10fg": "gust",
        "vis": "vis",
        "prate": "prate",
        "cape": "cape",
        "r": "rh",
        "gh": "gh",
        "t": "t_prs",
        "u": "u_prs",
        "v": "v_prs",
    }
    return aliases.get(name.lower(), name)


def _safe_xarray_list(raw: Any) -> List[xr.Dataset]:
    if raw is None:
        return []
    if isinstance(raw, xr.Dataset):
        return [raw]
    if isinstance(raw, (list, tuple)):
        out: List[xr.Dataset] = []
        for item in raw:
            out.extend(_safe_xarray_list(item))
        return out
    return []


def _extract_2d_fields(
    datasets: Iterable[xr.Dataset],
    *,
    prefix: str,
    target_shape: Optional[Tuple[int, int]] = None,
) -> Dict[str, np.ndarray]:
    merged: Dict[str, np.ndarray] = {}
    for idx, ds in enumerate(datasets):
        for var_name, da in ds.data_vars.items():
            arr = np.asarray(da.values, dtype=np.float64)
            arr = np.squeeze(arr)
            if arr.ndim > 2:
                # Take the lowest/surface or first vertical slice if a hypercube survives.
                arr = arr[0]
            if arr.ndim != 2:
                continue
            if target_shape is not None and arr.shape != target_shape:
                logger.warning(
                    "[%s ds#%d] Skipping %s due to shape mismatch %s != %s",
                    prefix,
                    idx,
                    var_name,
                    arr.shape,
                    target_shape,
                )
                continue
            key = _normalize_var_name(var_name)
            if key not in merged or not np.isfinite(merged[key]).any():
                merged[key] = arr
    return merged


def _herbie_xarray_safe(
    run_dt: datetime,
    model: str,
    product: str,
    fxx: int,
    filter_attrs: Dict[str, Any],
    *,
    label: str,
) -> List[xr.Dataset]:
    # Escape regex metacharacters if Herbie uses str.contains internally.
    search_pat = r"\b" + str(filter_attrs["shortName"]) + r"\b"
    try:
        H = Herbie(run_dt, model=model, product=product, fxx=fxx, verbose=False)
        if getattr(H, "grib", None) is None:
            H.download(searchString=search_pat)
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=FutureWarning, module="cfgrib")
            warnings.filterwarnings("ignore", category=UserWarning, module="herbie")
            ds = H.xarray(searchString=search_pat, backend_kwargs={"filter_by_keys": filter_attrs})
        return _safe_xarray_list(ds)
    except Exception as exc:
        logger.debug("[%s] filter=%s failed: %s", label, filter_attrs, exc)
        return []


def load_hrrr_merged_fields(
    run_dt: datetime,
    fxx: int,
) -> Dict[str, Any]:
    """
    Load HRRR surface (2D) and pressure-level fields separately so 2m T and 10m wind
    are never requested from pressure hypercubes.
    """
    sfc_datasets: List[xr.Dataset] = []
    for flt in HRRR_SFC_FILTERS:
        sfc_datasets.extend(
            _herbie_xarray_safe(run_dt, "hrrr", "sfc", fxx, flt, label=f"HRRR sfc F{fxx:03d}")
        )

    prs_datasets: List[xr.Dataset] = []
    for flt in HRRR_PRS_FILTERS:
        prs_datasets.extend(
            _herbie_xarray_safe(run_dt, "hrrr", "prs", fxx, flt, label=f"HRRR prs F{fxx:03d}")
        )

    fields = _extract_2d_fields(sfc_datasets, prefix=f"HRRR-sfc-F{fxx:03d}")
    grid_shape: Optional[Tuple[int, int]] = None
    for arr in fields.values():
        grid_shape = arr.shape
        break

    prs_fields = _extract_2d_fields(prs_datasets, prefix=f"HRRR-prs-F{fxx:03d}", target_shape=grid_shape)
    for k, v in prs_fields.items():
        fields.setdefault(k, v)

    if "u10" in fields and "v10" in fields:
        fields["wind_10m"] = np.hypot(fields["u10"], fields["v10"])

    # Explicit presence check (replaces silent hypercube crashes).
    missing = [k for k in ("t2m", "u10", "v10") if k not in fields]
    if missing:
        logger.warning("HRRR %s F%03d missing surface vars: %s", run_dt.isoformat(), fxx, missing)

    logger.info(
        "HRRR %s F%03d loaded keys=%s (sfc_ds=%d, prs_ds=%d)",
        run_dt.strftime("%Y-%m-%d %HZ"),
        fxx,
        sorted(fields.keys()),
        len(sfc_datasets),
        len(prs_datasets),
    )
    return fields


def load_rrfs_merged_fields(
    run_dt: datetime,
    fxx: int,
) -> Dict[str, Any]:
    """
    Fetch and merge RRFS prslev AND 2D/surface products explicitly.
    Verify your repo's Herbie product name for 2D fields (commonly '2dfld' or 'nat').
    """
    prs_datasets: List[xr.Dataset] = []
    for flt in RRFS_PRS_FILTERS:
        prs_datasets.extend(
            _herbie_xarray_safe(run_dt, "rrfs", "prslev", fxx, flt, label=f"RRFS prslev F{fxx:03d}")
        )

    fld_datasets: List[xr.Dataset] = []
    for product_name in ("2dfld", "sfc"):
        for flt in RRFS_2D_FILTERS:
            found = _herbie_xarray_safe(
                run_dt, "rrfs", product_name, fxx, flt, label=f"RRFS {product_name} F{fxx:03d}"
            )
            fld_datasets.extend(found)
        if fld_datasets:
            logger.info("RRFS %s F%03d using 2D product='%s' (%d ds)", run_dt.isoformat(), fxx, product_name, len(fld_datasets))
            break

    if not fld_datasets:
        logger.warning("RRFS %s F%03d: no 2dfld/sfc datasets returned; SNSQ may collapse to 0.", run_dt.isoformat(), fxx)

    prs_fields = _extract_2d_fields(prs_datasets, prefix=f"RRFS-prslev-F{fxx:03d}")
    grid_shape: Optional[Tuple[int, int]] = None
    for arr in prs_fields.values():
        grid_shape = arr.shape
        break

    fld_fields = _extract_2d_fields(fld_datasets, prefix=f"RRFS-2dfld-F{fxx:03d}", target_shape=grid_shape)

    merged: Dict[str, Any] = {}
    merged.update(prs_fields)
    merged.update(fld_fields)  # 2D surface/precip/gust/vis overrides any colliding name.

    if "u10" in merged and "v10" in merged:
        merged["wind_10m"] = np.hypot(merged["u10"], merged["v10"])

    logger.info(
        "RRFS %s F%03d merged keys=%s (prslev_ds=%d, 2d_ds=%d)",
        run_dt.strftime("%Y-%m-%d %HZ"),
        fxx,
        sorted(merged.keys()),
        len(prs_datasets),
        len(fld_datasets),
    )
    return merged
