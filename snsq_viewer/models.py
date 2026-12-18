from datetime import datetime, timedelta
from herbie import Herbie
import numpy as np
import xarray as xr

from .config import DETERMINISTIC_MODELS, synoptic_candidates
from .physics import compute_snsq_and_diagnostics

VAR_SEARCH_PATTERN = (
    "(TMP|RH|UGRD|VGRD|PRES|PRMSL|MSLMA):"
    "(surface|mean sea level|2 m above ground|10 m above ground|800 mb)"
)

_FORECAST_DS_CACHE: dict[tuple[str, str, int], xr.Dataset | None] = {}


def resolve_latest_synoptic_run(model_key: str, reference_dt: datetime | None = None) -> tuple[datetime, Herbie] | None:
    """Find the most recent available synoptic run (00Z, 06Z, 12Z, 18Z) for a deterministic model."""
    cfg = DETERMINISTIC_MODELS[model_key]
    ref = reference_dt or datetime.utcnow()
    for cand_dt in synoptic_candidates(ref, max_lookback_runs=8):
        date_str = cand_dt.strftime("%Y-%m-%d %H:00")
        for prod in cfg["products"]:
            try:
                H = Herbie(
                    date_str,
                    model=cfg["herbie_model"],
                    product=prod,
                    fxx=0,
                    priority=cfg["priorities"],
                    verbose=False,
                )
                if getattr(H, "grib", None) is not None:
                    return cand_dt, H
            except Exception:
                continue
    return None


def _open_forecast_dataset(
    model_key: str,
    init_dt: datetime,
    fxx: int,
) -> xr.Dataset | None:
    """Fetch and merge xarray datasets for a single forecast hour with in-memory caching."""
    cache_key = (model_key, init_dt.strftime("%Y%m%d%H"), int(fxx))
    if cache_key in _FORECAST_DS_CACHE:
        return _FORECAST_DS_CACHE[cache_key]

    cfg = DETERMINISTIC_MODELS[model_key]
    date_str = init_dt.strftime("%Y-%m-%d %H:00")
    result_ds: xr.Dataset | None = None

    for prod in cfg["products"]:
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
            ds_list = H.xarray(VAR_SEARCH_PATTERN, remove_grib=True)
            if isinstance(ds_list, list):
                if not ds_list:
                    continue
                result_ds = xr.merge(ds_list, compat="override", join="outer")
            else:
                result_ds = ds_list
            if result_ds is not None:
                break
        except Exception:
            continue

    _FORECAST_DS_CACHE[cache_key] = result_ds
    return result_ds


def run_deterministic_model(
    model_key: str,
    explicit_init_dt: datetime | None = None,
) -> dict | None:
    """
    Run SNSQ and baroclinic diagnostics over forecast hours for HRRR or RRFS
    using synoptic initialization times (00Z, 06Z, 12Z, 18Z).
    """
    cfg = DETERMINISTIC_MODELS[model_key]
    if explicit_init_dt is not None:
        if explicit_init_dt.hour not in (0, 6, 12, 18):
            raise ValueError(f"Non-synoptic init hour {explicit_init_dt.hour:02d}Z is not allowed.")
        init_dt = explicit_init_dt
    else:
        resolved = resolve_latest_synoptic_run(model_key)
        if resolved is None:
            print(f"[{cfg['label']}] No synoptic run found.", flush=True)
            return None
        init_dt, _ = resolved

    forecast_hours = list(range(0, cfg["max_fxx"] + 1, cfg["step_hours"]))
    lats = None
    lons = None
    steps_data: dict[int, dict[str, np.ndarray]] = {}

    for fxx in forecast_hours:
        ds = _open_forecast_dataset(model_key, init_dt, fxx)
        if ds is None:
            continue
        if lats is None or lons is None:
            lats = np.asarray(ds["latitude"].values)
            lons = np.asarray(ds["longitude"].values)
        try:
            diag = compute_snsq_and_diagnostics(ds)
            steps_data[fxx] = diag
        except Exception as exc:
            print(f"[{cfg['label']}] {init_dt:%Y-%m-%d %H}Z F{fxx:03d} failed: {exc}", flush=True)

    if not steps_data or lats is None or lons is None:
        print(f"[{cfg['label']}] No valid forecast steps processed for {init_dt:%Y-%m-%d %H}Z.", flush=True)
        return None

    print(
        f"[{cfg['label']}] {init_dt:%Y-%m-%d %H}Z processed {len(steps_data)}/{len(forecast_hours)} forecast steps.",
        flush=True,
    )

    return {
        "model_key": model_key,
        "label": cfg["label"],
        "init_dt": init_dt,
        "lats": lats,
        "lons": lons,
        "steps": steps_data,
        "valid_time_fn": lambda fxx: init_dt + timedelta(hours=fxx),
    }
