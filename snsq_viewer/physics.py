from __future__ import annotations

from typing import Any

import metpy.calc as mpcalc
from metpy.units import units
import numpy as np
import xarray as xr

SNSQ_RH_MIN_PCT = 60.0
SNSQ_WET_BULB_MAX_C = 1.0
SNSQ_TEMP_MAX_C = 1.5


def _as_2d(arr: Any) -> np.ndarray:
    data = np.asarray(arr, dtype=np.float32)
    if data.ndim == 0:
        return data.reshape(1, 1)
    while data.ndim > 2:
        data = data[0]
    if data.ndim == 1:
        data = data.reshape(1, -1)
    return data


def _select_var(
    ds: xr.Dataset,
    candidates: list[str],
    coord_name: str | None = None,
    coord_target: float | None = None,
) -> np.ndarray | None:
    for name in candidates:
        if name not in ds:
            continue
        da = ds[name]
        if coord_name and coord_name in da.dims and coord_target is not None:
            vals = np.asarray(da[coord_name].values, dtype=np.float32)
            if vals.size == 0:
                continue
            idx = int(np.argmin(np.abs(vals - float(coord_target))))
            da = da.isel({coord_name: idx})
        elif coord_name and coord_name in da.coords and coord_name not in da.dims:
            pass
        for dim in ("heightAboveGround", "isobaricInhPa", "step", "time"):
            if dim in da.dims and da.sizes[dim] > 1:
                da = da.isel({dim: 0})
        return _as_2d(da.values)
    return None


def _wet_bulb_approx_c(temp_c: np.ndarray, rh_pct: np.ndarray) -> np.ndarray:
    rh = np.clip(rh_pct, 1.0, 100.0)
    return (
        temp_c * np.arctan(0.151977 * np.sqrt(rh + 8.313659))
        + np.arctan(temp_c + rh)
        - np.arctan(rh - 1.676331)
        + 0.00391838 * (rh ** 1.5) * np.arctan(0.023101 * rh)
        - 4.686035
    ).astype(np.float32)


def compute_snsq_from_components(
    t_2m: np.ndarray,
    rh_2m: np.ndarray,
    u_10m: np.ndarray,
    v_10m: np.ndarray,
    sp_pa: np.ndarray | None = None,
    mslp_hpa: np.ndarray | None = None,
    t_upper: np.ndarray | None = None,
    rh_upper: np.ndarray | None = None,
    u_upper: np.ndarray | None = None,
    v_upper: np.ndarray | None = None,
    p_upper_hpa: float = 800.0,
) -> dict[str, np.ndarray]:
    t_2m_arr = _as_2d(t_2m)
    rh_2m_arr = _as_2d(rh_2m)
    u_10_arr = _as_2d(u_10m)
    v_10_arr = _as_2d(v_10m)

    # Normalize Kelvin vs Celsius
    t_2m_k = np.where(t_2m_arr < 150.0, t_2m_arr + 273.15, t_2m_arr).astype(np.float32)
    t_2m_c = (t_2m_k - 273.15).astype(np.float32)

    # Normalize RH [0, 1] vs [0, 100]
    rh_2m_pct = np.where(rh_2m_arr <= 1.5, rh_2m_arr * 100.0, rh_2m_arr).astype(np.float32)
    rh_2m_clip = np.clip(rh_2m_pct, 0.1, 100.0)

    if sp_pa is not None:
        sp_arr = _as_2d(sp_pa)
        sp_pa_vals = np.where(sp_arr < 2000.0, sp_arr * 100.0, sp_arr).astype(np.float32)
    elif mslp_hpa is not None:
        mslp_arr = _as_2d(mslp_hpa)
        sp_pa_vals = np.where(mslp_arr < 2000.0, mslp_arr * 100.0, mslp_arr).astype(np.float32)
    else:
        sp_pa_vals = np.full_like(t_2m_k, 101325.0, dtype=np.float32)

    if t_upper is not None:
        t_up_arr = _as_2d(t_upper)
        t_up_k = np.where(t_up_arr < 150.0, t_up_arr + 273.15, t_up_arr).astype(np.float32)
    else:
        t_up_k = t_2m_k

    if rh_upper is not None:
        rh_up_arr = _as_2d(rh_upper)
        rh_up_pct = np.where(rh_up_arr <= 1.5, rh_up_arr * 100.0, rh_up_arr).astype(np.float32)
        rh_up_clip = np.clip(rh_up_pct, 0.1, 100.0)
    else:
        rh_up_clip = rh_2m_clip

    try:
        dp_2m_k = mpcalc.dewpoint_from_relative_humidity(
            t_2m_k * units.K, rh_2m_clip * units.percent
        ).to(units.K).magnitude.astype(np.float32)
        dp_up_k = mpcalc.dewpoint_from_relative_humidity(
            t_up_k * units.K, rh_up_clip * units.percent
        ).to(units.K).magnitude.astype(np.float32)

        theta_e_sfc = mpcalc.equivalent_potential_temperature(
            sp_pa_vals * units.Pa, t_2m_k * units.K, dp_2m_k * units.K
        ).magnitude.astype(np.float32)
        theta_e_up = mpcalc.equivalent_potential_temperature(
            np.full_like(t_up_k, p_upper_hpa * 100.0) * units.Pa,
            t_up_k * units.K,
            dp_up_k * units.K,
        ).magnitude.astype(np.float32)
        delta_theta_e = np.nan_to_num(theta_e_up - theta_e_sfc, nan=0.0, posinf=0.0, neginf=0.0)
    except Exception:
        delta_theta_e = np.zeros_like(t_2m_k, dtype=np.float32)

    wspd_sfc = np.hypot(u_10_arr, v_10_arr).astype(np.float32)
    if u_upper is not None and v_upper is not None:
        wspd_up = np.hypot(_as_2d(u_upper), _as_2d(v_upper)).astype(np.float32)
        wspd_0_2km = 0.5 * (wspd_sfc + wspd_up)
    else:
        wspd_0_2km = wspd_sfc

    rh_0_2km = 0.5 * (rh_2m_clip + rh_up_clip)
    tw_2m_c = _wet_bulb_approx_c(t_2m_c, rh_2m_clip)

    f_rh = np.maximum(0.0, (rh_0_2km - SNSQ_RH_MIN_PCT) / 15.0)
    f_theta_e = (4.0 - delta_theta_e) / 4.0
    f_wind = wspd_0_2km / 9.0

    snsq_raw = np.maximum(0.0, f_rh * f_theta_e * f_wind).astype(np.float32)
    snsq_raw = np.nan_to_num(snsq_raw, nan=0.0, posinf=0.0, neginf=0.0)

    invalid_mask = (
        (rh_0_2km < SNSQ_RH_MIN_PCT)
        | (tw_2m_c > SNSQ_WET_BULB_MAX_C)
        | (t_2m_c > SNSQ_TEMP_MAX_C)
        | (~np.isfinite(snsq_raw))
    )
    snsq_clean = np.where(invalid_mask, 0.0, snsq_raw).astype(np.float32)

    return {
        "snsq": snsq_clean,
        "snsq_raw": snsq_raw,
        "snsq_masked": np.ma.array(snsq_clean, mask=invalid_mask),
        "rh_0_2km": rh_0_2km.astype(np.float32),
        "tw_2m_c": tw_2m_c.astype(np.float32),
    }


def compute_snsq_and_diagnostics(ds: xr.Dataset) -> dict[str, np.ndarray]:
    if "t2m" not in ds and "t" not in ds:
        raise ValueError("Missing 2m temperature variable in dataset.")
    if ("u10" not in ds or "v10" not in ds) and ("u" not in ds or "v" not in ds):
        raise ValueError("Missing 10m wind components in dataset.")

    t_2m = _select_var(ds, ["t2m", "t"], "heightAboveGround", 2.0)
    if t_2m is None:
        raise ValueError("Missing 2m temperature variable in dataset.")

    rh_2m = _select_var(ds, ["r2", "rh", "r"], "heightAboveGround", 2.0)
    if rh_2m is None:
        rh_2m = np.full_like(t_2m, 75.0, dtype=np.float32)

    u_10m = _select_var(ds, ["u10", "u"], "heightAboveGround", 10.0)
    v_10m = _select_var(ds, ["v10", "v"], "heightAboveGround", 10.0)
    if u_10m is None or v_10m is None:
        raise ValueError("Missing 10m wind components in dataset.")

    sp_pa = _select_var(ds, ["sp", "surface_pressure"])
    mslp = _select_var(ds, ["mslma", "prmsl", "mslet", "mean_sea_level_pressure"])

    t_800 = r_800 = u_800 = v_800 = None
    if "isobaricInhPa" in ds.coords:
        p_vals = np.asarray(ds["isobaricInhPa"].values, dtype=np.float32)
        if p_vals.size > 0:
            p_target = float(p_vals[int(np.argmin(np.abs(p_vals - 800.0)))])
            t_800 = _select_var(ds, ["t"], "isobaricInhPa", p_target)
            r_800 = _select_var(ds, ["r", "rh"], "isobaricInhPa", p_target)
            u_800 = _select_var(ds, ["u"], "isobaricInhPa", p_target)
            v_800 = _select_var(ds, ["v"], "isobaricInhPa", p_target)

    return compute_snsq_from_components(
        t_2m=t_2m,
        rh_2m=rh_2m,
        u_10m=u_10m,
        v_10m=v_10m,
        sp_pa=sp_pa,
        mslp_hpa=mslp,
        t_upper=t_800,
        rh_upper=r_800,
        u_upper=u_800,
        v_upper=v_800,
        p_upper_hpa=800.0,
    )


def compute_snsq_from_hrrr_datasets(
    prs_datasets: list[xr.Dataset],
    sfc_datasets: list[xr.Dataset],
) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    all_ds = [d for d in (sfc_datasets or []) + (prs_datasets or []) if d is not None]
    if not all_ds:
        raise ValueError("No HRRR datasets available.")

    t_2m = r_2m = u_10m = v_10m = sp_pa = mslp = None
    lats = lons = None

    for ds in all_ds:
        if lats is None and "latitude" in ds and "longitude" in ds:
            lats = _as_2d(ds["latitude"].values)
            lons = _as_2d(ds["longitude"].values)
            lons = np.where(lons > 180.0, lons - 360.0, lons).astype(np.float32)
        if t_2m is None:
            t_2m = _select_var(ds, ["t2m"], "heightAboveGround", 2.0)
        if r_2m is None:
            r_2m = _select_var(ds, ["r2"], "heightAboveGround", 2.0)
        if u_10m is None:
            u_10m = _select_var(ds, ["u10"], "heightAboveGround", 10.0)
        if v_10m is None:
            v_10m = _select_var(ds, ["v10"], "heightAboveGround", 10.0)
        if sp_pa is None:
            sp_pa = _select_var(ds, ["sp", "surface_pressure"])
        if mslp is None:
            for key in ("mslma", "prmsl", "mslet", "mean_sea_level_pressure"):
                if key in ds:
                    mslp = _as_2d(ds[key].values)
                    break

    if t_2m is None or u_10m is None or v_10m is None or lats is None or lons is None:
        raise ValueError("HRRR merged datasets missing required surface t2m or 10m wind fields.")

    t_800 = r_800 = u_800 = v_800 = None
    for ds in prs_datasets or []:
        if ds is None or "isobaricInhPa" not in ds.coords:
            continue
        p_vals = np.asarray(ds["isobaricInhPa"].values, dtype=np.float32)
        if p_vals.size == 0:
            continue
        p_target = float(p_vals[int(np.argmin(np.abs(p_vals - 800.0)))])
        if t_800 is None:
            t_800 = _select_var(ds, ["t"], "isobaricInhPa", p_target)
        if r_800 is None:
            r_800 = _select_var(ds, ["r", "rh"], "isobaricInhPa", p_target)
        if u_800 is None:
            u_800 = _select_var(ds, ["u"], "isobaricInhPa", p_target)
        if v_800 is None:
            v_800 = _select_var(ds, ["v"], "isobaricInhPa", p_target)

    if r_2m is None:
        r_2m = np.full_like(t_2m, 75.0, dtype=np.float32)

    diag = compute_snsq_from_components(
        t_2m=t_2m,
        rh_2m=r_2m,
        u_10m=u_10m,
        v_10m=v_10m,
        sp_pa=sp_pa,
        mslp_hpa=mslp,
        t_upper=t_800,
        rh_upper=r_800,
        u_upper=u_800,
        v_upper=v_800,
        p_upper_hpa=800.0,
    )
    return lats, lons, diag


def compute_snsq_from_refs_datasets(
    prs_datasets: list[xr.Dataset],
    d2_datasets: list[xr.Dataset],
) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    all_ds = [d for d in (d2_datasets or []) + (prs_datasets or []) if d is not None]
    if not all_ds:
        raise ValueError("No RRFS/REFS datasets available.")

    t_2m = r_2m = u_10m = v_10m = sp_pa = mslp = None
    lats = lons = None

    for d in all_ds:
        if lats is None and "latitude" in d and "longitude" in d:
            lats = _as_2d(d["latitude"].values)
            lons = _as_2d(d["longitude"].values)
            lons = np.where(lons > 180.0, lons - 360.0, lons).astype(np.float32)
        if t_2m is None:
            t_2m = _select_var(d, ["t2m", "t"], "heightAboveGround", 2.0)
        if r_2m is None:
            r_2m = _select_var(d, ["r2", "rh", "r"], "heightAboveGround", 2.0)
        if u_10m is None:
            u_10m = _select_var(d, ["u10", "u"], "heightAboveGround", 10.0)
        if v_10m is None:
            v_10m = _select_var(d, ["v10", "v"], "heightAboveGround", 10.0)
        if sp_pa is None:
            sp_pa = _select_var(d, ["sp", "surface_pressure"])
        if mslp is None:
            for key in ("mslma", "prmsl", "mslet", "mean_sea_level_pressure"):
                if key in d:
                    mslp = _as_2d(d[key].values)
                    break

    if t_2m is None or u_10m is None or v_10m is None or lats is None or lons is None:
        raise ValueError("RRFS/REFS datasets missing required surface fields.")

    t_top = r_top = u_top = v_top = None
    p_top = 800.0
    for d in prs_datasets or []:
        if d is None or "isobaricInhPa" not in d.coords:
            continue
        p_vals = np.asarray(d["isobaricInhPa"].values, dtype=np.float32)
        if p_vals.size == 0:
            continue
        idx_top = int(np.argmin(np.abs(p_vals - 800.0)))
        p_top = float(p_vals[idx_top])
        if t_top is None:
            t_top = _select_var(d, ["t"], "isobaricInhPa", p_top)
        if r_top is None:
            r_top = _select_var(d, ["r", "rh"], "isobaricInhPa", p_top)
        if u_top is None:
            u_top = _select_var(d, ["u"], "isobaricInhPa", p_top)
        if v_top is None:
            v_top = _select_var(d, ["v"], "isobaricInhPa", p_top)

    if r_2m is None:
        r_2m = np.full_like(t_2m, 75.0, dtype=np.float32)

    diag = compute_snsq_from_components(
        t_2m=t_2m,
        rh_2m=r_2m,
        u_10m=u_10m,
        v_10m=v_10m,
        sp_pa=sp_pa,
        mslp_hpa=mslp,
        t_upper=t_top,
        rh_upper=r_top,
        u_upper=u_top,
        v_upper=v_top,
        p_upper_hpa=p_top,
    )
    return lats, lons, diag
