import metpy.calc as mpcalc
from metpy.units import units
import numpy as np
import xarray as xr

from .config import SNSQ_RH_MIN_PCT, SNSQ_TEMP_MAX_C, SNSQ_WET_BULB_MAX_C


def _as_2d(arr: np.ndarray) -> np.ndarray:
    out = np.asarray(arr, dtype=np.float32)
    while out.ndim > 2:
        out = out[0]
    return out


def _select_var(
    ds: xr.Dataset,
    names: list[str],
    level_coord: str | None = None,
    level_val: float | None = None,
):
    """Safely extract a variable and optional vertical level from an xarray Dataset."""
    for name in names:
        if name in ds:
            da = ds[name]
            if level_coord and level_coord in da.coords and level_val is not None:
                try:
                    da = da.sel({level_coord: level_val}, method="nearest")
                except Exception:
                    pass
            return _as_2d(da.values)
    return None


def wet_bulb_c_stull(temp_k: np.ndarray, rh_pct: np.ndarray) -> np.ndarray:
    """Stull (2011) approximation for wet-bulb temperature in deg C from T (K) and RH (%)."""
    t_c = np.asarray(temp_k, dtype=np.float64) - 273.15
    rh = np.clip(np.asarray(rh_pct, dtype=np.float64), 0.0, 100.0)
    term1 = t_c * np.arctan(0.151977 * np.sqrt(rh + 8.313659))
    term2 = np.arctan(t_c + rh)
    term3 = np.arctan(rh - 1.676331)
    term4 = 0.00391838 * (rh ** 1.5) * np.arctan(0.023101 * rh)
    tw_c = term1 + term2 - term3 + term4 - 4.686035
    return np.nan_to_num(tw_c, nan=999.0, posinf=999.0, neginf=999.0).astype(np.float32)


def _layer_mean_2d(ds: xr.Dataset, var_name: str) -> np.ndarray | None:
    if var_name not in ds:
        return None
    da = ds[var_name]
    vals = np.asarray(da.values, dtype=np.float32)
    if vals.ndim == 2:
        return vals
    if vals.ndim >= 3:
        axes = tuple(range(vals.ndim - 2))
        return np.nanmean(vals, axis=axes).astype(np.float32)
    return None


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
    tw_2m_c: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """
    Compute SNSQ using:
      ((RH_0_2km - 60) / 15) * ((4 - delta_theta_e) / 4) * (U_0_2km / 9)
    where delta_theta_e = theta_e_upper - theta_e_sfc (negative = potential instability),
    and mask out RH_0_2km < 60% and 2m wet-bulb temperature > 1.0 deg C.
    """
    t_2m_2d = _as_2d(t_2m)
    shape = t_2m_2d.shape

    rh_2m_clean = np.clip(_as_2d(rh_2m if rh_2m is not None else np.full(shape, 75.0)), 0.1, 100.0)
    u_10m_2d = _as_2d(u_10m)
    v_10m_2d = _as_2d(v_10m)

    if sp_pa is None:
        sp_pa_2d = np.full(shape, 101325.0, dtype=np.float32)
    else:
        sp_pa_2d = _as_2d(sp_pa)
        if np.nanmedian(sp_pa_2d) < 2000.0:
            sp_pa_2d = sp_pa_2d * 100.0

    if mslp_hpa is None:
        mslp = sp_pa_2d / 100.0
    else:
        mslp = _as_2d(mslp_hpa)
        if np.nanmedian(mslp) > 2000.0:
            mslp = mslp / 100.0

    t_up_2d = _as_2d(t_upper) if t_upper is not None else (t_2m_2d - 12.0)
    rh_up_2d = np.clip(_as_2d(rh_upper) if rh_upper is not None else rh_2m_clean, 0.1, 100.0)
    u_up_2d = _as_2d(u_upper) if u_upper is not None else (u_10m_2d * 1.25)
    v_up_2d = _as_2d(v_upper) if v_upper is not None else (v_10m_2d * 1.25)

    temp_sfc_q = t_2m_2d * units.K
    temp_up_q = t_up_2d * units.K
    pres_sfc_q = np.clip(sp_pa_2d, 50000.0, 110000.0) * units.Pa
    pres_up_q = np.full(shape, float(np.clip(p_upper_hpa, 400.0, 1000.0)) * 100.0, dtype=np.float32) * units.Pa

    dp_sfc = mpcalc.dewpoint_from_relative_humidity(temp_sfc_q, rh_2m_clean * units.percent)
    dp_up = mpcalc.dewpoint_from_relative_humidity(temp_up_q, rh_up_2d * units.percent)

    theta_e_sfc = (
        mpcalc.equivalent_potential_temperature(pres_sfc_q, temp_sfc_q, dp_sfc)
        .to(units.K)
        .magnitude.astype(np.float32)
    )
    theta_e_up = (
        mpcalc.equivalent_potential_temperature(pres_up_q, temp_up_q, dp_up)
        .to(units.K)
        .magnitude.astype(np.float32)
    )
    theta_sfc = (
        mpcalc.potential_temperature(pres_sfc_q, temp_sfc_q)
        .to(units.K)
        .magnitude.astype(np.float32)
    )

    delta_theta_e = np.nan_to_num(theta_e_up - theta_e_sfc, nan=0.0, posinf=0.0, neginf=0.0)

    wspd_0_2km = 0.5 * (np.hypot(u_10m_2d, v_10m_2d) + np.hypot(u_up_2d, v_up_2d))
    rh_0_2km = 0.5 * (rh_2m_clean + rh_up_2d)

    f_rh = (rh_0_2km - 60.0) / 15.0
    f_theta_e = (4.0 - delta_theta_e) / 4.0
    f_wind = wspd_0_2km / 9.0

    snsq_raw = f_rh * f_theta_e * f_wind

    tw_c = _as_2d(tw_2m_c) if tw_2m_c is not None else wet_bulb_c_stull(t_2m_2d, rh_2m_clean)
    temp_2m_c = temp_sfc_q.to(units.degC).magnitude

    invalid_mask = (
        (rh_0_2km < SNSQ_RH_MIN_PCT)
        | (tw_c > SNSQ_WET_BULB_MAX_C)
        | (temp_2m_c > SNSQ_TEMP_MAX_C)
        | ~np.isfinite(snsq_raw)
    )

    snsq_clean = np.where(invalid_mask, 0.0, np.maximum(0.0, snsq_raw)).astype(np.float32)
    snsq_masked = np.ma.masked_where(invalid_mask, snsq_clean)

    return {
        "snsq": snsq_clean,
        "snsq_masked": snsq_masked,
        "rh_0_2km": rh_0_2km.astype(np.float32),
        "tw_2m_c": tw_c.astype(np.float32),
        "theta_sfc": np.nan_to_num(theta_sfc, nan=273.15).astype(np.float32),
        "mslp": np.nan_to_num(mslp, nan=1013.25).astype(np.float32),
    }


def compute_snsq_and_diagnostics(ds: xr.Dataset) -> dict[str, np.ndarray]:
    """Compute SNSQ and diagnostics from a single deterministic xarray Dataset."""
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

    t_800 = _select_var(ds, ["t"], "isobaricInhPa", 800.0)
    rh_800 = _select_var(ds, ["r", "rh"], "isobaricInhPa", 800.0)
    u_800 = _select_var(ds, ["u"], "isobaricInhPa", 800.0)
    v_800 = _select_var(ds, ["v"], "isobaricInhPa", 800.0)

    tw_2m_c = _select_var(ds, ["wb", "wbt", "wetb"], "heightAboveGround", 2.0)

    return compute_snsq_from_components(
        t_2m=t_2m,
        rh_2m=rh_2m,
        u_10m=u_10m,
        v_10m=v_10m,
        sp_pa=sp_pa,
        mslp_hpa=mslp,
        t_upper=t_800,
        rh_upper=rh_800,
        u_upper=u_800,
        v_upper=v_800,
        p_upper_hpa=800.0,
        tw_2m_c=tw_2m_c,
    )


def compute_snsq_from_refs_datasets(
    prs_datasets: list[xr.Dataset],
    d2_datasets: list[xr.Dataset],
) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    """
    Merge REFS/RRFS ensemble member hypercubes from prslevnomads and 2dfldnomads
    and compute SNSQ + RH/wet-bulb masks.
    """
    prs_ds = next((d for d in prs_datasets if d is not None and "t" in d and "r" in d), None)
    if prs_ds is None:
        raise ValueError("prslevnomads missing pressure-level t/r dataset.")

    t_2m = r_2m = u_10m = v_10m = sp_pa = mslp = tw_2m_c = None
    for d in d2_datasets:
        if d is None:
            continue
        if t_2m is None and "t2m" in d:
            t_2m = _as_2d(d["t2m"].values)
        if r_2m is None and "r2" in d:
            r_2m = _as_2d(d["r2"].values)
        if u_10m is None and "u10" in d:
            u_10m = _as_2d(d["u10"].values)
        if v_10m is None and "v10" in d:
            v_10m = _as_2d(d["v10"].values)
        if sp_pa is None and "sp" in d:
            sp_pa = _as_2d(d["sp"].values)
        if mslp is None:
            for key in ("mslma", "prmsl", "mslet"):
                if key in d:
                    mslp = _as_2d(d["key"].values) if "key" in d else _as_2d(d[key].values)
                    break
        if tw_2m_c is None:
            for key in ("wb", "wbt", "wetb"):
                if key in d:
                    tw_2m_c = _as_2d(d[key].values)
                    break

    if t_2m is None:
        raise ValueError("2dfldnomads missing t2m.")

    lats = _as_2d(prs_ds["latitude"].values)
    lons = _as_2d(prs_ds["longitude"].values)
    lons = np.where(lons > 180.0, lons - 360.0, lons).astype(np.float32)

    t_prs_da = prs_ds["t"]
    r_prs_da = prs_ds["r"]
    t_prs_mean = _layer_mean_2d(prs_ds, "t")
    r_prs_mean = _layer_mean_2d(prs_ds, "r")
    u_prs_mean = _layer_mean_2d(prs_ds, "u")
    v_prs_mean = _layer_mean_2d(prs_ds, "v")

    if "isobaricInhPa" in t_prs_da.dims and t_prs_da.sizes["isobaricInhPa"] >= 1:
        p_vals = np.asarray(t_prs_da["isobaricInhPa"].values, dtype=np.float32)
        idx_top = int(np.argmin(p_vals))
        p_top = float(p_vals[idx_top])
        t_top = _as_2d(t_prs_da.isel(isobaricInhPa=idx_top).values)
        r_top = (
            _as_2d(r_prs_da.isel(isobaricInhPa=idx_top).values)
            if "isobaricInhPa" in r_prs_da.dims
            else r_prs_mean
        )
    else:
        p_top = 800.0
        t_top = t_prs_mean
        r_top = r_prs_mean

    u_top = v_top = None
    if "u" in prs_ds and "isobaricInhPa" in prs_ds["u"].dims:
        p_u = np.asarray(prs_ds["u"]["isobaricInhPa"].values, dtype=np.float32)
        u_top = _as_2d(prs_ds["u"].isel(isobaricInhPa=int(np.argmin(p_u))).values)
    if "v" in prs_ds and "isobaricInhPa" in prs_ds["v"].dims:
        p_v = np.asarray(prs_ds["v"]["isobaricInhPa"].values, dtype=np.float32)
        v_top = _as_2d(prs_ds["v"].isel(isobaricInhPa=int(np.argmin(p_v))).values)

    rh_2m_clean = r_2m if r_2m is not None else r_prs_mean
    rh_upper_merged = (
        0.5 * (rh_2m_clean + r_prs_mean)
        if (rh_2m_clean is not None and r_prs_mean is not None)
        else (rh_2m_clean if rh_2m_clean is not None else r_prs_mean)
    )

    if u_10m is None or v_10m is None:
        if u_prs_mean is None or v_prs_mean is None:
            raise ValueError("Missing 10m and pressure-level wind components.")
        u_10m = u_prs_mean
        v_10m = v_prs_mean

    diag = compute_snsq_from_components(
        t_2m=t_2m,
        rh_2m=rh_2m_clean if rh_2m_clean is not None else np.full_like(t_2m, 75.0),
        u_10m=u_10m,
        v_10m=v_10m,
        sp_pa=sp_pa,
        mslp_hpa=mslp,
        t_upper=t_top if t_top is not None else t_prs_mean,
        rh_upper=r_top if r_top is not None else r_prs_mean,
        u_upper=u_top if u_top is not None else u_prs_mean,
        v_upper=v_top if v_top is not None else v_prs_mean,
        p_upper_hpa=p_top,
        tw_2m_c=tw_2m_c,
    )
    if rh_upper_merged is not None:
        diag["rh_0_2km"] = rh_upper_merged.astype(np.float32)
        invalid = (
            (diag["rh_0_2km"] < SNSQ_RH_MIN_PCT)
            | (diag["tw_2m_c"] > SNSQ_WET_BULB_MAX_C)
            | (t_2m - 273.15 > SNSQ_TEMP_MAX_C)
        )
        diag["snsq"] = np.where(invalid, 0.0, diag["snsq"]).astype(np.float32)
        diag["snsq_masked"] = np.ma.masked_where(invalid, diag["snsq"])

    return lats, lons, diag
