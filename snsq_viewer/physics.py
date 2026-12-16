import metpy.calc as mpcalc
from metpy.units import units
import numpy as np
import xarray as xr


def _select_var(ds: xr.Dataset, names: list[str], level_coord: str | None = None, level_val: float | None = None):
    """Safely extract a variable and optional vertical level from an xarray Dataset."""
    for name in names:
        if name in ds:
            da = ds[name]
            if level_coord and level_coord in da.coords and level_val is not None:
                try:
                    da = da.sel({level_coord: level_val}, method="nearest")
                except Exception:
                    pass
            arr = np.asarray(da.values, dtype=float)
            while arr.ndim > 2:
                arr = arr[0]
            return arr
    return None


def compute_snsq_and_diagnostics(ds: xr.Dataset) -> dict[str, np.ndarray]:
    """
    Compute Snow Squall Parameter (SNSQ), 0-2 km mean RH, surface potential temperature
    theta (K), and mean sea-level pressure MSLP (hPa) from a model xarray Dataset.

    Formula:
        SNSQ = ((RH_0_2km - 60%) / 15%) * ((4 - delta_theta_e) / 4) * (U_0_2km / 9 m/s)
    where delta_theta_e = theta_e(2 km AGL) - theta_e(sfc) (negative = potential instability).
    """
    t_2m = _select_var(ds, ["t2m", "t"], "heightAboveGround", 2.0)
    if t_2m is None:
        raise ValueError("Missing 2m temperature variable in dataset.")

    rh_2m = _select_var(ds, ["r2", "rh", "r"], "heightAboveGround", 2.0)
    if rh_2m is None:
        rh_2m = np.full_like(t_2m, 75.0)

    u_10m = _select_var(ds, ["u10", "u"], "heightAboveGround", 10.0)
    v_10m = _select_var(ds, ["v10", "v"], "heightAboveGround", 10.0)
    if u_10m is None or v_10m is None:
        raise ValueError("Missing 10m wind components in dataset.")

    sp_pa = _select_var(ds, ["sp", "surface_pressure"])
    if sp_pa is None:
        sp_pa = np.full_like(t_2m, 101325.0)

    # Mean sea-level pressure (convert Pa -> hPa if needed)
    mslp = _select_var(ds, ["mslma", "prmsl", "mslet", "mean_sea_level_pressure"])
    if mslp is None:
        mslp = sp_pa / 100.0
    elif np.nanmedian(mslp) > 2000.0:
        mslp = mslp / 100.0

    # Upper level (~800 hPa approximates ~2 km AGL in cold/squall environments)
    t_800 = _select_var(ds, ["t"], "isobaricInhPa", 800.0)
    rh_800 = _select_var(ds, ["r", "rh"], "isobaricInhPa", 800.0)
    u_800 = _select_var(ds, ["u"], "isobaricInhPa", 800.0)
    v_800 = _select_var(ds, ["v"], "isobaricInhPa", 800.0)

    if t_800 is None:
        t_800 = t_2m - 12.0
    if rh_800 is None:
        rh_800 = rh_2m
    if u_800 is None or v_800 is None:
        u_800 = u_10m * 1.25
        v_800 = v_10m * 1.25

    temp_sfc_q = t_2m * units.K
    temp_800_q = t_800 * units.K
    pres_sfc_q = np.clip(sp_pa, 50000.0, 110000.0) * units.Pa
    pres_800_q = np.full_like(t_2m, 80000.0) * units.Pa

    rh_2m_clean = np.clip(rh_2m, 0.1, 100.0)
    rh_800_clean = np.clip(rh_800, 0.1, 100.0)

    dp_sfc = mpcalc.dewpoint_from_relative_humidity(temp_sfc_q, rh_2m_clean * units.percent)
    dp_800 = mpcalc.dewpoint_from_relative_humidity(temp_800_q, rh_800_clean * units.percent)

    theta_e_sfc = mpcalc.equivalent_potential_temperature(pres_sfc_q, temp_sfc_q, dp_sfc).to(units.K).magnitude
    theta_e_800 = mpcalc.equivalent_potential_temperature(pres_800_q, temp_800_q, dp_800).to(units.K).magnitude

    # Surface potential temperature (theta) for baroclinic zone contours
    theta_sfc = mpcalc.potential_temperature(pres_sfc_q, temp_sfc_q).to(units.K).magnitude

    # Change in theta-e from surface to ~2 km AGL (negative => potential instability)
    delta_theta_e = np.nan_to_num(theta_e_800 - theta_e_sfc, nan=0.0, posinf=0.0, neginf=0.0)

    # 0-2 km mean wind speed (m/s) and 0-2 km mean RH (%)
    wspd_sfc = np.hypot(u_10m, v_10m)
    wspd_800 = np.hypot(u_800, v_800)
    wspd_0_2km = 0.5 * (wspd_sfc + wspd_800)
    rh_0_2km = 0.5 * (rh_2m_clean + rh_800_clean)

    f_rh = np.maximum(0.0, (rh_0_2km - 60.0) / 15.0)
    f_theta_e = (4.0 - delta_theta_e) / 4.0
    f_wind = wspd_0_2km / 9.0

    snsq = f_rh * f_theta_e * f_wind

    # Filter out warm surface air (> 1.5 C) and mask 0-2 km RH < 60% for color fill plots
    temp_2m_c = temp_sfc_q.to(units.degC).magnitude
    snsq = np.where(temp_2m_c > 1.5, 0.0, snsq)
    snsq = np.nan_to_num(snsq, nan=0.0, posinf=0.0, neginf=0.0)
    snsq = np.maximum(0.0, snsq)

    snsq_masked = np.ma.masked_where(rh_0_2km < 60.0, snsq)

    return {
        "snsq": snsq,
        "snsq_masked": snsq_masked,
        "rh_0_2km": rh_0_2km,
        "theta_sfc": np.nan_to_num(theta_sfc, nan=273.15),
        "mslp": np.nan_to_num(mslp, nan=1013.25),
    }
