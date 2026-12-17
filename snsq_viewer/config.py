from datetime import datetime, timedelta, timezone

SYNOPTIC_HOURS = (0, 6, 12, 18)

# Composite windows requested (hours)
COMPOSITE_WINDOWS = {
    "1hr": 1,
    "3hr": 3,
    "6hr": 6,
    "24hr": 24,
}

# Exceedance thresholds for REFS ensemble 24-hr probabilities
PROB_THRESHOLDS = [0.1, 0.5, 1.0, 2.0, 3.0, 4.0, 5.0]

# SNSQ color palette and thresholds
SNSQ_COLORS = [
    "#FFFFFF",
    "#2A4D88",
    "#508EFA",
    "#5BAFEB",
    "#79EAED",
    "#8469C9",
    "#8534E8",
    "#7C1788",
    "#E533F9",
    "#F0B2B9",
]
SNSQ_BOUNDS = [0.0, 0.1, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 10.0]

PROB_COLORS = [
    "#F7FBFF",
    "#DEEBF7",
    "#C6DBEF",
    "#9ECAE1",
    "#6BAED6",
    "#4292C6",
    "#2171B5",
    "#08519C",
    "#08306B",
]
PROB_BOUNDS = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 1.0]

# Domain extent (lon_min, lon_max, lat_min, lat_max)
MAP_EXTENT = [-122.0, -66.0, 34.0, 49.0]

# Deterministic synoptic model definitions (only 00Z, 06Z, 12Z, 18Z)
DETERMINISTIC_MODELS = {
    "rrfs": {
        "label": "RRFS",
        "herbie_model": "rrfs",
        "products": ["prslev", "prs"],
        "max_fxx": 60,
        "step_hours": 1,
        "priorities": ["aws", "nomads"],
    },
    "hrrr": {
        "label": "HRRR",
        "herbie_model": "hrrr",
        "products": ["prs", "sfc"],
        "max_fxx": 48,
        "step_hours": 1,
        "priorities": ["aws", "google", "nomads"],
    },
    "gfs": {
        "label": "GFS",
        "herbie_model": "gfs",
        "products": ["pgrb2.0p25", "pgrb2.1p00"],
        "max_fxx": 60,
        "step_hours": 3,
        "priorities": ["aws", "nomads", "google"],
    },
}

# REFS ensemble configuration: M01-M05 + RRFS + HRRR + time-lagged synoptic runs
REFS_MEMBERS = ["M01", "M02", "M03", "M04", "M05"]
LAG_OFFSETS_HOURS = [0, 6, 12]  # Current synoptic run + 2 previous synoptic runs


def latest_synoptic_dt(reference_dt: datetime | None = None) -> datetime:
    """Return the latest synoptic cycle (00Z, 06Z, 12Z, 18Z) <= reference_dt."""
    now = reference_dt.astimezone(timezone.utc) if reference_dt else datetime.now(timezone.utc)
    syn_hour = (now.hour // 6) * 6
    return now.replace(hour=syn_hour, minute=0, second=0, microsecond=0)


def synoptic_candidates(start_dt: datetime, max_lookback_runs: int = 8) -> list[datetime]:
    """Generate candidate synoptic timestamps (00Z, 06Z, 12Z, 18Z) stepping back by 6h."""
    base = latest_synoptic_dt(start_dt)
    return [base - timedelta(hours=6 * i) for i in range(max_lookback_runs)]
