from datetime import datetime, timedelta, timezone

SYNOPTIC_HOURS = (0, 6, 12, 18)

# Composite windows requested (hours) — 24hr + full_runtime used
COMPOSITE_WINDOWS = {
    "24hr": 24,
}

# Stepped 24-hr ensemble start offsets (every 12h) up to +60h from initialization
ENSEMBLE_STEP_OFFSETS_HOURS = [0, 12, 24, 36]
ENSEMBLE_WINDOW_HOURS = 24

# Exceedance thresholds for REFS / 7-member ensemble 24-hr probabilities
PROB_THRESHOLDS = [0.5, 1.0, 2.0, 3.0, 5.0]

# Filtering thresholds for Snow Squall Parameter (SNSQ)
SNSQ_RH_MIN_PCT = 60.0
SNSQ_WET_BULB_MAX_C = 1.0
SNSQ_TEMP_MAX_C = 1.5

# SNSQ discrete bounds & colors (blue -> purple -> pink)
SNSQ_BOUNDS = [0.0, 0.25, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 7.0, 10.0]
SNSQ_COLORS = [
    "#FFFFFF",
    "#DCEAF7",
    "#9ECAE1",
    "#4292C6",
    "#08519C",
    "#BCBDDC",
    "#9E9AC8",
    "#756BB1",
    "#54278F",
    "#F472B6",
]

# Probability color palette and thresholds (blue -> yellow/orange -> red)
PROB_BOUNDS = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
PROB_COLORS = [
    "#FFFFFF",
    "#E0F3F8",
    "#ABD9E9",
    "#74ADD1",
    "#4575B4",
    "#FEE090",
    "#FDAE61",
    "#F46D43",
    "#D73027",
    "#A50026",
]

# Snow Squall Outlook (00Z-only, Day 1 & Day 2 12Z-12Z windows)
OUTLOOK_INIT_HOUR = 0
OUTLOOK_WINDOWS = [
    ("day1", 12, 36, "Day 1 Outlook (12Z-12Z)"),
    ("day2", 36, 60, "Day 2 Outlook (12Z-12Z)"),
]
OUTLOOK_CLIM_DIR = "data/squall_warnings_shp"
OUTLOOK_CLIM_WEIGHT = 0.40
OUTLOOK_NEG_CLIM_WEIGHT = -0.40
OUTLOOK_SMOOTH_SIGMA = 2.5
OUTLOOK_BASE_SIGMA = 5.0
OUTLOOK_FINAL_SMOOTH_SIGMA = 2.2
OUTLOOK_CORE_MASK_THRESH = 0.02
OUTLOOK_HIGH_MASK_THRESH = 0.25
OUTLOOK_ZERO_BUFFER_MILES = 75.0
OUTLOOK_ZERO_BUFFER_TAPER_MILES = 45.0
OUTLOOK_PROB_FLOOR_FOR_BOOST = 0.15
OUTLOOK_BOOST_GATE_WIDTH = 0.05
OUTLOOK_MAX_BOOSTED_PROB = 0.90
OUTLOOK_POSSIBLE_THRESH = 0.35
OUTLOOK_LIKELY_THRESH = 0.65
OUTLOOK_COLORS = [
    "#FFFFFF",  # 0: None / below threshold
    "#FDBA74",  # 1: Snow Squalls Possible (light orange)
    "#C2410C",  # 2: Snow Squalls Likely (darker orange)
]
OUTLOOK_BOUNDS = [-0.5, 0.5, 1.5, 2.5]

# Domain extent (lon_min, lon_max, lat_min, lat_max) — extends south to northern Florida
MAP_EXTENT = [-122.0, -66.0, 29.0, 49.0]

# Curated reference cities for haloed labels (lon, lat)
CONUS_CITIES = {
    # Existing cities
    "Buffalo": (-78.8784, 42.8864),
    "Cleveland": (-81.6944, 41.4993),
    "Detroit": (-83.0458, 42.3314),
    "Pittsburgh": (-79.9959, 40.4406),
    "Toronto": (-79.3832, 43.6532),
    "Montreal": (-73.5673, 45.5017),
    "Albany": (-73.7562, 42.6526),
    "Boston": (-71.0589, 42.3601),
    "New York": (-74.0060, 40.7128),
    "Syracuse": (-76.1474, 43.0481),
    "Erie": (-80.0851, 42.1292),
    "Chicago": (-87.6298, 41.8781),
    "Minneapolis": (-93.2650, 44.9778),
    "Denver": (-104.9903, 39.7392),
    # Northern Plains
    "Fargo": (-96.7898, 46.8772),
    "Bismarck": (-100.7837, 46.8083),
    "Sioux Falls": (-96.7311, 43.5446),
    "Rapid City": (-103.2310, 44.0805),
    "Omaha": (-95.9980, 41.2565),
    "Des Moines": (-93.6091, 41.5868),
    # Midwest
    "Milwaukee": (-87.9065, 43.0389),
    "Madison": (-89.4012, 43.0731),
    "Green Bay": (-88.0198, 44.5133),
    "Grand Rapids": (-85.6681, 42.9634),
    "Duluth": (-92.1005, 46.7867),
    "Kansas City": (-94.5786, 39.0997),
    "St. Louis": (-90.1994, 38.6270),
    # Ohio Valley
    "Indianapolis": (-86.1581, 39.7684),
    "Columbus": (-82.9988, 39.9612),
    "Cincinnati": (-84.5120, 39.1031),
    "Louisville": (-85.7585, 38.2527),
    "Charleston": (-81.6326, 38.3498),
    "Toledo": (-83.5379, 41.6528),
    # Mid-Atlantic
    "Philadelphia": (-75.1652, 39.9526),
    "Baltimore": (-76.6122, 39.2904),
    "Washington": (-77.0369, 38.9072),
    "Richmond": (-77.4360, 37.5407),
}

# Deterministic synoptic model definitions
DETERMINISTIC_MODELS = {
    "hrrr": {
        "label": "HRRR",
        "herbie_model": "hrrr",
        "products": ["prs", "sfc"],
        "max_fxx": 48,
        "step_hours": 1,
        "priorities": ["aws", "google", "nomads"],
    },
    "rrfs": {
        "label": "RRFS",
        "herbie_model": "rrfs",
        "products": ["prslev", "prs"],
        "max_fxx": 84,
        "step_hours": 1,
        "priorities": ["aws", "nomads"],
    },
}

# REFS ensemble configuration: current synoptic cycle only (time lagging disabled)
REFS_MEMBERS = ["M01", "M02", "M03", "M04", "M05"]
REFS_MEMBER_PRODUCTS = ["prslevnomads", "2dfldnomads"]
LAG_OFFSETS_HOURS = [0]

# Outlook membership: deterministic models (HRRR, RRFS) + REFS members
OUTLOOK_DETERMINISTIC_MODELS = ["HRRR", "RRFS"]
OUTLOOK_INCLUDE_DETERMINISTIC = True
OUTLOOK_MEMBERS = OUTLOOK_DETERMINISTIC_MODELS + list(REFS_MEMBERS)


def latest_synoptic_dt(reference_dt: datetime | None = None) -> datetime:
    """Return the latest synoptic cycle (00Z, 06Z, 12Z, 18Z) <= reference_dt."""
    now = reference_dt.astimezone(timezone.utc) if reference_dt else datetime.now(timezone.utc)
    syn_hour = (now.hour // 6) * 6
    return now.replace(hour=syn_hour, minute=0, second=0, microsecond=0)


def synoptic_candidates(start_dt: datetime, max_lookback_runs: int = 8) -> list[datetime]:
    """Generate candidate synoptic timestamps (00Z, 06Z, 12Z, 18Z) stepping back by 6h."""
    base = latest_synoptic_dt(start_dt)
    return [base - timedelta(hours=6 * i) for i in range(max_lookback_runs)]
