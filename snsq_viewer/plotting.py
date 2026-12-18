import logging
import os
from pathlib import Path
from typing import Iterable, Optional

import cartopy.crs as ccrs
import cartopy.feature as cfeature
from cartopy.io import shapereader
from cartopy.feature import ShapelyFeature

logger = logging.getLogger(__name__)

# Optional repo-bundled shapefiles (e.g., Census/NWS/Natural Earth extracts)
REPO_ROOT = Path(__file__).resolve().parent.parent
LOCAL_MAP_DIR = Path(os.environ.get("SNSQ_MAP_DATA_DIR", REPO_ROOT / "assets" / "maps"))


def _resolve_shapefile(candidates: Iterable[Path]) -> Optional[Path]:
    for path in candidates:
        if path.is_file():
            return path
    return None


def _add_shapefile_layer(
    ax,
    shapefile_path: Optional[Path],
    *,
    edgecolor: str,
    linewidth: float,
    alpha: float,
    zorder: int,
    label: str,
) -> bool:
    if shapefile_path is None:
        return False
    try:
        reader = shapereader.Reader(str(shapefile_path))
        feature = ShapelyFeature(
            reader.geometries(),
            ccrs.PlateCarree(),
            facecolor="none",
            edgecolor=edgecolor,
            linewidth=linewidth,
            alpha=alpha,
        )
        ax.add_feature(feature, zorder=zorder)
        return True
    except Exception as exc:
        logger.warning("Failed loading local %s shapefile (%s): %s", label, shapefile_path, exc)
        return False


def _add_natural_earth_fallback(
    ax,
    *,
    category: str,
    name: str,
    scale: str,
    edgecolor: str,
    linewidth: float,
    alpha: float,
    zorder: int,
    label: str,
) -> None:
    # Respect pre-populated CARTOPY_DATA_DIR if set.
    try:
        feat = cfeature.NaturalEarthFeature(
            category=category,
            name=name,
            scale=scale,
            facecolor="none",
            edgecolor=edgecolor,
            linewidth=linewidth,
            alpha=alpha,
        )
        ax.add_feature(feat, zorder=zorder)
    except Exception as exc:
        logger.warning("Skipping Natural Earth %s (%s/%s): %s", label, category, name, exc)


def add_map_overlays(
    ax,
    *,
    include_counties: bool = True,
    include_roads: bool = True,
) -> None:
    """Add coastlines, state borders, and optional counties/roads without failing on 404s."""
    # Core boundaries: prefer local files, fall back to Natural Earth with guard.
    state_shp = _resolve_shapefile([
        LOCAL_MAP_DIR / "states" / "cb_us_state_20m.shp",
        LOCAL_MAP_DIR / "ne_50m_admin_1_states_provinces_lines.shp",
    ])
    if not _add_shapefile_layer(
        ax, state_shp, edgecolor="#333333", linewidth=0.8, alpha=0.85, zorder=4, label="states"
    ):
        _add_natural_earth_fallback(
            ax,
            category="cultural",
            name="admin_1_states_provinces_lines",
            scale="50m",
            edgecolor="#333333",
            linewidth=0.8,
            alpha=0.85,
            zorder=4,
            label="states",
        )

    _add_natural_earth_fallback(
        ax,
        category="physical",
        name="coastline",
        scale="50m",
        edgecolor="#222222",
        linewidth=0.7,
        alpha=0.9,
        zorder=4,
        label="coastline",
    )

    if include_counties:
        county_shp = _resolve_shapefile([
            LOCAL_MAP_DIR / "counties" / "cb_us_county_20m.shp",
            LOCAL_MAP_DIR / "ne_10m_admin_2_counties.shp",
        ])
        if not _add_shapefile_layer(
            ax, county_shp, edgecolor="#666666", linewidth=0.35, alpha=0.55, zorder=3, label="counties"
        ):
            # Only attempt Natural Earth counties if explicitly opted in via env.
            if os.environ.get("ALLOW_NE_COUNTY_DOWNLOAD", "0") == "1":
                _add_natural_earth_fallback(
                    ax,
                    category="cultural",
                    name="admin_2_counties",
                    scale="10m",
                    edgecolor="#666666",
                    linewidth=0.35,
                    alpha=0.55,
                    zorder=3,
                    label="counties",
                )
            else:
                logger.info("County shapefile not found under %s; skipping county overlay.", LOCAL_MAP_DIR)

    if include_roads:
        roads_shp = _resolve_shapefile([
            LOCAL_MAP_DIR / "roads" / "ne_10m_roads.shp",
            LOCAL_MAP_DIR / "roads" / "ne_50m_roads.shp",
        ])
        if not _add_shapefile_layer(
            ax, roads_shp, edgecolor="#8c7a5b", linewidth=0.4, alpha=0.45, zorder=3, label="roads"
        ):
            logger.info("Roads shapefile not found under %s; skipping roads overlay.", LOCAL_MAP_DIR)
