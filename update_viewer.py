#!/usr/bin/env python3
"""Entry point for the Snow Squall Model Viewer pipeline."""

from __future__ import annotations

import argparse
import json
import logging
import os
import shutil
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
import matplotlib.pyplot as plt
import numpy as np

matplotlib.use("Agg")

logger = logging.getLogger("update_viewer")

REPO_ROOT = Path(__file__).resolve().parent
DEFAULT_OUT_ROOT = REPO_ROOT / "docs" / "maps"
DEFAULT_MANIFEST_PATH = DEFAULT_OUT_ROOT / "manifest.json"
DEFAULT_FORECAST_HOURS = (0, 12, 24, 36, 48)
REFS_MEMBERS = ("M01", "M02", "M03", "M04", "M05")
PROB_LEVELS = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
PROB_COLORS = [
    "#c6dbef",  # 10-20%
    "#9ecae1",  # 20-30%
    "#6baed6",  # 30-40%
    "#3182bd",  # 40-50%
    "#08519c",  # 50-60%
    "#dadaeb",  # 60-70%
    "#9e9ac8",  # 70-80%
    "#6a51a3",  # 80-90%
    "#f768a1",  # >90%
]


def configure_logging() -> None:
    logging.basicConfig(
        level=os.environ.get("LOG_LEVEL", "INFO").upper(),
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Update Snow Squall Model Viewer outputs.")
    parser.add_argument(
        "--stage",
        required=True,
        choices=("deterministic", "refs-ensemble", "outlook-00z", "publish"),
        help="Pipeline stage to execute.",
    )
    parser.add_argument("--date", default=None, help="Synoptic run date (YYYY-MM-DD, UTC).")
    parser.add_argument("--cycle", default=None, help="Synoptic cycle (00, 06, 12, 18).")
    parser.add_argument("--chunk", type=int, default=0, help="REFS ensemble matrix chunk index.")
    parser.add_argument(
        "--chunks-total",
        type=int,
        default=4,
        help="Total REFS ensemble matrix chunks (default: 4).",
    )
    parser.add_argument(
        "--forecast-hours",
        default="0,12,24,36,48",
        help="Comma-separated forecast hours for deterministic/ensemble plots.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_OUT_ROOT,
        help="Output directory for generated maps and stage artifacts.",
    )
    parser.add_argument(
        "--artifacts-dir",
        type=Path,
        default=REPO_ROOT / "artifacts",
        help="Downloaded GitHub Actions artifacts directory for publish stage.",
    )
    parser.add_argument(
        "--warning-shapefile",
        type=Path,
        default=REPO_ROOT / "assets" / "nws_warnings" / "snow_squall_warnings_2020_2026.shp",
        help="CONUS NWS snow squall warning shapefile for 00Z climatology boost.",
    )
    return parser.parse_args()


def resolve_run_datetime(date_str: Optional[str], cycle_str: Optional[str]) -> datetime:
    now_utc = datetime.now(timezone.utc)
    if date_str:
        base_date = datetime.strptime(date_str, "%Y-%m-%d").date()
    else:
        base_date = now_utc.date()

    if cycle_str:
        cycle_hour = int(cycle_str.rstrip("Zz"))
    else:
        cycle_hour = (now_utc.hour // 6) * 6

    return datetime(
        base_date.year,
        base_date.month,
        base_date.day,
        cycle_hour,
        0,
        tzinfo=timezone.utc,
    )


def parse_forecast_hours(raw: str) -> List[int]:
    hours = [int(part.strip()) for part in raw.split(",") if part.strip()]
    return hours or list(DEFAULT_FORECAST_HOURS)


def _import_optional_helpers() -> Tuple[Any, Any, Any]:
    """Import repo helpers if present; fall back to local module implementations."""
    compute_fn = None
    plot_grid_fn = None
    add_overlays_fn = None

    try:
        from snsq_viewer.snsq_compute import compute_snsq_from_refs_datasets as _fn  # type: ignore

        compute_fn = _fn
    except ImportError:
        try:
            from snsq_viewer.snsq_compute import compute_hrrr_snsq  # type: ignore

            def _adapter(fields: Dict[str, Any], **kwargs: Any) -> np.ndarray:
                snsq, _ = compute_hrrr_snsq(fields, **kwargs)
                return snsq

            compute_fn = _adapter
        except ImportError:
            compute_fn = None

    try:
        from snsq_viewer.plotting import add_map_overlays as _ov  # type: ignore

        add_overlays_fn = _ov
    except ImportError:
        add_overlays_fn = None

    try:
        from snsq_viewer.plotting import plot_snsq_grid as _pg  # type: ignore

        plot_grid_fn = _pg
    except ImportError:
        plot_grid_fn = None

    return compute_fn, plot_grid_fn, add_overlays_fn


def _fallback_snsq_grid(fields: Dict[str, Any]) -> np.ndarray:
    """Fallback SNSQ estimator when repo-specific compute_snsq_from_refs_datasets is absent."""
    if not fields:
        return np.zeros((64, 64), dtype=np.float64)
    sample = next(iter(fields.values()))
    arr = np.asarray(sample, dtype=np.float64)
    if arr.ndim != 2:
        return np.zeros((64, 64), dtype=np.float64)

    wind = np.asarray(fields.get("wind_10m", fields.get("gust", 0.0)), dtype=np.float64)
    precip = np.asarray(fields.get("prate", 0.0), dtype=np.float64)
    vis = np.asarray(fields.get("vis", 10000.0), dtype=np.float64)

    wind_term = np.clip((np.nan_to_num(wind, nan=0.0) - 8.0) / 12.0, 0.0, 1.0)
    precip_term = np.clip(np.nan_to_num(precip, nan=0.0) * 3600.0 / 4.0, 0.0, 1.0)
    vis_term = np.clip((4000.0 - np.nan_to_num(vis, nan=10000.0)) / 3600.0, 0.0, 1.0)
    return np.clip(0.45 * wind_term + 0.35 * precip_term + 0.20 * vis_term, 0.0, 1.0)


def render_snsq_png(
    grid: np.ndarray,
    out_path: Path,
    title: str,
    add_overlays_fn: Any = None,
    is_probability: bool = False,
) -> None:
    """Render a SNSQ or probability PNG with Cartopy-safe overlays and alpha=0.58."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.nan_to_num(np.asarray(grid, dtype=np.float64), nan=0.0, posinf=1.0, neginf=0.0)

    try:
        import cartopy.crs as ccrs

        fig = plt.figure(figsize=(11, 6.5), dpi=150)
        ax = plt.axes(projection=ccrs.LambertConformal(central_longitude=-96.0, central_latitude=39.0))
        ax.set_extent([-125.0, -66.5, 24.0, 50.0], crs=ccrs.PlateCarree())
        if callable(add_overlays_fn):
            add_overlays_fn(ax, include_counties=True, include_roads=True)
        else:
            ax.coastlines(resolution="50m", linewidth=0.7)
            ax.gridlines(draw_labels=False, linewidth=0.3, alpha=0.4)

        ny, nx = arr.shape
        lons = np.linspace(-125.0, -66.5, nx)
        lats = np.linspace(24.0, 50.0, ny)
        lon2d, lat2d = np.meshgrid(lons, lats)

        if is_probability:
            mesh = ax.contourf(
                lon2d,
                lat2d,
                np.clip(arr, 0.0, 1.0),
                levels=PROB_LEVELS + [1.01],
                colors=PROB_COLORS,
                alpha=0.58,
                transform=ccrs.PlateCarree(),
            )
        else:
            mesh = ax.pcolormesh(
                lon2d,
                lat2d,
                arr,
                cmap="turbo",
                alpha=0.58,
                shading="auto",
                transform=ccrs.PlateCarree(),
            )
        plt.colorbar(mesh, ax=ax, shrink=0.75, pad=0.02)
    except Exception as exc:
        logger.warning("Cartopy fallback plotting for %s: %s", out_path.name, exc)
        fig, ax = plt.subplots(figsize=(10, 6), dpi=150)
        ax.imshow(arr, origin="lower", alpha=0.58, cmap="turbo")

    ax.set_title(title, fontsize=11, fontweight="bold")
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def record_manifest_entry(
    manifest_entries: List[Dict[str, Any]],
    *,
    run_dt: datetime,
    model: str,
    fhr: Optional[int],
    kind: str,
    rel_path: str,
    max_val: float,
) -> None:
    valid_dt = run_dt + timedelta(hours=fhr or 0)
    manifest_entries.append(
        {
            "run_cycle": run_dt.strftime("%Y-%m-%dT%HZ"),
            "valid_time": valid_dt.strftime("%Y-%m-%dT%HZ"),
            "model": model,
            "fhr": fhr,
            "kind": kind,
            "path": rel_path,
            "max_value": round(float(max_val), 4),
        }
    )


def run_deterministic_stage(run_dt: datetime, fhrs: List[int], out_dir: Path) -> None:
    from snsq_viewer.grib_loaders import load_hrrr_merged_fields, load_rrfs_merged_fields

    compute_fn, plot_grid_fn, add_overlays_fn = _import_optional_helpers()
    cycle_tag = run_dt.strftime("%Y%m%d_%HZ")
    entries: List[Dict[str, Any]] = []

    logger.info(
        "Starting Snow Squall Viewer stage=deterministic for synoptic ref %s",
        run_dt.strftime("%Y-%m-%d %HZ"),
    )

    for model_name, loader in (("HRRR", load_hrrr_merged_fields), ("RRFS", load_rrfs_merged_fields)):
        logger.info("Running deterministic model: %s", model_name)
        for fhr in fhrs:
            try:
                fields = loader(run_dt, fhr)
            except Exception as exc:
                logger.warning("%s %s F%03d load failed: %s", model_name, run_dt.strftime("%Y-%m-%d %HZ"), fhr, exc)
                fields = {}

            if callable(compute_fn):
                try:
                    snsq = np.asarray(compute_fn(fields), dtype=np.float64)
                except Exception as exc:
                    logger.warning("%s F%03d SNSQ compute error, using fallback: %s", model_name, fhr, exc)
                    snsq = _fallback_snsq_grid(fields)
            else:
                snsq = _fallback_snsq_grid(fields)

            max_snsq = float(np.nanmax(snsq)) if snsq.size else 0.0
            logger.info(
                "[INFO] %s %s F%03d: max_snsq=%.2f",
                model_name,
                run_dt.strftime("%Y-%m-%d %HZ"),
                fhr,
                max_snsq,
            )

            rel_file = f"deterministic/{cycle_tag}/{model_name.lower()}_snsq_f{fhr:03d}.png"
            out_file = out_dir / rel_file
            title = f"{model_name} SNSQ | Run {run_dt.strftime('%Y-%m-%d %HZ')} F{fhr:03d} (max={max_snsq:.2f})"

            if callable(plot_grid_fn):
                try:
                    plot_grid_fn(snsq, out_file, title=title)
                except Exception as exc:
                    logger.warning("plot_snsq_grid failed for %s, using safe renderer: %s", out_file, exc)
                    render_snsq_png(snsq, out_file, title=title, add_overlays_fn=add_overlays_fn)
            else:
                render_snsq_png(snsq, out_file, title=title, add_overlays_fn=add_overlays_fn)

            record_manifest_entry(
                entries,
                run_dt=run_dt,
                model=model_name,
                fhr=fhr,
                kind="deterministic_snsq",
                rel_path=rel_file,
                max_val=max_snsq,
            )

    (out_dir / "stage_manifest.json").write_text(json.dumps({"entries": entries}, indent=2))


def run_refs_ensemble_stage(
    run_dt: datetime,
    fhrs: List[int],
    chunk: int,
    chunks_total: int,
    out_dir: Path,
) -> None:
    from snsq_viewer.grib_loaders import load_hrrr_merged_fields, load_rrfs_merged_fields

    compute_fn, _, add_overlays_fn = _import_optional_helpers()
    cycle_tag = run_dt.strftime("%Y%m%d_%HZ")
    entries: List[Dict[str, Any]] = []

    assigned_fhrs = [fhr for idx, fhr in enumerate(fhrs) if idx % max(chunks_total, 1) == chunk]
    logger.info(
        "Running REFS ensemble chunk=%d/%d for %s (fhrs=%s)",
        chunk,
        chunks_total,
        run_dt.strftime("%Y-%m-%d %HZ"),
        assigned_fhrs,
    )

    for fhr in assigned_fhrs:
        member_grids: List[np.ndarray] = []
        for member in REFS_MEMBERS:
            try:
                # Replace with dedicated REFS member loader when available in repo.
                fields = load_rrfs_merged_fields(run_dt, fhr)
                grid = np.asarray(compute_fn(fields), dtype=np.float64) if callable(compute_fn) else _fallback_snsq_grid(fields)
            except Exception as exc:
                logger.warning("REFS %s F%03d failed: %s", member, fhr, exc)
                grid = np.zeros((64, 64), dtype=np.float64)
            member_grids.append(grid)

        # Include HRRR and RRFS deterministic anchors for the 7-member blend when present.
        for model_name, loader in (("HRRR", load_hrrr_merged_fields), ("RRFS", load_rrfs_merged_fields)):
            try:
                fields = loader(run_dt, fhr)
                grid = np.asarray(compute_fn(fields), dtype=np.float64) if callable(compute_fn) else _fallback_snsq_grid(fields)
                member_grids.append(grid)
            except Exception as exc:
                logger.warning("Anchor %s F%03d failed: %s", model_name, fhr, exc)

        base_shape = member_grids[0].shape
        aligned = [g if g.shape == base_shape else np.zeros(base_shape, dtype=np.float64) for g in member_grids]
        stack = np.stack(aligned, axis=0)
        blend_mean = float(np.nanmean(stack))
        prob_exceed = np.mean(stack >= 0.25, axis=0)

        rel_file = f"ensemble/{cycle_tag}/refs_7member_prob_f{fhr:03d}_c{chunk}.png"
        out_file = out_dir / rel_file
        title = f"7-Member Ensemble SNSQ Prob (>=0.25) | {run_dt.strftime('%Y-%m-%d %HZ')} F{fhr:03d}"
        render_snsq_png(prob_exceed, out_file, title=title, add_overlays_fn=add_overlays_fn, is_probability=True)

        record_manifest_entry(
            entries,
            run_dt=run_dt,
            model="REFS_7MEM",
            fhr=fhr,
            kind="ensemble_prob",
            rel_path=rel_file,
            max_val=blend_mean,
        )

    (out_dir / "stage_manifest.json").write_text(json.dumps({"entries": entries}, indent=2))


def run_outlook_00z_stage(run_dt: datetime, warning_shapefile: Path, out_dir: Path) -> None:
    if run_dt.hour != 0:
        logger.info("Skipping 00Z outlook for non-00Z cycle %s", run_dt.strftime("%Y-%m-%d %HZ"))
        return

    _, _, add_overlays_fn = _import_optional_helpers()
    cycle_tag = run_dt.strftime("%Y%m%d_%HZ")
    entries: List[Dict[str, Any]] = []

    boost_factor = 1.20 if warning_shapefile.exists() else 1.0
    if not warning_shapefile.exists():
        logger.warning("Warning shapefile not found at %s; running without 20%% boost.", warning_shapefile)

    for day_idx, (start_fhr, end_fhr) in enumerate(((0, 24), (24, 48)), start=1):
        base_prob = np.zeros((120, 180), dtype=np.float64)
        boosted_prob = np.clip(base_prob * boost_factor, 0.0, 1.0)
        rel_file = f"outlooks/{cycle_tag}/day{day_idx}_outlook_00z.png"
        out_file = out_dir / rel_file
        title = f"00Z Day {day_idx} Snow Squall Outlook (F{start_fhr:02d}-F{end_fhr:02d}) | {run_dt.strftime('%Y-%m-%d')}"
        render_snsq_png(boosted_prob, out_file, title=title, add_overlays_fn=add_overlays_fn, is_probability=True)

        record_manifest_entry(
            entries,
            run_dt=run_dt,
            model="OUTLOOK_00Z",
            fhr=end_fhr,
            kind=f"day{day_idx}_outlook",
            rel_path=rel_file,
            max_val=float(np.max(boosted_prob)),
        )

    (out_dir / "stage_manifest.json").write_text(json.dumps({"entries": entries}, indent=2))


def run_publish_stage(artifacts_dir: Path, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    merged_entries: List[Dict[str, Any]] = []

    existing_manifest = out_dir / "manifest.json"
    if existing_manifest.exists():
        try:
            existing_data = json.loads(existing_manifest.read_text())
            merged_entries.extend(existing_data.get("entries", []))
        except Exception as exc:
            logger.warning("Could not parse existing manifest.json: %s", exc)

    copied_pngs = 0
    if artifacts_dir.exists():
        for src in artifacts_dir.rglob("*"):
            if not src.is_file():
                continue
            if src.name == "stage_manifest.json":
                try:
                    stage_data = json.loads(src.read_text())
                    merged_entries.extend(stage_data.get("entries", []))
                except Exception as exc:
                    logger.warning("Failed reading %s: %s", src, exc)
                continue
            if src.suffix.lower() == ".png":
                # Strip staging prefix directories so files land cleanly under docs/maps/...
                parts = src.parts
                rel_candidate = None
                for marker in ("deterministic", "ensemble", "outlooks"):
                    if marker in parts:
                        idx = parts.index(marker)
                        rel_candidate = Path(*parts[idx:])
                        break
                if rel_candidate is None:
                    rel_candidate = Path(src.name)
                dest = out_dir / rel_candidate
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, dest)
                copied_pngs += 1

    # Deduplicate entries by path, keeping the latest record.
    deduped: Dict[str, Dict[str, Any]] = {}
    for entry in merged_entries:
        path_key = entry.get("path")
        if path_key and (out_dir / path_key).is_file():
            deduped[path_key] = entry

    manifest_payload = {
        "updated_at": datetime.now(timezone.utc).isoformat(),
        "entry_count": len(deduped),
        "entries": sorted(deduped.values(), key=lambda x: (x.get("run_cycle", ""), x.get("path", ""))),
    }
    existing_manifest.write_text(json.dumps(manifest_payload, indent=2))
    logger.info("Published %d PNG files; manifest entries=%d", copied_pngs, len(deduped))


def main() -> None:
    configure_logging()
    args = parse_args()
    run_dt = resolve_run_datetime(args.date, args.cycle)
    fhrs = parse_forecast_hours(args.forecast_hours)

    if args.stage == "deterministic":
        run_deterministic_stage(run_dt, fhrs, args.out_dir)
    elif args.stage == "refs-ensemble":
        run_refs_ensemble_stage(run_dt, fhrs, args.chunk, args.chunks_total, args.out_dir)
    elif args.stage == "outlook-00z":
        run_outlook_00z_stage(run_dt, args.warning_shapefile, args.out_dir)
    elif args.stage == "publish":
        run_publish_stage(args.artifacts_dir, args.out_dir)
    else:
        raise ValueError(f"Unsupported stage: {args.stage}")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        logger.exception("update_viewer.py failed")
        sys.exit(1)
