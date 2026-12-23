from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gc
import glob
import json
import os

from snsq_viewer.config import (
    ENSEMBLE_STEP_OFFSETS_HOURS,
    ENSEMBLE_WINDOW_HOURS,
    REFS_MEMBERS,
    latest_synoptic_dt,
)


def parse_args():
    parser = argparse.ArgumentParser(description="Snow Squall Model Viewer Pipeline")
    parser.add_argument(
        "--init-time",
        type=str,
        default="",
        help="Synoptic initialization time (YYYY-MM-DD HH:MM), hour must be 00, 06, 12, or 18.",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default="docs/maps",
        help="Output directory for generated PNG maps.",
    )
    parser.add_argument(
        "--outlook-cycle",
        type=str,
        default="",
        help="Optional cycle subfolder under outlook maps (e.g. '00z', '06z', 'manual').",
    )
    parser.add_argument(
        "--stage",
        choices=["all", "deterministic", "ensemble", "outlook"],
        default="all",
        help="Pipeline stage to execute.",
    )
    parser.add_argument(
        "--windows",
        type=str,
        default="",
        help="Comma-separated 24-hr ensemble window start offsets (e.g. '0,12' or '24,36').",
    )
    parser.add_argument(
        "--members",
        type=str,
        default="",
        help="Comma-separated REFS members override (e.g. 'M01,M02,M03').",
    )
    parser.add_argument(
        "--include-deterministic",
        action="store_true",
        default=True,
        help="Include HRRR and RRFS in the ensemble (7-member blend up to F048, 6-member after).",
    )
    parser.add_argument(
        "--no-deterministic",
        dest="include_deterministic",
        action="store_false",
        help="Exclude HRRR and RRFS from the ensemble.",
    )
    parser.add_argument(
        "--allow-outlook-refetch",
        action="store_true",
        default=False,
        help="Allow fallback Herbie GRIB fetching inside outlook when det_runs is empty.",
    )
    parser.add_argument(
        "--force-outlook",
        action="store_true",
        help="Run outlook generation even when init hour is outside default outlook hours.",
    )
    parser.add_argument(
        "--manifest-path",
        type=str,
        default="docs/manifest.json",
        help="Path for manifest output.",
    )
    parser.add_argument(
        "--merge-manifests",
        type=str,
        default="",
        help="Glob or comma-separated manifest JSON paths to merge into --manifest-path and exit.",
    )
    return parser.parse_args()


def _normalize_docs_rel(path: str, docs_root: str = "docs") -> str:
    norm = path.replace("\\", "/")
    prefix = docs_root.rstrip("/") + "/"
    if norm.startswith(prefix):
        return norm[len(prefix):]
    if os.path.isabs(path):
        try:
            rel = os.path.relpath(path, docs_root).replace("\\", "/")
            if not rel.startswith("../"):
                return rel
        except ValueError:
            pass
    return os.path.relpath(path, docs_root).replace("\\", "/")


def _collect_pngs(base_dir: str, docs_root: str = "docs") -> list[str]:
    found = []
    if not os.path.isdir(base_dir):
        return found
    for root, _, files in os.walk(base_dir):
        for fname in sorted(files):
            if fname.endswith(".png"):
                found.append(_normalize_docs_rel(os.path.join(root, fname), docs_root))
    return found


def _to_docs_rel_pngs(paths: list[str] | None, docs_root: str = "docs") -> list[str]:
    if not paths:
        return []
    rel = []
    for p in paths:
        if isinstance(p, str) and p.endswith(".png"):
            rel.append(_normalize_docs_rel(p, docs_root))
    return rel


def _load_json_safe(path: str) -> dict | None:
    if not os.path.isfile(path) or os.path.getsize(path) == 0:
        return None
    try:
        with open(path, "r", encoding="utf-8") as fp:
            data = json.load(fp)
        return data if isinstance(data, dict) else None
    except (OSError, json.JSONDecodeError) as exc:
        print(f"[WARN] Skipping unreadable manifest {path}: {exc}", flush=True)
        return None


def _write_manifest(
    manifest_path: str,
    ref_dt: datetime,
    generated_files: list[str],
    offsets: list[int],
    replace_existing: bool = False,
):
    os.makedirs(os.path.dirname(manifest_path) or ".", exist_ok=True)
    existing_maps: list[str] = []
    if not replace_existing:
        prev = _load_json_safe(manifest_path)
        if prev and isinstance(prev.get("maps"), list):
            existing_maps = [m for m in prev["maps"] if isinstance(m, str)]

    manifest = {
        "updated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "synoptic_reference_utc": ref_dt.strftime("%Y-%m-%d %H:%M UTC"),
        "ensemble_24hr_step_offsets_hours": offsets,
        "maps": sorted(set(existing_maps) | set(generated_files)),
    }
    with open(manifest_path, "w", encoding="utf-8") as fp:
        json.dump(manifest, fp, indent=2)


def _merge_manifests(sources_spec: str, out_path: str):
    paths: list[str] = []
    for chunk in sources_spec.split(","):
        chunk = chunk.strip()
        if not chunk:
            continue
        matched = glob.glob(chunk)
        paths.extend(matched if matched else [chunk])

    merged_maps = set()
    ref_utc = ""
    offsets = list(ENSEMBLE_STEP_OFFSETS_HOURS)
    loaded_count = 0

    for p in sorted(set(paths)):
        if os.path.abspath(p) == os.path.abspath(out_path):
            continue
        data = _load_json_safe(p)
        if data is None:
            continue
        loaded_count += 1
        maps = data.get("maps")
        if isinstance(maps, list):
            merged_maps.update(m for m in maps if isinstance(m, str))
        if data.get("synoptic_reference_utc"):
            ref_utc = str(data["synoptic_reference_utc"])
        if isinstance(data.get("ensemble_24hr_step_offsets_hours"), list):
            offsets = sorted(set(offsets) | set(data["ensemble_24hr_step_offsets_hours"]))

    if loaded_count == 0:
        existing = _load_json_safe(out_path)
        if existing and isinstance(existing.get("maps"), list):
            merged_maps.update(m for m in existing["maps"] if isinstance(m, str))
            ref_utc = str(existing.get("synoptic_reference_utc", ""))

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    out_doc = {
        "updated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "synoptic_reference_utc": ref_utc,
        "ensemble_24hr_step_offsets_hours": offsets,
        "maps": sorted(merged_maps),
    }
    with open(out_path, "w", encoding="utf-8") as fp:
        json.dump(out_doc, fp, indent=2)
    print(f"Merged {loaded_count} manifests ({len(merged_maps)} maps) into {out_path}.", flush=True)


def main():
    args = parse_args()
    if args.merge_manifests.strip():
        _merge_manifests(args.merge_manifests, args.manifest_path)
        return

    import matplotlib.pyplot as plt
    from snsq_viewer.ensemble import build_refs_24hr_ensemble_windows, clear_ensemble_caches
    from snsq_viewer.models import run_deterministic_model
    from snsq_viewer.outlook import build_snow_squall_outlooks
    from snsq_viewer.plotting import (
        generate_deterministic_plots,
        generate_refs_ensemble_plots,
        generate_snow_squall_outlook_plots,
    )

    if args.init_time.strip():
        explicit_dt = datetime.strptime(args.init_time.strip(), "%Y-%m-%d %H:%M").replace(tzinfo=timezone.utc)
        if explicit_dt.hour not in (0, 6, 12, 18):
            raise ValueError("Only synoptic model runtimes (00Z, 06Z, 12Z, 18Z) are permitted.")
        ref_dt = explicit_dt
    else:
        explicit_dt = None
        ref_dt = latest_synoptic_dt(datetime.now(timezone.utc))

    offsets = (
        [int(x.strip()) for x in args.windows.split(",") if x.strip()]
        if args.windows.strip()
        else list(ENSEMBLE_STEP_OFFSETS_HOURS)
    )
    members = (
        [x.strip().upper() for x in args.members.split(",") if x.strip()]
        if args.members.strip()
        else list(REFS_MEMBERS)
    )

    print(
        f"Starting Snow Squall Viewer stage={args.stage} for synoptic ref {ref_dt:%Y-%m-%d %H}Z",
        flush=True,
    )
    det_runs = {}
    generated_files: list[str] = []

    if args.stage in ("all", "deterministic"):
        det_files: list[str] = []
        for model_key in ("hrrr", "rrfs"):
            print(f"Running deterministic model: {model_key.upper()}", flush=True)
            run_data = run_deterministic_model(model_key, explicit_init_dt=explicit_dt)
            if run_data is not None:
                det_runs[model_key] = run_data
                plot_paths = generate_deterministic_plots(run_data, out_root=args.out_dir)
                rel_plots = _to_docs_rel_pngs(plot_paths)
                if not rel_plots:
                    init_tag = run_data["init_dt"].strftime("%Y%m%d_%HZ")
                    m_dir = os.path.join(args.out_dir, model_key, init_tag)
                    rel_plots = _collect_pngs(m_dir) or _collect_pngs(os.path.join(args.out_dir, model_key))
                det_files.extend(rel_plots)
                generated_files.extend(rel_plots)
                _write_manifest(args.manifest_path, ref_dt, det_files, offsets, replace_existing=True)
            plt.close("all")
            gc.collect()

    if args.stage in ("all", "ensemble"):
        print(
            f"Building 24-hr ensemble windows {offsets} (members={members}, "
            f"include_deterministic={args.include_deterministic})...",
            flush=True,
        )
        ens_windows = build_refs_24hr_ensemble_windows(
            reference_dt=ref_dt,
            det_runs=det_runs,
            step_offsets_hours=offsets,
            window_hours=ENSEMBLE_WINDOW_HOURS,
            members=members,
            include_deterministic=args.include_deterministic,
        )
        ens_files: list[str] = []
        for ens_win in ens_windows:
            plot_paths = generate_refs_ensemble_plots(ens_win, out_root=args.out_dir)
            rel_plots = _to_docs_rel_pngs(plot_paths)
            if not rel_plots:
                step_tag = f"f{ens_win['start_offset_hr']:03d}_f{ens_win['end_offset_hr']:03d}"
                e_dir = os.path.join(args.out_dir, "refs_ensemble", ref_dt.strftime("%Y%m%d_%HZ"), step_tag)
                rel_plots = _collect_pngs(e_dir)
            ens_files.extend(rel_plots)
            generated_files.extend(rel_plots)
            _write_manifest(args.manifest_path, ref_dt, ens_files, offsets, replace_existing=True)
            plt.close("all")
            gc.collect()
        clear_ensemble_caches(clear_nn=True)

    if args.stage in ("all", "outlook"):
        cycle_slug = (args.outlook_cycle or f"{ref_dt.hour:02d}z").strip().lower()
        outlook_out_root = os.path.join(args.out_dir, "outlook", cycle_slug)
        outlooks = build_snow_squall_outlooks(
            init_dt=ref_dt,
            det_runs=det_runs,
            members=members,
            include_deterministic=args.include_deterministic,
            force_hour=args.force_outlook,
            allow_refetch=args.allow_outlook_refetch,
        )
        init_tag = ref_dt.strftime("%Y%m%d_%HZ")
        olk_files: list[str] = []
        for olk in outlooks:
            plot_paths = generate_snow_squall_outlook_plots(olk, out_root=outlook_out_root)
            rel_plots = _to_docs_rel_pngs(plot_paths)
            if not rel_plots:
                for cand in (
                    os.path.join(outlook_out_root, "outlook", init_tag),
                    os.path.join(outlook_out_root, init_tag),
                ):
                    if os.path.isdir(cand):
                        rel_plots.extend(_collect_pngs(cand))
            olk_files.extend(rel_plots)
            generated_files.extend(rel_plots)
            _write_manifest(args.manifest_path, ref_dt, olk_files, offsets, replace_existing=True)
            plt.close("all")
            gc.collect()
        if not outlooks:
            _write_manifest(args.manifest_path, ref_dt, [], offsets, replace_existing=True)

    if not os.path.isfile(args.manifest_path):
        _write_manifest(args.manifest_path, ref_dt, generated_files, offsets, replace_existing=True)
    print(f"Stage {args.stage} complete ({len(set(generated_files))} maps).", flush=True)


if __name__ == "__main__":
    main()
