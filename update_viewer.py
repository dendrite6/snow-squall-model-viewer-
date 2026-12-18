import argparse
from datetime import datetime, timezone
import gc
import glob
import json
import os
import matplotlib.pyplot as plt

from snsq_viewer.config import (
    ENSEMBLE_STEP_OFFSETS_HOURS,
    ENSEMBLE_WINDOW_HOURS,
    REFS_MEMBERS,
    latest_synoptic_dt,
)
from snsq_viewer.ensemble import build_refs_24hr_ensemble_windows, clear_ensemble_caches
from snsq_viewer.models import run_deterministic_model
from snsq_viewer.plotting import generate_deterministic_plots, generate_refs_ensemble_plots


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
        "--stage",
        choices=["all", "deterministic", "ensemble"],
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


def _collect_pngs(base_dir: str, docs_root: str = "docs") -> list[str]:
    found = []
    if not os.path.isdir(base_dir):
        return found
    for root, _, files in os.walk(base_dir):
        for fname in sorted(files):
            if fname.endswith(".png"):
                found.append(os.path.relpath(os.path.join(root, fname), docs_root).replace("\\", "/"))
    return found


def _write_manifest(manifest_path: str, ref_dt: datetime, generated_files: list[str], offsets: list[int]):
    os.makedirs(os.path.dirname(manifest_path) or ".", exist_ok=True)
    existing_maps: list[str] = []
    if os.path.isfile(manifest_path):
        try:
            with open(manifest_path, "r", encoding="utf-8") as fp:
                prev = json.load(fp)
                if isinstance(prev.get("maps"), list):
                    existing_maps = prev["maps"]
        except Exception:
            existing_maps = []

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
    for p in sorted(set(paths)):
        if not os.path.isfile(p):
            continue
        with open(p, "r", encoding="utf-8") as fp:
            data = json.load(fp)
        merged_maps.update(data.get("maps", []))
        if data.get("synoptic_reference_utc"):
            ref_utc = data["synoptic_reference_utc"]
        if isinstance(data.get("ensemble_24hr_step_offsets_hours"), list):
            offsets = sorted(set(offsets) | set(data["ensemble_24hr_step_offsets_hours"]))

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    out_doc = {
        "updated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "synoptic_reference_utc": ref_utc,
        "ensemble_24hr_step_offsets_hours": offsets,
        "maps": sorted(merged_maps),
    }
    with open(out_path, "w", encoding="utf-8") as fp:
        json.dump(out_doc, fp, indent=2)
    print(f"Merged {len(merged_maps)} maps into {out_path}.", flush=True)


def main():
    args = parse_args()
    if args.merge_manifests.strip():
        _merge_manifests(args.merge_manifests, args.manifest_path)
        return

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
        for model_key in ("hrrr", "rrfs"):
            print(f"Running deterministic model: {model_key.upper()}", flush=True)
            run_data = run_deterministic_model(model_key, explicit_init_dt=explicit_dt)
            if run_data is not None:
                det_runs[model_key] = run_data
                generate_deterministic_plots(run_data, out_root=args.out_dir)
                m_dir = os.path.join(args.out_dir, model_key, run_data["init_dt"].strftime("%Y%m%d_%HZ"))
                generated_files.extend(_collect_pngs(m_dir))
                _write_manifest(args.manifest_path, ref_dt, generated_files, offsets)
            plt.close("all")
            gc.collect()

    if args.stage in ("all", "ensemble"):
        print(f"Building 24-hr ensemble windows {offsets} (members={members})...", flush=True)
        ens_windows = build_refs_24hr_ensemble_windows(
            reference_dt=ref_dt,
            det_runs=det_runs,
            step_offsets_hours=offsets,
            window_hours=ENSEMBLE_WINDOW_HOURS,
            members=members,
        )
        for ens_win in ens_windows:
            generate_refs_ensemble_plots(ens_win, out_root=args.out_dir)
            step_tag = f"f{ens_win['start_offset_hr']:03d}_f{ens_win['end_offset_hr']:03d}"
            e_dir = os.path.join(args.out_dir, "refs_ensemble", ref_dt.strftime("%Y%m%d_%HZ"), step_tag)
            generated_files.extend(_collect_pngs(e_dir))
            _write_manifest(args.manifest_path, ref_dt, generated_files, offsets)
            plt.close("all")
            gc.collect()
        clear_ensemble_caches(clear_nn=True)

    _write_manifest(args.manifest_path, ref_dt, generated_files, offsets)
    print(f"Stage {args.stage} complete ({len(set(generated_files))} maps).", flush=True)


if __name__ == "__main__":
    main()
