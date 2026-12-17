import argparse
from datetime import datetime, timezone
import gc
import json
import os
import matplotlib.pyplot as plt

from snsq_viewer.config import ENSEMBLE_STEP_OFFSETS_HOURS, ENSEMBLE_WINDOW_HOURS, latest_synoptic_dt
from snsq_viewer.ensemble import build_refs_24hr_ensemble_windows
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
    return parser.parse_args()


def _write_manifest(ref_dt: datetime, generated_files: list[str]):
    os.makedirs("docs", exist_ok=True)
    manifest = {
        "updated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "synoptic_reference_utc": ref_dt.strftime("%Y-%m-%d %H:%M UTC"),
        "ensemble_24hr_step_offsets_hours": ENSEMBLE_STEP_OFFSETS_HOURS,
        "maps": sorted(set(generated_files)),
    }
    with open(os.path.join("docs", "manifest.json"), "w", encoding="utf-8") as fp:
        json.dump(manifest, fp, indent=2)


def main():
    args = parse_args()
    if args.init_time.strip():
        explicit_dt = datetime.strptime(args.init_time.strip(), "%Y-%m-%d %H:%M").replace(tzinfo=timezone.utc)
        if explicit_dt.hour not in (0, 6, 12, 18):
            raise ValueError("Only synoptic model runtimes (00Z, 06Z, 12Z, 18Z) are permitted.")
        ref_dt = explicit_dt
    else:
        explicit_dt = None
        ref_dt = latest_synoptic_dt(datetime.now(timezone.utc))

    print(f"Starting Snow Squall Model Viewer Pipeline for synoptic ref {ref_dt:%Y-%m-%d %H}Z", flush=True)
    det_runs = {}
    generated_files = []

    for model_key in ("hrrr", "rrfs"):
        print(f"Running deterministic model: {model_key.upper()}", flush=True)
        run_data = run_deterministic_model(model_key, explicit_init_dt=explicit_dt)
        if run_data is not None:
            det_runs[model_key] = run_data
            generate_deterministic_plots(run_data, out_root=args.out_dir)
            m_dir = os.path.join(args.out_dir, model_key, run_data["init_dt"].strftime("%Y%m%d_%HZ"))
            for root, _, files in os.walk(m_dir):
                for fname in sorted(files):
                    if fname.endswith(".png"):
                        generated_files.append(
                            os.path.relpath(os.path.join(root, fname), "docs").replace("\\", "/")
                        )
            _write_manifest(ref_dt, generated_files)
        plt.close("all")
        gc.collect()

    print("Building 24-hr stepped ensemble windows (+00h up to +60h)...", flush=True)
    ens_windows = build_refs_24hr_ensemble_windows(
        reference_dt=ref_dt,
        det_runs=det_runs,
        step_offsets_hours=ENSEMBLE_STEP_OFFSETS_HOURS,
        window_hours=ENSEMBLE_WINDOW_HOURS,
    )
    for ens_win in ens_windows:
        generate_refs_ensemble_plots(ens_win, out_root=args.out_dir)
        step_tag = f"f{ens_win['start_offset_hr']:03d}_f{ens_win['end_offset_hr']:03d}"
        e_dir = os.path.join(args.out_dir, "refs_ensemble", ref_dt.strftime("%Y%m%d_%HZ"), step_tag)
        if os.path.isdir(e_dir):
            for fname in sorted(os.listdir(e_dir)):
                if fname.endswith(".png"):
                    rel = os.path.relpath(os.path.join(e_dir, fname), "docs").replace("\\", "/")
                    if rel not in generated_files:
                        generated_files.append(rel)
        _write_manifest(ref_dt, generated_files)
        plt.close("all")
        gc.collect()

    _write_manifest(ref_dt, generated_files)
    print(f"Generated {len(set(generated_files))} maps. Manifest written to docs/manifest.json.", flush=True)


if __name__ == "__main__":
    main()
