#!/usr/bin/env python3
"""Resumable scene-by-scene batch runner for align_burst_v1.py.

Eligibility is read from the authoritative scene split manifest. By default, only
scenes with no geometry-review flag, complete source files, matching burst counts,
and paired spatial-loss readiness are processed. Scenes are run sequentially to
avoid excessive RAW decode memory pressure.
"""
from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

REQUIRED_OUTPUTS = (
    "aligned_burst_v1.npz",
    "alignment_frame_diagnostics_v1.csv",
    "metadata_reference_ranking_v1.csv",
    "alignment_report_v1.json",
)


def as_bool(value: object) -> bool:
    return str(value).strip().lower() in {"true", "1", "yes", "y"}


def eligible(row: dict[str, str]) -> tuple[bool, str]:
    checks = [
        (not as_bool(row.get("crop_mismatch_requires_geometry_review", "")), "geometry_review_required"),
        (as_bool(row.get("all_source_files_present", "")), "source_files_incomplete"),
        (as_bool(row.get("burst_count_matches_manifest", "")), "burst_count_mismatch"),
        (as_bool(row.get("paired_spatial_loss_ready", "")), "not_paired_spatial_loss_ready"),
        (as_bool(row.get("burst_directory_exists", "")), "burst_directory_missing"),
        (as_bool(row.get("selected_reference_file_exists", "")), "official_reference_missing"),
    ]
    for passed, reason in checks:
        if not passed:
            return False, reason
    return True, "eligible"


def outputs_complete(scene_dir: Path, expected_burst: int, policy: str) -> bool:
    if not all((scene_dir / name).is_file() and (scene_dir / name).stat().st_size > 0
               for name in REQUIRED_OUTPUTS):
        return False
    try:
        report = json.loads((scene_dir / "alignment_report_v1.json").read_text(encoding="utf-8"))
        if report.get("scene_id") != scene_dir.name:
            return False
        if report.get("selected_reference", {}).get("policy") != policy:
            return False
        if int(report.get("burst_length", -1)) != expected_burst:
            return False
        import pandas as pd
        diag = pd.read_csv(scene_dir / "alignment_frame_diagnostics_v1.csv")
        if len(diag) != expected_burst:
            return False
        if not (diag["status"].astype(str).isin(["OK", "REFERENCE"]).all()):
            return False
        return True
    except Exception:
        return False


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "scene", "split", "burst_length", "status", "reason", "return_code",
        "started_utc", "finished_utc", "elapsed_seconds", "output_directory", "log_file",
    ]
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    p = argparse.ArgumentParser(description="Resumable batch runner for metadata-adaptive RAW burst MFA.")
    p.add_argument("--dataset-root", type=Path, required=True)
    p.add_argument("--metadata-csv", type=Path, required=True)
    p.add_argument("--split-manifest", type=Path, required=True)
    p.add_argument("--alignment-script", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--reference-policy", choices=("official", "metadata"), default="official")
    p.add_argument("--flow-scale", type=float, default=0.5)
    p.add_argument("--phase-response-threshold", type=float, default=0.20)
    p.add_argument("--max-global-shift", type=float, default=24.0)
    p.add_argument("--fb-threshold", type=float, default=1.5)
    p.add_argument("--force-dense", action="store_true")
    p.add_argument("--splits", nargs="+", default=["train", "validation", "test"],
                   choices=["train", "validation", "test"])
    p.add_argument("--retry-failures", action="store_true",
                   help="Re-run scenes even if a prior batch CSV marks them FAILED.")
    args = p.parse_args()

    for required in (args.dataset_root, args.metadata_csv, args.split_manifest, args.alignment_script):
        if not required.exists():
            p.error(f"Required path does not exist: {required}")

    import pandas as pd
    manifest = pd.read_csv(args.split_manifest, dtype={"scene": str, "split": str})
    needed = {"scene", "split", "burst_length", "crop_mismatch_requires_geometry_review",
              "all_source_files_present", "burst_count_matches_manifest",
              "paired_spatial_loss_ready", "burst_directory_exists", "selected_reference_file_exists"}
    missing = sorted(needed - set(manifest.columns))
    if missing:
        p.error(f"Manifest is missing required columns: {missing}")
    if manifest["scene"].duplicated().any():
        p.error("Manifest contains duplicate scene IDs; refusing ambiguous batch.")

    batch_dir = args.output_dir / "_batch_v1"
    logs_dir = batch_dir / "scene_logs"
    batch_dir.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)
    status_csv = batch_dir / "batch_alignment_status_v1.csv"
    summary_json = batch_dir / "batch_alignment_summary_v1.json"

    previous = {}
    if status_csv.exists():
        try:
            with status_csv.open(newline="", encoding="utf-8-sig") as f:
                previous = {r["scene"]: r for r in csv.DictReader(f)}
        except Exception:
            previous = {}

    records: list[dict] = []
    selected = manifest[manifest["split"].str.lower().isin([s.lower() for s in args.splits])]
    eligible_rows = []
    excluded_rows = []
    for row in selected.to_dict(orient="records"):
        ok, reason = eligible(row)
        (eligible_rows if ok else excluded_rows).append((row, reason))

    print(f"Manifest scenes: {len(manifest)}")
    print(f"Selected split scenes: {len(selected)} ({', '.join(args.splits)})")
    print(f"Eligible scenes: {len(eligible_rows)}")
    print(f"Excluded scenes: {len(excluded_rows)}")
    for row, reason in excluded_rows:
        print(f"  EXCLUDED {row['scene']}: {reason}")
    print(f"Reference policy: {args.reference_policy}")
    print("Execution: sequential; existing valid outputs are preserved and skipped.")

    for number, (row, _) in enumerate(eligible_rows, start=1):
        scene = str(row["scene"])
        burst_length = int(row["burst_length"])
        scene_dir = args.output_dir / scene
        old = previous.get(scene, {})
        started = datetime.now(timezone.utc).isoformat()
        t0 = time.time()

        if outputs_complete(scene_dir, burst_length, args.reference_policy):
            record = {
                "scene": scene, "split": row["split"], "burst_length": burst_length,
                "status": "SKIPPED_ALREADY_COMPLETE", "reason": "validated_outputs_exist",
                "return_code": 0, "started_utc": started,
                "finished_utc": datetime.now(timezone.utc).isoformat(),
                "elapsed_seconds": 0.0, "output_directory": str(scene_dir), "log_file": "",
            }
            print(f"[{number}/{len(eligible_rows)}] SKIP {scene}: outputs already complete")
            records.append(record)
            write_csv(status_csv, records)
            continue

        if old.get("status") == "FAILED" and not args.retry_failures:
            record = {
                "scene": scene, "split": row["split"], "burst_length": burst_length,
                "status": "NOT_RETRIED", "reason": "previous_failure_use_--retry-failures",
                "return_code": old.get("return_code", ""), "started_utc": started,
                "finished_utc": datetime.now(timezone.utc).isoformat(),
                "elapsed_seconds": 0.0, "output_directory": str(scene_dir), "log_file": old.get("log_file", ""),
            }
            print(f"[{number}/{len(eligible_rows)}] HOLD {scene}: previous failure; use --retry-failures")
            records.append(record)
            write_csv(status_csv, records)
            continue

        cmd = [sys.executable, str(args.alignment_script),
               "--dataset-root", str(args.dataset_root),
               "--metadata-csv", str(args.metadata_csv),
               "--split-manifest", str(args.split_manifest),
               "--output-dir", str(args.output_dir),
               "--scene", scene,
               "--reference-policy", args.reference_policy,
               "--flow-scale", str(args.flow_scale),
               "--phase-response-threshold", str(args.phase_response_threshold),
               "--max-global-shift", str(args.max_global_shift),
               "--fb-threshold", str(args.fb_threshold)]
        if args.force_dense:
            cmd.append("--force-dense")

        log_file = logs_dir / f"{scene}.log"
        print(f"[{number}/{len(eligible_rows)}] RUN  {scene} ({row['split']}, {burst_length} frames)", flush=True)
        try:
            result = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
            elapsed = time.time() - t0
            with log_file.open("w", encoding="utf-8") as f:
                f.write("COMMAND:\n" + subprocess.list2cmdline(cmd) + "\n\nSTDOUT:\n")
                f.write(result.stdout or "")
                f.write("\n\nSTDERR:\n")
                f.write(result.stderr or "")
            complete = result.returncode == 0 and outputs_complete(scene_dir, burst_length, args.reference_policy)
            status = "SUCCESS" if complete else "FAILED"
            reason = "" if complete else (f"exit_code_{result.returncode}" if result.returncode else "output_validation_failed")
            record = {
                "scene": scene, "split": row["split"], "burst_length": burst_length,
                "status": status, "reason": reason, "return_code": result.returncode,
                "started_utc": started, "finished_utc": datetime.now(timezone.utc).isoformat(),
                "elapsed_seconds": round(elapsed, 2), "output_directory": str(scene_dir),
                "log_file": str(log_file),
            }
            print(f"    {status} ({elapsed/60:.1f} min)" + (f" - {reason}" if reason else ""), flush=True)
        except Exception as exc:
            elapsed = time.time() - t0
            log_file.write_text(f"BATCH RUNNER EXCEPTION:\n{type(exc).__name__}: {exc}\n", encoding="utf-8")
            record = {
                "scene": scene, "split": row["split"], "burst_length": burst_length,
                "status": "FAILED", "reason": f"runner_exception: {type(exc).__name__}: {exc}",
                "return_code": -1, "started_utc": started,
                "finished_utc": datetime.now(timezone.utc).isoformat(),
                "elapsed_seconds": round(elapsed, 2), "output_directory": str(scene_dir),
                "log_file": str(log_file),
            }
        records.append(record)
        write_csv(status_csv, records)

    # Include previously recorded successful scenes not encountered in this invocation only
    # when the user intentionally selected a subset of splits.
    counts = {}
    for r in records:
        counts[r["status"]] = counts.get(r["status"], 0) + 1
    summary = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "manifest_scene_count": int(len(manifest)),
        "selected_splits": args.splits,
        "selected_scene_count": int(len(selected)),
        "eligible_scene_count": len(eligible_rows),
        "excluded_scene_count": len(excluded_rows),
        "reference_policy": args.reference_policy,
        "status_counts_this_run": counts,
        "status_csv": str(status_csv),
        "scene_logs_directory": str(logs_dir),
        "note": "Test-split MFA is deterministic preprocessing only; do not use test scenes for tuning or model selection.",
    }
    summary_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\nBATCH SUMMARY")
    print(json.dumps(summary, indent=2))
    return 1 if counts.get("FAILED", 0) else 0


if __name__ == "__main__":
    raise SystemExit(main())
