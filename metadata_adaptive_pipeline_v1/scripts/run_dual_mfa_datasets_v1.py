#!/usr/bin/env python3
"""Build two separate scene-aligned MFA datasets: official and metadata-selected.

This orchestrator runs the existing scene batch runner twice with identical
alignment settings, changing only --reference-policy. Output roots are isolated:
  <output-root>/alignment_official_v1/<scene>/...
  <output-root>/alignment_metadata_v1/<scene>/...

The scene manifest remains authoritative for split membership and eligibility.
The three geometry-review scenes are excluded by the same eligibility checks as
run_batch_alignment_v1.py.
"""
from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

SUCCESS_STATUSES = {"SUCCESS", "SKIPPED_ALREADY_COMPLETE"}


def as_bool(value: Any) -> bool:
    return str(value).strip().lower() in {"true", "1", "yes", "y"}


def eligibility(row: dict[str, Any]) -> tuple[bool, str]:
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


def read_status(path: Path) -> dict[str, dict[str, str]]:
    if not path.exists():
        return {}
    with path.open("r", newline="", encoding="utf-8-sig") as f:
        return {row["scene"]: row for row in csv.DictReader(f)}


def read_report(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def launch_batch(
    policy: str,
    args: argparse.Namespace,
    policy_output: Path,
    logs_dir: Path,
) -> int:
    cmd = [
        sys.executable,
        str(args.batch_runner),
        "--dataset-root", str(args.dataset_root),
        "--metadata-csv", str(args.metadata_csv),
        "--split-manifest", str(args.split_manifest),
        "--alignment-script", str(args.alignment_script),
        "--output-dir", str(policy_output),
        "--reference-policy", policy,
        "--flow-scale", str(args.flow_scale),
        "--phase-response-threshold", str(args.phase_response_threshold),
        "--max-global-shift", str(args.max_global_shift),
        "--fb-threshold", str(args.fb_threshold),
        "--splits", *args.splits,
    ]
    if args.force_dense:
        cmd.append("--force-dense")
    if args.retry_failures:
        cmd.append("--retry-failures")

    log_path = logs_dir / f"{policy}_batch.log"
    print("\n" + "=" * 78, flush=True)
    print(f"STARTING {policy.upper()} REFERENCE DATASET", flush=True)
    print(f"Output: {policy_output}", flush=True)
    print("=" * 78, flush=True)
    start_record = {
        "policy": policy,
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "command": cmd,
        "output_directory": str(policy_output),
        "log_file": str(log_path),
        "status": "RUNNING",
    }
    (logs_dir / f"{policy}_run_status.json").write_text(
        json.dumps(start_record, indent=2), encoding="utf-8"
    )

    return_code = -1
    with log_path.open("w", encoding="utf-8") as log:
        log.write("COMMAND:\n" + subprocess.list2cmdline(cmd) + "\n\nOUTPUT:\n")
        log.flush()
        try:
            process = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
            )
            assert process.stdout is not None
            for line in process.stdout:
                sys.stdout.write(line)
                sys.stdout.flush()
                log.write(line)
                log.flush()
            return_code = process.wait()
        except KeyboardInterrupt:
            try:
                process.terminate()  # type: ignore[possibly-undefined]
            except Exception:
                pass
            raise
        except Exception as exc:
            log.write(f"\nORCHESTRATOR ERROR: {type(exc).__name__}: {exc}\n")
            return_code = -1

    end_record = {
        **start_record,
        "finished_utc": datetime.now(timezone.utc).isoformat(),
        "return_code": return_code,
        "status": "COMPLETED" if return_code == 0 else "COMPLETED_WITH_FAILURES",
    }
    (logs_dir / f"{policy}_run_status.json").write_text(
        json.dumps(end_record, indent=2), encoding="utf-8"
    )
    print(f"\n{policy.upper()} batch process finished with exit code {return_code}.", flush=True)
    return return_code


def build_dataset_manifest(
    manifest_rows: list[dict[str, Any]],
    selected_splits: list[str],
    output_root: Path,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    policy_roots = {
        "official": output_root / "alignment_official_v1",
        "metadata": output_root / "alignment_metadata_v1",
    }
    policy_status = {
        policy: read_status(root / "_batch_v1" / "batch_alignment_status_v1.csv")
        for policy, root in policy_roots.items()
    }

    rows_out: list[dict[str, Any]] = []
    for row in manifest_rows:
        scene = str(row["scene"])
        split = str(row["split"]).lower()
        selected = split in {s.lower() for s in selected_splits}
        eligible, reason = eligibility(row) if selected else (False, "split_not_selected")
        out: dict[str, Any] = {
            "scene": scene,
            "split": split,
            "burst_length": row.get("burst_length", ""),
            "eligible": eligible,
            "eligibility_reason": reason,
        }
        for policy, root in policy_roots.items():
            policy_row = policy_status[policy].get(scene, {})
            status = policy_row.get("status", "NOT_RUN" if eligible else ("EXCLUDED" if selected else "NOT_SELECTED_SPLIT"))
            out[f"{policy}_status"] = status
            out[f"{policy}_output_directory"] = str(root / scene) if eligible else ""
            out[f"{policy}_log_file"] = policy_row.get("log_file", "")
            report = read_report(root / scene / "alignment_report_v1.json") if eligible else {}
            selected_ref = report.get("selected_reference", {})
            official_ref = report.get("official_reference", {})
            metadata_ref = report.get("metadata_candidate", {})
            out[f"{policy}_selected_reference_index"] = selected_ref.get("index", "")
            out[f"{policy}_selected_reference_file"] = selected_ref.get("file", "")
            out[f"{policy}_official_reference_index"] = official_ref.get("index", "")
            out[f"{policy}_official_reference_file"] = official_ref.get("file", "")
            out[f"{policy}_metadata_candidate_index"] = metadata_ref.get("index", "")
            out[f"{policy}_metadata_candidate_file"] = metadata_ref.get("file", "")
            out[f"{policy}_alignment_methods"] = json.dumps(report.get("alignment_methods", {}), sort_keys=True)
            out[f"{policy}_mean_valid_fraction"] = report.get("mean_valid_fraction", "")
            ranking_path = root / scene / "metadata_reference_ranking_v1.csv"
            out[f"{policy}_ranking_audit_exists"] = ranking_path.is_file()

        off_index = out.get("official_selected_reference_index", "")
        meta_index = out.get("metadata_selected_reference_index", "")
        out["reference_policies_disagree"] = (
            bool(off_index != "" and meta_index != "" and str(off_index) != str(meta_index))
        )
        rows_out.append(out)

    # A compact integrity summary across the two independently stored datasets.
    eligible_rows = [r for r in rows_out if r["eligible"]]
    both_success = [
        r for r in eligible_rows
        if r["official_status"] in SUCCESS_STATUSES
        and r["metadata_status"] in SUCCESS_STATUSES
        and r["official_ranking_audit_exists"]
        and r["metadata_ranking_audit_exists"]
    ]
    summary = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "manifest_scene_count": len(rows_out),
        "selected_splits": selected_splits,
        "eligible_scene_count": len(eligible_rows),
        "excluded_or_not_selected_count": len(rows_out) - len(eligible_rows),
        "official_dataset": {
            "output_directory": str(policy_roots["official"]),
            "status_counts": _status_counts(rows_out, "official_status"),
            "complete_scene_count": sum(r["official_status"] in SUCCESS_STATUSES for r in eligible_rows),
        },
        "metadata_dataset": {
            "output_directory": str(policy_roots["metadata"]),
            "status_counts": _status_counts(rows_out, "metadata_status"),
            "complete_scene_count": sum(r["metadata_status"] in SUCCESS_STATUSES for r in eligible_rows),
        },
        "both_datasets_complete_scene_count": len(both_success),
        "reference_selection_disagreement_count": sum(r["reference_policies_disagree"] for r in eligible_rows),
        "reference_selection_agreement_count": sum(
            bool(r["official_selected_reference_index"] != "" and
                 str(r["official_selected_reference_index"]) == str(r["metadata_selected_reference_index"]))
            for r in eligible_rows
        ),
        "ranking_audit_files_required_for_each_successful_scene": True,
        "note": (
            "The two datasets use identical alignment parameters and differ only in reference policy. "
            "The metadata selector is experimental; its NoiseProfile mean is a coarse proxy, not a "
            "validated physical noise estimate. Keep test split isolated from tuning and model selection."
        ),
    }
    return rows_out, summary


def _status_counts(rows: list[dict[str, Any]], key: str) -> dict[str, int]:
    counts: dict[str, int] = {}
    for row in rows:
        status = str(row.get(key, ""))
        counts[status] = counts.get(status, 0) + 1
    return counts


def main() -> int:
    p = argparse.ArgumentParser(description="Create official-reference and metadata-reference MFA datasets.")
    p.add_argument("--dataset-root", type=Path, required=True)
    p.add_argument("--metadata-csv", type=Path, required=True)
    p.add_argument("--split-manifest", type=Path, required=True)
    p.add_argument("--alignment-script", type=Path, required=True)
    p.add_argument("--batch-runner", type=Path, required=True)
    p.add_argument("--output-root", type=Path, required=True)
    p.add_argument("--splits", nargs="+", default=["train", "validation", "test"],
                   choices=["train", "validation", "test"])
    p.add_argument("--flow-scale", type=float, default=0.5)
    p.add_argument("--phase-response-threshold", type=float, default=0.20)
    p.add_argument("--max-global-shift", type=float, default=24.0)
    p.add_argument("--fb-threshold", type=float, default=1.5)
    p.add_argument("--force-dense", action="store_true")
    p.add_argument("--retry-failures", action="store_true")
    args = p.parse_args()

    required = [args.dataset_root, args.metadata_csv, args.split_manifest,
                args.alignment_script, args.batch_runner]
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        p.error("Required paths do not exist: " + ", ".join(missing))
    if not args.dataset_root.is_dir():
        p.error(f"Dataset root is not a directory: {args.dataset_root}")

    import pandas as pd
    manifest = pd.read_csv(args.split_manifest, dtype={"scene": str, "split": str})
    required_columns = {
        "scene", "split", "burst_length", "crop_mismatch_requires_geometry_review",
        "all_source_files_present", "burst_count_matches_manifest", "paired_spatial_loss_ready",
        "burst_directory_exists", "selected_reference_file_exists",
    }
    missing_columns = sorted(required_columns - set(manifest.columns))
    if missing_columns:
        p.error(f"Scene manifest missing required columns: {missing_columns}")
    if manifest["scene"].duplicated().any():
        p.error("Scene manifest contains duplicate scene IDs")

    manifest_rows = manifest.to_dict(orient="records")
    output_root = args.output_root
    output_root.mkdir(parents=True, exist_ok=True)
    logs_dir = output_root / "_dual_batch_v1"
    logs_dir.mkdir(parents=True, exist_ok=True)

    eligible_count = sum(
        eligibility(row)[0] and str(row["split"]).lower() in {s.lower() for s in args.splits}
        for row in manifest_rows
    )
    excluded_count = sum(str(row["split"]).lower() in {s.lower() for s in args.splits} for row in manifest_rows) - eligible_count
    print(f"Manifest scenes: {len(manifest_rows)}", flush=True)
    print(f"Splits selected: {', '.join(args.splits)}", flush=True)
    print(f"Eligible scenes for EACH dataset: {eligible_count}", flush=True)
    print(f"Excluded scenes: {excluded_count}", flush=True)
    print("Datasets: official-reference and metadata-selected-reference", flush=True)
    print("The two policy outputs will be stored in separate directories.", flush=True)

    policy_return_codes: dict[str, int] = {}
    for policy, directory_name in [
        ("official", "alignment_official_v1"),
        ("metadata", "alignment_metadata_v1"),
    ]:
        policy_output = output_root / directory_name
        policy_output.mkdir(parents=True, exist_ok=True)
        policy_return_codes[policy] = launch_batch(policy, args, policy_output, logs_dir)

    dataset_rows, summary = build_dataset_manifest(manifest_rows, args.splits, output_root)
    summary["batch_process_return_codes"] = policy_return_codes
    summary["dataset_manifest_csv"] = str(logs_dir / "mfa_dataset_manifest_v1.csv")
    summary["summary_json"] = str(logs_dir / "dual_mfa_dataset_summary_v1.json")

    manifest_out = logs_dir / "mfa_dataset_manifest_v1.csv"
    if dataset_rows:
        with manifest_out.open("w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=list(dataset_rows[0].keys()))
            writer.writeheader()
            writer.writerows(dataset_rows)
    (logs_dir / "dual_mfa_dataset_summary_v1.json").write_text(
        json.dumps(summary, indent=2, default=str), encoding="utf-8"
    )

    print("\nDUAL MFA DATASET SUMMARY", flush=True)
    print(json.dumps(summary, indent=2, default=str), flush=True)
    any_failure = any(code != 0 for code in policy_return_codes.values())
    any_incomplete = summary["both_datasets_complete_scene_count"] != eligible_count
    return 1 if any_failure or any_incomplete else 0


if __name__ == "__main__":
    raise SystemExit(main())
