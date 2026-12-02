#!/usr/bin/env python3
"""Batch preparation of HDR+ 2017 RAW supervision targets.

Only manifest-approved train/validation scenes are processed. Test scenes are
excluded by construction. Metadata-reference indices are read from the already
completed metadata-policy alignment NPZs; the selector is never recomputed.

Output per scene:
  metadata/<scene>/target_raw_aligned_v1.npz
  metadata/<scene>/target_registration_report_v1.json

Batch output:
  supervision_target_batch_summary_v1.csv
  supervision_target_batch_summary_v1.json
"""
from __future__ import annotations

import argparse
import json
import sys
import traceback
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd


SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import align_burst_v1 as align  # noqa: E402


DEFAULT_MANIFEST = Path(
    "outputs/metadata_adaptive_pipeline_v1/evaluation/scene_split_manifest_v1.csv"
)
DEFAULT_ALIGNMENT_ROOT = Path(
    "outputs/metadata_adaptive_pipeline_v1/mfa_datasets_v1/alignment_metadata_v1"
)
DEFAULT_OUTPUT_ROOT = Path(
    "outputs/metadata_adaptive_pipeline_v1/supervision_targets_v1"
)
CHANNEL_ORDER = ["R", "G_on_R_row", "G_on_B_row", "B"]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Prepare metadata-reference-aligned HDR+ RAW targets for train/validation scenes."
    )
    p.add_argument("--project-root", type=Path, default=Path("."))
    p.add_argument("--dataset-root", type=Path, required=True,
                   help="HDR+ dataset root containing bursts/ and results_20171023/.")
    p.add_argument("--split-manifest", type=Path, default=DEFAULT_MANIFEST)
    p.add_argument("--metadata-alignment-root", type=Path, default=DEFAULT_ALIGNMENT_ROOT,
                   help="Directory containing <scene>/aligned_burst_v1.npz for metadata policy.")
    p.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    p.add_argument("--splits", nargs="+", choices=("train", "validation"),
                   default=("train", "validation"))
    p.add_argument("--scene", type=str, default=None,
                   help="Optional single-scene smoke test; scene must be eligible and in selected splits.")
    p.add_argument("--flow-scale", type=float, default=0.5)
    p.add_argument("--fb-threshold", type=float, default=1.5)
    p.add_argument("--overwrite", action="store_true",
                   help="Rebuild targets even when both output files already exist.")
    return p.parse_args()


def resolve(root: Path, path: Path) -> Path:
    return path if path.is_absolute() else root / path


def as_bool(value: Any) -> bool:
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return False
    return str(value).strip().lower() in {"true", "1", "yes", "y", "t"}


def read_metadata_reference(alignment_npz: Path, manifest_burst_length: int) -> tuple[int, int]:
    if not alignment_npz.is_file():
        raise FileNotFoundError(f"Metadata alignment NPZ not found: {alignment_npz}")

    with np.load(alignment_npz, allow_pickle=False) as z:
        required = {"selected_reference_index", "official_reference_index"}
        missing = sorted(required.difference(z.files))
        if missing:
            raise ValueError(f"{alignment_npz} is missing keys: {missing}")
        selected_idx = int(np.asarray(z["selected_reference_index"]).reshape(-1)[0])
        saved_official_idx = int(np.asarray(z["official_reference_index"]).reshape(-1)[0])

    if not (0 <= selected_idx < manifest_burst_length):
        raise ValueError(
            f"selected_reference_index={selected_idx} outside burst length {manifest_burst_length}"
        )
    if not (0 <= saved_official_idx < manifest_burst_length):
        raise ValueError(
            f"official_reference_index={saved_official_idx} outside burst length {manifest_burst_length}"
        )
    return selected_idx, saved_official_idx


def decode(path: Path) -> tuple[np.ndarray, np.ndarray, dict]:
    packed, valid, info = align.decode_pack_dng(path)
    packed = np.asarray(packed, dtype=np.float32)
    valid = np.asarray(valid).astype(bool)

    if packed.ndim != 3 or packed.shape[-1] != 4:
        raise ValueError(f"Expected packed RAW [H,W,4], got {packed.shape}: {path}")

    # decode_pack_dng returns per-channel validity [H,W,4]. The loss mask is
    # spatial, so a packed pixel is valid only when all four Bayer samples are valid.
    if valid.ndim == 3 and valid.shape == packed.shape:
        valid = np.all(valid, axis=-1)
    if valid.shape != packed.shape[:2]:
        raise ValueError(
            f"Validity shape {valid.shape} does not match RAW spatial shape {packed.shape[:2]}: {path}"
        )
    return packed, valid, info


def check_cfa_compatibility(metadata_info: dict, official_info: dict, target_info: dict) -> None:
    key = "cfa_tile_labels_row_major"
    values = [x.get(key) for x in (metadata_info, official_info, target_info)]
    if any(v is None for v in values):
        raise ValueError("Decoder did not provide CFA tile labels for all three RAW files")
    if not (values[0] == values[1] == values[2]):
        raise ValueError(
            "CFA layout mismatch between metadata reference, official reference, and HDR+ target: "
            f"{values}"
        )


def process_scene(
    scene_row: pd.Series,
    dataset_root: Path,
    alignment_root: Path,
    output_root: Path,
    flow_scale: float,
    fb_threshold: float,
    overwrite: bool,
) -> dict:
    scene = str(scene_row["scene"])
    split = str(scene_row["split"]).strip().lower()
    burst_length = int(scene_row["burst_length"])

    out_dir = output_root / "metadata" / scene
    out_npz = out_dir / "target_raw_aligned_v1.npz"
    out_json = out_dir / "target_registration_report_v1.json"
    if out_npz.is_file() and out_json.is_file() and not overwrite:
        return {
            "scene_id": scene, "split": split, "status": "SKIPPED_EXISTS",
            "output_npz": str(out_npz),
        }

    alignment_npz = alignment_root / scene / "aligned_burst_v1.npz"
    metadata_idx, alignment_official_idx = read_metadata_reference(
        alignment_npz, burst_length
    )

    result_dir = dataset_root / "results_20171023" / scene
    burst_dir = dataset_root / "bursts" / scene
    target_path = result_dir / "merged.dng"
    reference_file = result_dir / "reference_frame.txt"
    if not target_path.is_file():
        raise FileNotFoundError(target_path)
    if not reference_file.is_file():
        raise FileNotFoundError(reference_file)

    official_idx = int(reference_file.read_text(encoding="utf-8").strip())
    if official_idx != alignment_official_idx:
        raise ValueError(
            f"Official reference mismatch: alignment NPZ says N{alignment_official_idx:03d}, "
            f"reference_frame.txt says N{official_idx:03d}"
        )

    metadata_path = burst_dir / f"payload_N{metadata_idx:03d}.dng"
    official_path = burst_dir / f"payload_N{official_idx:03d}.dng"
    for path in (metadata_path, official_path):
        if not path.is_file():
            raise FileNotFoundError(path)

    metadata_raw, metadata_valid, metadata_info = decode(metadata_path)
    if metadata_idx == official_idx:
        # Same anchor: the exact coordinate transform is identity. Avoid running
        # optical flow on identical images and avoid introducing needless warp noise.
        official_raw, official_valid, official_info = (
            metadata_raw, metadata_valid, metadata_info
        )
        map_y, map_x = np.mgrid[0:metadata_raw.shape[0], 0:metadata_raw.shape[1]].astype(np.float32)
        flow_valid = np.ones(metadata_raw.shape[:2], dtype=bool)
        confidence = np.ones(metadata_raw.shape[:2], dtype=np.float32)
        flow_stats = {
            "method": "identity_same_reference",
            "flow_scale": flow_scale,
            "fb_consistent_fraction": 1.0,
            "fb_error_median": 0.0,
            "flow_resolution": list(metadata_raw.shape[:2]),
        }
        registration_method = "identity_same_reference"
    else:
        official_raw, official_valid, official_info = decode(official_path)
        if metadata_raw.shape != official_raw.shape:
            raise ValueError(
                f"Metadata/official reference packed shapes differ: "
                f"{metadata_raw.shape} vs {official_raw.shape}"
            )
        ref_luma = align.green_luma(metadata_raw)
        moving_luma = align.green_luma(official_raw)
        map_x, map_y, flow_valid, confidence, flow_stats = align.dense_inverse_map(
            ref_luma, moving_luma, flow_scale, fb_threshold
        )
        flow_stats["method"] = "dense_farneback_forward_backward"
        registration_method = "dense_farneback_forward_backward"

    target_raw, target_valid, target_info = decode(target_path)
    if not (metadata_raw.shape == official_raw.shape == target_raw.shape):
        raise ValueError(
            "RAW geometry mismatch: "
            f"metadata={metadata_raw.shape}, official={official_raw.shape}, "
            f"target={target_raw.shape}"
        )
    check_cfa_compatibility(metadata_info, official_info, target_info)

    warped_target = np.stack(
        [
            cv2.remap(
                target_raw[..., c], map_x, map_y,
                interpolation=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=0,
            )
            for c in range(4)
        ], axis=-1,
    ).astype(np.float32)

    warped_target_valid = cv2.remap(
        target_valid.astype(np.uint8), map_x, map_y,
        interpolation=cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    ).astype(bool)

    # The official reference is only the coordinate-system bridge. It is not
    # part of the metadata-policy input/target validity intersection.
    mask_stats = {
        "flow_valid_fraction": float(flow_valid.mean()),
        "target_valid_fraction_after_warp": float(warped_target_valid.mean()),
        "metadata_reference_valid_fraction": float(metadata_valid.mean()),
        "official_reference_valid_fraction_diagnostic_only": float(official_valid.mean()),
    }
    combined_valid = flow_valid & warped_target_valid & metadata_valid
    warped_target[~combined_valid] = 0.0
    valid_fraction = float(combined_valid.mean())

    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_npz,
        target_raw=warped_target,
        valid_mask=combined_valid.astype(np.uint8),
        flow_valid=flow_valid.astype(np.uint8),
        flow_confidence=confidence.astype(np.float16),
        metadata_reference_index=np.int32(metadata_idx),
        official_reference_index=np.int32(official_idx),
        channel_order=np.asarray(CHANNEL_ORDER),
    )

    report = {
        "pipeline": "metadata_adaptive_pipeline_v1",
        "stage": "supervision_target_preparation",
        "version": "1.0.0",
        "scene_id": scene,
        "split": split,
        "paired_spatial_loss_ready": as_bool(scene_row["paired_spatial_loss_ready"]),
        "development_exposed": as_bool(scene_row.get("development_exposed", False)),
        "target_source": str(target_path),
        "metadata_alignment_npz": str(alignment_npz),
        "metadata_reference": str(metadata_path),
        "official_reference": str(official_path),
        "metadata_reference_index": metadata_idx,
        "official_reference_index": official_idx,
        "registration_method": registration_method,
        "raw_shape": list(warped_target.shape),
        "channel_order": CHANNEL_ORDER,
        "valid_fraction": valid_fraction,
        "mask_statistics": mask_stats,
        "flow_statistics": flow_stats,
        "metadata_decoder_info": metadata_info,
        "official_decoder_info": official_info,
        "target_decoder_info": target_info,
        "supervision_assumption": (
            "HDR+ merged.dng is assumed to be in official reference-frame coordinates; "
            "for differing references it is mapped into metadata-reference coordinates."
        ),
        "qa_status": "PREPARED_REQUIRES_VISUAL_AND_RADIOMETRIC_QA",
        "warning": (
            "Mask coverage and forward-backward consistency do not establish radiometric "
            "compatibility or perfect target correspondence. Validate before training."
        ),
    }
    out_json.write_text(
        json.dumps(report, indent=2, ensure_ascii=False, default=str, allow_nan=False) + "\n",
        encoding="utf-8",
    )

    return {
        "scene_id": scene,
        "split": split,
        "status": "SUCCESS",
        "metadata_reference_index": metadata_idx,
        "official_reference_index": official_idx,
        "registration_method": registration_method,
        "height": int(warped_target.shape[0]),
        "width": int(warped_target.shape[1]),
        "valid_fraction": valid_fraction,
        "flow_valid_fraction": mask_stats["flow_valid_fraction"],
        "metadata_reference_valid_fraction": mask_stats["metadata_reference_valid_fraction"],
        "target_valid_fraction_after_warp": mask_stats["target_valid_fraction_after_warp"],
        "output_npz": str(out_npz),
    }


def main() -> int:
    args = parse_args()
    if not (0.1 <= args.flow_scale <= 1.0):
        raise ValueError("--flow-scale must be between 0.1 and 1.0")
    if args.fb_threshold <= 0:
        raise ValueError("--fb-threshold must be > 0")

    project_root = args.project_root.resolve()
    dataset_root = resolve(project_root, args.dataset_root)
    manifest_path = resolve(project_root, args.split_manifest)
    alignment_root = resolve(project_root, args.metadata_alignment_root)
    output_root = resolve(project_root, args.output_root)

    for required in (manifest_path, dataset_root / "bursts", dataset_root / "results_20171023", alignment_root):
        if not required.exists():
            raise FileNotFoundError(required)

    manifest = pd.read_csv(manifest_path, dtype={"scene": str, "split": str})
    # Use the columns that are actually present in the authoritative split
    # manifest version used by this project. Readiness/CFA audit columns were
    # added in a different manifest export and are not required here.
    required_columns = {
        "scene", "split", "burst_length", "paired_spatial_loss_ready",
        "crop_mismatch_requires_geometry_review",
    }
    missing = sorted(required_columns.difference(manifest.columns))
    if missing:
        raise ValueError(f"Split manifest is missing required columns: {missing}")
    if manifest["scene"].duplicated().any():
        duplicates = manifest.loc[manifest["scene"].duplicated(), "scene"].astype(str).tolist()
        raise ValueError(f"Duplicate scene IDs in split manifest: {duplicates[:10]}")

    split_col = manifest["split"].astype(str).str.strip().str.lower()
    eligible_mask = (
        split_col.isin(args.splits)
        & manifest["paired_spatial_loss_ready"].map(as_bool)
        & ~manifest["crop_mismatch_requires_geometry_review"].map(as_bool)
    )
    selected = manifest.loc[eligible_mask].copy().reset_index(drop=True)

    if args.scene:
        selected = selected[selected["scene"].astype(str) == args.scene].copy().reset_index(drop=True)
        if selected.empty:
            raise ValueError(
                f"Scene {args.scene} is not eligible in selected splits {args.splits}. "
                "Test scenes and manifest-ineligible scenes are intentionally excluded."
            )

    # Explicit guard: no test scene can reach processing, even if the manifest changes.
    if selected.empty:
        raise RuntimeError("No eligible train/validation scenes found in the split manifest")
    if selected["split"].astype(str).str.strip().str.lower().eq("test").any():
        raise RuntimeError("Safety guard triggered: test scene entered target-preparation queue")

    counts = selected["split"].astype(str).str.strip().str.lower().value_counts().to_dict()
    print("\nSUPERVISION TARGET BATCH")
    print(f"Manifest: {manifest_path}")
    print(f"Metadata alignment root: {alignment_root}")
    print(f"Output root: {output_root}")
    print(f"Selected scenes: {len(selected)} | split counts: {counts}")
    print("Test scenes: EXCLUDED")
    print(f"Overwrite: {args.overwrite}\n")

    cv2.setNumThreads(2)
    results: list[dict] = []
    total = len(selected)
    for i, (_, row) in enumerate(selected.iterrows(), start=1):
        scene = str(row["scene"])
        print(f"[{i}/{total}] {str(row['split']).upper()}: {scene}", flush=True)
        try:
            result = process_scene(
                row, dataset_root, alignment_root, output_root,
                args.flow_scale, args.fb_threshold, args.overwrite,
            )
        except Exception as exc:
            result = {
                "scene_id": scene,
                "split": str(row["split"]).strip().lower(),
                "status": "FAILED",
                "error": str(exc),
                "traceback": traceback.format_exc(limit=8),
            }
        results.append(result)
        print(json.dumps(result, ensure_ascii=False, default=str), flush=True)

    output_root.mkdir(parents=True, exist_ok=True)
    summary_csv = output_root / "supervision_target_batch_summary_v1.csv"
    summary_json = output_root / "supervision_target_batch_summary_v1.json"
    pd.DataFrame(results).to_csv(summary_csv, index=False)

    summary = {
        "pipeline": "metadata_adaptive_pipeline_v1",
        "stage": "supervision_target_batch_preparation",
        "version": "1.0.0",
        "manifest": str(manifest_path),
        "metadata_alignment_root": str(alignment_root),
        "dataset_root": str(dataset_root),
        "output_root": str(output_root),
        "selected_splits": list(args.splits),
        "selected_scene_count": int(len(selected)),
        "selected_split_counts": counts,
        "success_count": sum(x["status"] == "SUCCESS" for x in results),
        "skipped_count": sum(x["status"] == "SKIPPED_EXISTS" for x in results),
        "failed_count": sum(x["status"] == "FAILED" for x in results),
        "test_scenes_processed": 0,
        "summary_csv": str(summary_csv),
        "results": results,
        "warning": (
            "Prepared targets are not automatically approved as training ground truth. "
            "Perform visual registration and radiometric compatibility QA before training."
        ),
    }
    summary_json.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, default=str, allow_nan=False) + "\n",
        encoding="utf-8",
    )

    print("\n========== BATCH SUMMARY ==========")
    print(f"Selected: {summary['selected_scene_count']}")
    print(f"Succeeded: {summary['success_count']}")
    print(f"Skipped:   {summary['skipped_count']}")
    print(f"Failed:    {summary['failed_count']}")
    print("Test scenes processed: 0")
    print(f"CSV:  {summary_csv}")
    print(f"JSON: {summary_json}")
    print("===================================")
    return 0 if summary["failed_count"] == 0 else 2


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"FATAL: {exc}", file=sys.stderr)
        raise
