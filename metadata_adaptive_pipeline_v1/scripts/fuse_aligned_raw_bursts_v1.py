#!/usr/bin/env python3
"""
Confidence-weighted RAW burst fusion for metadata_adaptive_pipeline_v1.

Inputs:
  mfa_datasets_v1/alignment_official_v1/<scene>/aligned_burst_v1.npz
  mfa_datasets_v1/alignment_metadata_v1/<scene>/aligned_burst_v1.npz
  canonical_frame_metadata_v1.csv
  scene_split_manifest_v1.csv

Output:
  mfa_datasets_v1/fusion_confidence_weighted_v1/<policy>/<scene>/
    fused_raw_v1.npz
    fusion_report_v1.json

The fused image remains packed Bayer RAW with canonical channel order:
[R, G_on_R_row, G_on_B_row, B].

Fusion:
  1. Approximate exposure/gain normalization to the selected reference using
     (exposure_time_s * iso_speed), when valid metadata is available.
  2. Weight each pixel by validity * alignment_confidence**confidence_power.
  3. Compute a confidence-weighted mean independently at each packed Bayer pixel.
  4. Preserve per-pixel effective frame count and per-frame contribution stats.

Important:
  - exposure*ISO scaling is an approximation, not sensor-response calibration.
  - no demosaicing, denoising, tone mapping, or clipping is performed here.
  - the reference frame is included; its alignment confidence is 1 by design.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import traceback
from pathlib import Path

import numpy as np
import pandas as pd


CHANNEL_ORDER = ["R", "G_on_R_row", "G_on_B_row", "B"]

DEFAULT_MFA_ROOT = Path("outputs/metadata_adaptive_pipeline_v1/mfa_datasets_v1")
DEFAULT_METADATA = Path(
    "outputs/metadata_adaptive_pipeline_v1/metadata/canonical_v1/"
    "canonical_frame_metadata_v1.csv"
)
DEFAULT_SPLIT_MANIFEST = Path(
    "outputs/metadata_adaptive_pipeline_v1/evaluation/scene_split_manifest_v1.csv"
)
DEFAULT_OUTPUT = Path(
    "outputs/metadata_adaptive_pipeline_v1/fusion_confidence_weighted_v1"
)

POLICY_DIRS = {
    "official": "alignment_official_v1",
    "metadata": "alignment_metadata_v1",
}


def parse_args():
    p = argparse.ArgumentParser(
        description="Confidence-weighted fusion of aligned four-plane RAW bursts."
    )
    p.add_argument("--project-root", type=Path, default=Path("."))
    p.add_argument("--mfa-root", type=Path, default=DEFAULT_MFA_ROOT)
    p.add_argument("--metadata-csv", type=Path, default=DEFAULT_METADATA)
    p.add_argument("--split-manifest", type=Path, default=DEFAULT_SPLIT_MANIFEST)
    p.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    p.add_argument("--scene", type=str, default=None,
                   help="Process one scene only. Omit to process all eligible scenes.")
    p.add_argument("--policies", nargs="+", choices=("official", "metadata"),
                   default=("official", "metadata"))
    p.add_argument("--confidence-power", type=float, default=1.0,
                   help="Exponent applied to alignment confidence. Default: 1.")
    p.add_argument("--min-confidence", type=float, default=0.05,
                   help="Pixels below this confidence are excluded. Default: 0.05.")
    p.add_argument("--overwrite", action="store_true",
                   help="Replace existing fusion output for selected scenes.")
    return p.parse_args()


def resolve(root: Path, path: Path) -> Path:
    return path if path.is_absolute() else root / path


def positive_number(value):
    try:
        x = float(value)
        return x if np.isfinite(x) and x > 0 else None
    except (TypeError, ValueError):
        return None


def read_scene_rows(metadata: pd.DataFrame, scene: str) -> pd.DataFrame:
    rows = metadata[metadata["scene_id"].astype(str) == str(scene)].copy()
    if rows.empty:
        raise ValueError(f"No canonical metadata rows found for scene {scene}")
    rows["frame_index"] = pd.to_numeric(rows["frame_index"], errors="raise").astype(int)
    rows = rows.sort_values("frame_index").reset_index(drop=True)
    if rows["frame_index"].tolist() != list(range(len(rows))):
        raise ValueError(f"Non-contiguous frame_index values for scene {scene}")
    return rows


def exposure_scales(rows: pd.DataFrame, reference_index: int):
    """Return approximate scales that map each frame to reference exposure/gain."""
    products = []
    for _, row in rows.iterrows():
        exposure = positive_number(row.get("exposure_time_s"))
        iso = positive_number(row.get("iso_speed"))
        products.append(exposure * iso if exposure and iso else None)

    ref_product = products[reference_index]
    scales = []
    scale_sources = []
    for product in products:
        if ref_product is not None and product is not None:
            scales.append(float(ref_product / product))
            scale_sources.append("exposure_time_x_iso")
        else:
            scales.append(1.0)
            scale_sources.append("unity_fallback_missing_metadata")
    return scales, products, scale_sources


def load_alignment(npz_path: Path):
    with np.load(npz_path, allow_pickle=False) as z:
        required = {
            "aligned_burst", "valid_mask", "confidence",
            "selected_reference_index", "official_reference_index"
        }
        missing = sorted(required.difference(z.files))
        if missing:
            raise ValueError(f"{npz_path}: missing NPZ keys: {missing}")

        burst = z["aligned_burst"].astype(np.float32)
        valid = z["valid_mask"].astype(bool)
        confidence = z["confidence"].astype(np.float32)
        selected_index = int(np.asarray(z["selected_reference_index"]).reshape(-1)[0])
        official_index = int(np.asarray(z["official_reference_index"]).reshape(-1)[0])

    if burst.ndim != 4 or burst.shape[-1] != 4:
        raise ValueError(f"Expected aligned_burst [N,H,W,4], got {burst.shape}")
    n, h, w, _ = burst.shape
    if valid.shape != (n, h, w):
        raise ValueError(f"valid_mask shape {valid.shape} != {(n,h,w)}")
    if confidence.shape != (n, h, w):
        raise ValueError(f"confidence shape {confidence.shape} != {(n,h,w)}")
    if not (0 <= selected_index < n):
        raise ValueError(f"Invalid selected_reference_index={selected_index}")
    if not (0 <= official_index < n):
        raise ValueError(f"Invalid official_reference_index={official_index}")
    if not np.isfinite(burst).all():
        raise ValueError("aligned_burst contains NaN or infinite values")
    if not np.isfinite(confidence).all():
        raise ValueError("confidence contains NaN or infinite values")

    confidence = np.clip(confidence, 0.0, 1.0)
    return burst, valid, confidence, selected_index, official_index


def fuse_burst(burst, valid, confidence, scales, confidence_power, min_confidence):
    n, h, w, channels = burst.shape

    numerator = np.zeros((h, w, channels), dtype=np.float64)
    denominator = np.zeros((h, w), dtype=np.float64)
    denominator_sq = np.zeros((h, w), dtype=np.float64)

    per_frame_valid_fraction = []
    per_frame_mean_confidence = []
    per_frame_weight_sum = []

    for i in range(n):
        frame = burst[i] * np.float32(scales[i])
        conf = confidence[i]
        usable = valid[i] & (conf >= min_confidence) & np.isfinite(frame).all(axis=-1)

        weights = np.zeros((h, w), dtype=np.float32)
        if confidence_power == 0:
            weights[usable] = 1.0
        else:
            weights[usable] = np.power(conf[usable], confidence_power).astype(np.float32)

        numerator += frame.astype(np.float64) * weights[..., None]
        denominator += weights
        denominator_sq += weights.astype(np.float64) ** 2

        per_frame_valid_fraction.append(float(usable.mean()))
        per_frame_mean_confidence.append(
            float(conf[usable].mean()) if usable.any() else 0.0
        )
        per_frame_weight_sum.append(float(weights.sum(dtype=np.float64)))

    fused = np.zeros((h, w, channels), dtype=np.float32)
    has_support = denominator > 0
    fused[has_support] = (
        numerator[has_support] / denominator[has_support, None]
    ).astype(np.float32)

    effective_frames = np.zeros((h, w), dtype=np.float32)
    stable = denominator_sq > 0
    effective_frames[stable] = (
        denominator[stable] ** 2 / denominator_sq[stable]
    ).astype(np.float32)

    total_weight = float(denominator.sum(dtype=np.float64))
    if total_weight > 0:
        contribution_fraction = [x / total_weight for x in per_frame_weight_sum]
    else:
        contribution_fraction = [0.0] * n

    return fused, {
        "support_fraction": float(has_support.mean()),
        "mean_effective_frames_per_pixel": float(effective_frames[has_support].mean())
            if has_support.any() else 0.0,
        "max_effective_frames_per_pixel": float(effective_frames.max()),
        "per_frame_valid_fraction": per_frame_valid_fraction,
        "per_frame_mean_confidence": per_frame_mean_confidence,
        "per_frame_weight_sum": per_frame_weight_sum,
        "per_frame_contribution_fraction": contribution_fraction,
    }, effective_frames, denominator.astype(np.float32)


def process_scene(scene, policy, args, project_root, metadata, manifest):
    input_dir = resolve(project_root, args.mfa_root) / POLICY_DIRS[policy] / scene
    npz_path = input_dir / "aligned_burst_v1.npz"
    if not npz_path.is_file():
        raise FileNotFoundError(f"Missing aligned input: {npz_path}")

    output_dir = resolve(project_root, args.output_dir) / policy / scene
    output_npz = output_dir / "fused_raw_v1.npz"
    report_path = output_dir / "fusion_report_v1.json"
    if output_npz.exists() and report_path.exists() and not args.overwrite:
        return {"scene_id": scene, "policy": policy, "status": "SKIPPED_EXISTS"}

    burst, valid, confidence, selected_index, official_index = load_alignment(npz_path)
    rows = read_scene_rows(metadata, scene)
    if len(rows) != burst.shape[0]:
        raise ValueError(
            f"{scene}/{policy}: metadata frame count {len(rows)} "
            f"does not match NPZ frame count {burst.shape[0]}"
        )

    scene_manifest = manifest[manifest["scene"].astype(str) == str(scene)]
    if len(scene_manifest) != 1:
        raise ValueError(f"Expected one split-manifest row for {scene}, found {len(scene_manifest)}")
    split = str(scene_manifest.iloc[0]["split"]).lower()

    scales, exposure_products, scale_sources = exposure_scales(rows, selected_index)
    fused, stats, effective_frames, weight_sum = fuse_burst(
        burst, valid, confidence, scales,
        args.confidence_power, args.min_confidence
    )

    # Reference fallback is deliberately not silent: if any output pixel has no
    # valid support, retain the selected reference value at that pixel.
    no_support = weight_sum <= 0
    if no_support.any():
        ref = burst[selected_index] * np.float32(scales[selected_index])
        fused[no_support] = ref[no_support]

    output_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output_npz,
        fused_raw=fused.astype(np.float32),
        effective_frame_count=effective_frames.astype(np.float16),
        weight_sum=weight_sum.astype(np.float16),
        selected_reference_index=np.int32(selected_index),
        official_reference_index=np.int32(official_index),
        exposure_iso_scales=np.asarray(scales, dtype=np.float32),
    )

    report = {
        "pipeline": "metadata_adaptive_pipeline_v1",
        "stage": "confidence_weighted_raw_fusion",
        "fusion_version": "1.0.0",
        "scene_id": scene,
        "split": split,
        "policy": policy,
        "input_npz": str(npz_path),
        "output_npz": str(output_npz),
        "input_keys": [
            "aligned_burst", "valid_mask", "confidence",
            "selected_reference_index", "official_reference_index"
        ],
        "input_shape": list(burst.shape),
        "output_shape": list(fused.shape),
        "dtype": "float32",
        "channel_order": CHANNEL_ORDER,
        "selected_reference_index": selected_index,
        "official_reference_index": official_index,
        "frames_in_burst": int(burst.shape[0]),
        "fusion_method": "per-pixel confidence-weighted arithmetic mean",
        "weight_definition": "valid_mask * (alignment_confidence ** confidence_power)",
        "confidence_power": args.confidence_power,
        "minimum_confidence": args.min_confidence,
        "exposure_normalization": {
            "method": "reference(exposure_time_s*iso_speed) / frame(exposure_time_s*iso_speed)",
            "interpretation": "approximate linear exposure/gain normalization; not sensor-calibrated",
            "frame_exposure_iso_products": exposure_products,
            "frame_scales_to_reference": scales,
            "scale_sources": scale_sources,
        },
        "statistics": stats,
        "pixels_without_fusion_support": int(no_support.sum()),
        "pixels_without_fusion_support_fraction": float(no_support.mean()),
        "operations_not_performed": [
            "demosaicing", "denoising", "super-resolution",
            "tone mapping", "gamma encoding", "lens-shading correction"
        ],
        "warnings": [
            "Exposure-time times ISO scaling is an approximation and requires validation against the HDR+ merged target.",
            "Alignment confidence is not a calibrated probability; phase-correlation and dense-flow confidence have different meanings.",
            "This is a first fusion implementation, not yet a validated final fusion algorithm."
        ],
    }
    report_path.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    return {
        "scene_id": scene,
        "policy": policy,
        "status": "SUCCESS",
        "split": split,
        "frames": int(burst.shape[0]),
        "shape": list(fused.shape),
        "support_fraction": stats["support_fraction"],
        "mean_effective_frames": stats["mean_effective_frames_per_pixel"],
        "no_support_fraction": float(no_support.mean()),
        "output": str(output_npz),
    }


def main():
    args = parse_args()
    if args.confidence_power < 0:
        raise ValueError("--confidence-power must be >= 0")
    if not (0 <= args.min_confidence <= 1):
        raise ValueError("--min-confidence must be between 0 and 1")

    project_root = args.project_root.resolve()
    metadata_path = resolve(project_root, args.metadata_csv)
    manifest_path = resolve(project_root, args.split_manifest)
    if not metadata_path.is_file():
        raise FileNotFoundError(metadata_path)
    if not manifest_path.is_file():
        raise FileNotFoundError(manifest_path)

    metadata = pd.read_csv(metadata_path, dtype={"scene_id": str})
    manifest = pd.read_csv(manifest_path, dtype={"scene": str})
    required_meta = {"scene_id", "frame_index", "exposure_time_s", "iso_speed"}
    required_manifest = {"scene", "split", "paired_spatial_loss_ready",
                         "crop_mismatch_requires_geometry_review"}
    if not required_meta.issubset(metadata.columns):
        raise ValueError(f"Metadata CSV missing columns: {sorted(required_meta - set(metadata.columns))}")
    if not required_manifest.issubset(manifest.columns):
        raise ValueError(f"Split manifest missing columns: {sorted(required_manifest - set(manifest.columns))}")

    eligible = manifest[
        manifest["paired_spatial_loss_ready"].astype(str).str.lower().isin(["true", "1", "yes"])
        & ~manifest["crop_mismatch_requires_geometry_review"].astype(str).str.lower().isin(["true", "1", "yes"])
    ].copy()
    scenes = eligible["scene"].astype(str).tolist()
    if args.scene:
        if args.scene not in scenes:
            raise ValueError(f"Scene is not eligible in authoritative manifest: {args.scene}")
        scenes = [args.scene]

    results = []
    total = len(scenes) * len(args.policies)
    done = 0
    for policy in args.policies:
        for scene in scenes:
            done += 1
            print(f"[{done}/{total}] {policy}: {scene}", flush=True)
            try:
                result = process_scene(
                    scene, policy, args, project_root, metadata, manifest
                )
            except Exception as exc:
                result = {
                    "scene_id": scene, "policy": policy,
                    "status": "FAILED", "error": str(exc),
                    "traceback": traceback.format_exc(limit=8),
                }
            results.append(result)
            print(json.dumps(result, ensure_ascii=False), flush=True)

    output_root = resolve(project_root, args.output_dir)
    output_root.mkdir(parents=True, exist_ok=True)
    summary_csv = output_root / "fusion_batch_summary_v1.csv"
    summary_json = output_root / "fusion_batch_summary_v1.json"
    pd.DataFrame(results).to_csv(summary_csv, index=False)
    summary = {
        "pipeline": "metadata_adaptive_pipeline_v1",
        "fusion_version": "1.0.0",
        "scene_count_requested": len(scenes),
        "policy_count": len(args.policies),
        "jobs_requested": total,
        "success_count": sum(x["status"] == "SUCCESS" for x in results),
        "skipped_count": sum(x["status"] == "SKIPPED_EXISTS" for x in results),
        "failed_count": sum(x["status"] == "FAILED" for x in results),
        "policies": list(args.policies),
        "scene_filter": args.scene,
        "summary_csv": str(summary_csv),
        "results": results,
    }
    summary_json.write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
    print("\nFUSION SUMMARY")
    print(json.dumps({k: v for k, v in summary.items() if k != "results"}, indent=2))


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"FATAL: {exc}", file=sys.stderr)
        raise
