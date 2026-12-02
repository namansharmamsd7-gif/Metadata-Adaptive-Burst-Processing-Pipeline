#!/usr/bin/env python3
"""Audit radiometric compatibility of metadata-policy fused RAW and HDR+ targets.

Only eligible train/validation scenes are read. Test scenes are excluded by construction.
The script does not modify either source dataset and does not auto-correct exposure.
"""
from __future__ import annotations

import argparse
import json
import math
import traceback
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

DEFAULT_MANIFEST = Path("outputs/metadata_adaptive_pipeline_v1/evaluation/scene_split_manifest_v1.csv")
DEFAULT_FUSION_ROOT = Path("outputs/metadata_adaptive_pipeline_v1/fusion_confidence_weighted_v1")
DEFAULT_TARGET_ROOT = Path("outputs/metadata_adaptive_pipeline_v1/supervision_targets_v1")
DEFAULT_OUTPUT_ROOT = Path("outputs/metadata_adaptive_pipeline_v1/supervision_radiometric_audit_v1")
CHANNELS = ("R", "G_on_R_row", "G_on_B_row", "B")


def as_bool(value: Any) -> bool:
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return False
    return str(value).strip().lower() in {"true", "1", "yes", "y", "t"}


def resolve(root: Path, path: Path) -> Path:
    return path if path.is_absolute() else root / path


def finite_stats(x: np.ndarray) -> dict[str, float]:
    return {
        "mean": float(np.mean(x, dtype=np.float64)),
        "std": float(np.std(x, dtype=np.float64)),
        "min": float(np.min(x)),
        "p01": float(np.percentile(x, 1)),
        "p05": float(np.percentile(x, 5)),
        "median": float(np.median(x)),
        "p95": float(np.percentile(x, 95)),
        "p99": float(np.percentile(x, 99)),
        "max": float(np.max(x)),
    }


def channel_audit(x: np.ndarray, y: np.ndarray, max_samples: int, rng: np.random.Generator) -> dict[str, float]:
    keep = np.isfinite(x) & np.isfinite(y)
    x = np.asarray(x[keep], dtype=np.float64)
    y = np.asarray(y[keep], dtype=np.float64)
    if x.size == 0:
        raise ValueError("No finite paired samples in channel")
    if x.size > max_samples:
        idx = rng.choice(x.size, size=max_samples, replace=False)
        xs, ys = x[idx], y[idx]
    else:
        xs, ys = x, y
    xvar = float(np.var(xs))
    yvar = float(np.var(ys))
    if xvar <= 1e-15 or yvar <= 1e-15:
        corr = float("nan")
    else:
        corr = float(np.corrcoef(xs, ys)[0, 1])
    # OLS: target ~= slope * fused_input + intercept. Diagnostic only; never applied.
    xc = xs - xs.mean()
    denom = float(np.dot(xc, xc))
    slope = float(np.dot(xc, ys - ys.mean()) / denom) if denom > 1e-15 else float("nan")
    intercept = float(ys.mean() - slope * xs.mean()) if np.isfinite(slope) else float("nan")
    diff = xs - ys
    return {
        "sample_count": int(x.size),
        "regression_sample_count": int(xs.size),
        "correlation": corr,
        "target_on_fused_slope": slope,
        "target_on_fused_intercept": intercept,
        "mae": float(np.mean(np.abs(diff))),
        "rmse": float(np.sqrt(np.mean(diff * diff))),
        "median_abs_error": float(np.median(np.abs(diff))),
        "fused_mean_sampled": float(xs.mean()),
        "target_mean_sampled": float(ys.mean()),
        "fused_std_sampled": float(xs.std()),
        "target_std_sampled": float(ys.std()),
    }


def inspect_scene(scene: str, split: str, project_root: Path, fusion_root: Path,
                  target_root: Path, max_samples: int, seed: int) -> tuple[list[dict], dict]:
    fusion_path = fusion_root / "metadata" / scene / "fused_raw_v1.npz"
    target_path = target_root / "metadata" / scene / "target_raw_aligned_v1.npz"
    if not fusion_path.is_file():
        raise FileNotFoundError(f"Missing metadata-policy fused RAW: {fusion_path}")
    if not target_path.is_file():
        raise FileNotFoundError(f"Missing aligned supervision target: {target_path}")

    with np.load(fusion_path, allow_pickle=False) as z:
        required_fusion = {"fused_raw", "selected_reference_index", "official_reference_index"}
        missing_fusion = required_fusion.difference(z.files)
        if missing_fusion:
            raise ValueError(f"Fusion NPZ {fusion_path} is missing keys: {sorted(missing_fusion)}")
        fused = z["fused_raw"].astype(np.float32, copy=False)
        selected_fusion = int(np.asarray(z["selected_reference_index"]).reshape(-1)[0])
        official_fusion = int(np.asarray(z["official_reference_index"]).reshape(-1)[0])
    fusion_report_path = fusion_path.parent / "fusion_report_v1.json"
    if not fusion_report_path.is_file():
        raise FileNotFoundError(f"Missing fusion provenance report: {fusion_report_path}")
    fusion_report = json.loads(fusion_report_path.read_text(encoding="utf-8"))
    fusion_channel_order = fusion_report.get("channel_order")
    if fusion_channel_order != list(CHANNELS):
        raise ValueError(f"Unexpected fusion channel order in {fusion_report_path}: {fusion_channel_order}")

    with np.load(target_path, allow_pickle=False) as z:
        required = {"target_raw", "valid_mask", "metadata_reference_index", "official_reference_index", "channel_order"}
        missing = required.difference(z.files)
        if missing:
            raise ValueError(f"Target NPZ {target_path} is missing keys {sorted(missing)}")
        target = z["target_raw"].astype(np.float32, copy=False)
        mask = z["valid_mask"].astype(bool, copy=False)
        selected_target = int(np.asarray(z["metadata_reference_index"]).reshape(-1)[0])
        official_target = int(np.asarray(z["official_reference_index"]).reshape(-1)[0])
        target_channel_order = [str(v) for v in np.asarray(z["channel_order"]).tolist()]

    if target_channel_order != list(CHANNELS):
        raise ValueError(f"Unexpected target channel order in {target_path}: {target_channel_order}")
    if fused.ndim != 3 or fused.shape[-1] != 4:
        raise ValueError(f"Expected fused [H,W,4], got {fused.shape}")
    if target.shape != fused.shape:
        raise ValueError(f"Fused/target shape mismatch: {fused.shape} vs {target.shape}")
    if mask.shape != fused.shape[:2]:
        raise ValueError(f"Mask shape mismatch: {mask.shape} vs {fused.shape[:2]}")
    if selected_fusion != selected_target:
        raise ValueError(
            f"Selected reference mismatch: fusion={selected_fusion}, target={selected_target}"
        )
    if official_fusion != official_target:
        raise ValueError(
            f"Official reference mismatch: fusion={official_fusion}, target={official_target}"
        )
    finite = np.isfinite(fused).all(axis=-1) & np.isfinite(target).all(axis=-1)
    valid = mask & finite
    if not valid.any():
        raise ValueError("No valid finite pixels in paired fusion/target data")

    rng = np.random.default_rng(seed)
    rows = []
    per_channel_corr = []
    per_channel_slope = []
    for c, channel in enumerate(CHANNELS):
        xv = fused[..., c][valid]
        yv = target[..., c][valid]
        record = channel_audit(xv, yv, max_samples, rng)
        record.update({
            "scene_id": scene,
            "split": split,
            "channel": channel,
            "fused_full_stats": finite_stats(xv),
            "target_full_stats": finite_stats(yv),
        })
        rows.append(record)
        if np.isfinite(record["correlation"]):
            per_channel_corr.append(record["correlation"])
        if np.isfinite(record["target_on_fused_slope"]):
            per_channel_slope.append(record["target_on_fused_slope"])

    scene_row = {
        "scene_id": scene,
        "split": split,
        "status": "SUCCESS",
        "height": int(fused.shape[0]),
        "width": int(fused.shape[1]),
        "mask_coverage": float(mask.mean()),
        "finite_pair_coverage": float(finite.mean()),
        "joint_valid_coverage": float(valid.mean()),
        "selected_reference_index": selected_fusion,
        "official_reference_index": official_target,
        "mean_channel_correlation": float(np.mean(per_channel_corr)) if per_channel_corr else float("nan"),
        "median_channel_slope": float(np.median(per_channel_slope)) if per_channel_slope else float("nan"),
        "fusion_npz": str(fusion_path),
        "target_npz": str(target_path),
    }
    return rows, scene_row


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--project-root", type=Path, default=Path("."))
    p.add_argument("--split-manifest", type=Path, default=DEFAULT_MANIFEST)
    p.add_argument("--fusion-root", type=Path, default=DEFAULT_FUSION_ROOT)
    p.add_argument("--target-root", type=Path, default=DEFAULT_TARGET_ROOT)
    p.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    p.add_argument("--splits", nargs="+", choices=("train", "validation"), default=("train", "validation"))
    p.add_argument("--max-samples-per-channel", type=int, default=200_000)
    p.add_argument("--seed", type=int, default=20261129)
    args = p.parse_args()
    if args.max_samples_per_channel < 1000:
        raise ValueError("--max-samples-per-channel must be >= 1000")

    root = args.project_root.resolve()
    manifest_path = resolve(root, args.split_manifest)
    fusion_root = resolve(root, args.fusion_root)
    target_root = resolve(root, args.target_root)
    output_root = resolve(root, args.output_root)
    if not manifest_path.is_file():
        raise FileNotFoundError(manifest_path)
    manifest = pd.read_csv(manifest_path, dtype={"scene": str})
    required = {"scene", "split", "paired_spatial_loss_ready", "crop_mismatch_requires_geometry_review"}
    if not required.issubset(manifest.columns):
        raise ValueError(f"Manifest missing columns: {sorted(required - set(manifest.columns))}")

    eligible = manifest[
        manifest["split"].astype(str).str.lower().isin(args.splits)
        & manifest["paired_spatial_loss_ready"].map(as_bool)
        & ~manifest["crop_mismatch_requires_geometry_review"].map(as_bool)
    ].copy()
    # Explicitly guard against accidental test access, even if a caller edits --splits.
    if (eligible["split"].astype(str).str.lower() == "test").any():
        raise RuntimeError("Safety guard: test scenes must not be inspected at this stage")

    channel_rows: list[dict] = []
    scene_rows: list[dict] = []
    total = len(eligible)
    for i, row in enumerate(eligible.itertuples(index=False), 1):
        scene = str(getattr(row, "scene"))
        split = str(getattr(row, "split")).lower()
        print(f"[{i}/{total}] Auditing {split}: {scene}", flush=True)
        try:
            channels, scene_result = inspect_scene(
                scene, split, root, fusion_root, target_root,
                args.max_samples_per_channel, args.seed + i,
            )
            channel_rows.extend(channels)
            scene_rows.append(scene_result)
        except Exception as exc:
            scene_rows.append({
                "scene_id": scene, "split": split, "status": "FAILED",
                "error": str(exc), "traceback": traceback.format_exc(limit=5),
            })
            print(f"  FAILED: {exc}", flush=True)

    output_root.mkdir(parents=True, exist_ok=True)
    channel_df = pd.DataFrame(channel_rows)
    scene_df = pd.DataFrame(scene_rows)
    channel_df.to_csv(output_root / "supervision_pair_channel_audit_v1.csv", index=False)
    scene_df.to_csv(output_root / "supervision_pair_scene_audit_v1.csv", index=False)
    success = scene_df[scene_df["status"] == "SUCCESS"] if not scene_df.empty else scene_df
    summary = {
        "version": "1.0.0",
        "status": "DIAGNOSTIC_ONLY_REQUIRES_REVIEW",
        "scenes_expected": int(len(eligible)),
        "scenes_successful": int((scene_df.get("status", pd.Series(dtype=str)) == "SUCCESS").sum()),
        "scenes_failed": int((scene_df.get("status", pd.Series(dtype=str)) == "FAILED").sum()),
        "split_counts_expected": {str(k): int(v) for k, v in eligible["split"].value_counts().to_dict().items()},
        "test_scenes_read": 0,
        "mean_joint_valid_coverage": float(success["joint_valid_coverage"].mean()) if len(success) else None,
        "median_channel_correlation_across_scenes": (
            float(success["mean_channel_correlation"].median())
            if len(success) and success["mean_channel_correlation"].notna().any() else None
        ),
        "median_channel_slope_across_scenes": (
            float(success["median_channel_slope"].median())
            if len(success) and success["median_channel_slope"].notna().any() else None
        ),
        "interpretation": (
            "Correlation and OLS slope/intercept are diagnostics only. Do not apply a fitted scale, "
            "claim target compatibility, or start training solely from this report. Review per-scene "
            "and per-channel distributions, saturation, black offsets, and representative visual pairs."
        ),
        "outputs": [
            "supervision_pair_channel_audit_v1.csv",
            "supervision_pair_scene_audit_v1.csv",
        ],
    }
    (output_root / "supervision_pair_audit_summary_v1.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2), flush=True)
    return 0 if summary["scenes_failed"] == 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())
