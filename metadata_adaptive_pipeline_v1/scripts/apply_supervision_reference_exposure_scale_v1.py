#!/usr/bin/env python3
"""Map HDR+ RAW supervision targets into the metadata-reference exposure domain.

The metadata-policy fusion stage scales each burst frame by:
    (exposure_time_s * ISO)_metadata_reference / (exposure_time_s * ISO)_frame

The registered HDR+ merged target remains in the official-reference exposure
 domain. This script applies the matching reference-to-reference factor to the
registered target, without clipping and without fitting a scale from pixels.

This is an approximate exposure/gain normalization (ISO is nominal sensitivity),
not an absolute radiometric calibration. It writes to a NEW output root and
never modifies the original target NPZs. Only eligible train/validation scenes
are read. Test scenes are excluded by construction.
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

DEFAULT_MANIFEST = Path(
    "outputs/metadata_adaptive_pipeline_v1/evaluation/scene_split_manifest_v1.csv"
)
DEFAULT_METADATA = Path(
    "outputs/metadata_adaptive_pipeline_v1/metadata/canonical_v1/canonical_frame_metadata_v1.csv"
)
DEFAULT_FUSION_ROOT = Path(
    "outputs/metadata_adaptive_pipeline_v1/fusion_confidence_weighted_v1"
)
DEFAULT_TARGET_ROOT = Path(
    "outputs/metadata_adaptive_pipeline_v1/supervision_targets_v1"
)
DEFAULT_OUTPUT_ROOT = Path(
    "outputs/metadata_adaptive_pipeline_v1/supervision_targets_radiometric_v1"
)
CHANNELS = ("R", "G_on_R_row", "G_on_B_row", "B")


def as_bool(value: Any) -> bool:
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return False
    return str(value).strip().lower() in {"true", "1", "yes", "y", "t"}


def resolve(root: Path, path: Path) -> Path:
    return path if path.is_absolute() else root / path


def positive_number(value: Any) -> float | None:
    try:
        x = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(x) or x <= 0:
        return None
    return x


def read_scene_metadata(metadata: pd.DataFrame, scene: str) -> pd.DataFrame:
    rows = metadata[metadata["scene_id"].astype(str) == str(scene)].copy()
    if rows.empty:
        raise ValueError(f"No canonical metadata rows for scene {scene}")
    rows["frame_index"] = pd.to_numeric(rows["frame_index"], errors="raise").astype(int)
    rows = rows.sort_values("frame_index").reset_index(drop=True)
    if rows["frame_index"].tolist() != list(range(len(rows))):
        raise ValueError(f"Non-contiguous metadata frame indexes for {scene}")
    return rows


def exposure_product(row: pd.Series) -> float | None:
    exp = positive_number(row.get("exposure_time_s"))
    iso = positive_number(row.get("iso_speed"))
    if exp is None or iso is None:
        return None
    product = exp * iso
    return product if math.isfinite(product) and product > 0 else None


def stats(values: np.ndarray) -> dict[str, float]:
    x = np.asarray(values, dtype=np.float32)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return {k: float("nan") for k in ("min", "p01", "p50", "p95", "p99", "max", "mean", "std")}
    return {
        "min": float(np.min(x)),
        "p01": float(np.percentile(x, 1)),
        "p50": float(np.percentile(x, 50)),
        "p95": float(np.percentile(x, 95)),
        "p99": float(np.percentile(x, 99)),
        "max": float(np.max(x)),
        "mean": float(np.mean(x, dtype=np.float64)),
        "std": float(np.std(x, dtype=np.float64)),
    }


def process_scene(
    scene: str,
    split: str,
    project_root: Path,
    fusion_root: Path,
    target_root: Path,
    output_root: Path,
    metadata: pd.DataFrame,
    overwrite: bool,
) -> dict[str, Any]:
    fusion_path = fusion_root / "metadata" / scene / "fused_raw_v1.npz"
    target_path = target_root / "metadata" / scene / "target_raw_aligned_v1.npz"
    out_dir = output_root / "metadata" / scene
    out_npz = out_dir / "target_raw_aligned_v1.npz"
    out_report = out_dir / "radiometric_scaling_report_v1.json"

    if not fusion_path.is_file():
        raise FileNotFoundError(f"Missing fused input: {fusion_path}")
    if not target_path.is_file():
        raise FileNotFoundError(f"Missing registered target: {target_path}")
    if out_npz.is_file() and out_report.is_file() and not overwrite:
        return {"scene_id": scene, "split": split, "status": "SKIPPED_EXISTS", "output_npz": str(out_npz)}

    with np.load(fusion_path, allow_pickle=False) as zf:
        required_fusion = {"fused_raw", "selected_reference_index", "official_reference_index"}
        missing = required_fusion.difference(zf.files)
        if missing:
            raise ValueError(f"Fusion NPZ missing keys: {sorted(missing)}")
        fused = zf["fused_raw"].astype(np.float32, copy=False)
        selected_fusion = int(np.asarray(zf["selected_reference_index"]).reshape(-1)[0])
        official_fusion = int(np.asarray(zf["official_reference_index"]).reshape(-1)[0])

    with np.load(target_path, allow_pickle=False) as zt:
        payload = {key: zt[key] for key in zt.files}
    required_target = {"target_raw", "valid_mask", "metadata_reference_index", "official_reference_index", "channel_order"}
    missing = required_target.difference(payload)
    if missing:
        raise ValueError(f"Target NPZ missing keys: {sorted(missing)}")

    target = np.asarray(payload["target_raw"], dtype=np.float32)
    mask = np.asarray(payload["valid_mask"]).astype(bool)
    target_selected = int(np.asarray(payload["metadata_reference_index"]).reshape(-1)[0])
    target_official = int(np.asarray(payload["official_reference_index"]).reshape(-1)[0])
    channel_order = [str(v) for v in np.asarray(payload["channel_order"]).tolist()]

    if channel_order != list(CHANNELS):
        raise ValueError(f"Unexpected channel order for {scene}: {channel_order}")
    if selected_fusion != target_selected or official_fusion != target_official:
        raise ValueError(
            f"Reference index mismatch for {scene}: fusion=({selected_fusion},{official_fusion}), "
            f"target=({target_selected},{target_official})"
        )
    if fused.ndim != 3 or fused.shape[-1] != 4 or target.shape != fused.shape:
        raise ValueError(f"Expected matching [H,W,4] arrays, got fused={fused.shape}, target={target.shape}")
    if mask.shape != fused.shape[:2]:
        raise ValueError(f"Mask shape mismatch: {mask.shape} vs {fused.shape[:2]}")

    scene_rows = read_scene_metadata(metadata, scene)
    n = len(scene_rows)
    if not (0 <= selected_fusion < n and 0 <= official_fusion < n):
        raise ValueError(f"Reference index outside {n}-frame burst for {scene}")

    selected_row = scene_rows.iloc[selected_fusion]
    official_row = scene_rows.iloc[official_fusion]
    selected_product = exposure_product(selected_row)
    official_product = exposure_product(official_row)

    if selected_fusion == official_fusion:
        scale = 1.0
        status = "IDENTITY_SAME_REFERENCE"
        scale_source = "same_reference_no_conversion_needed"
    elif selected_product is None or official_product is None:
        # Do not silently invent unity scaling when references differ and
        # exposure metadata is unavailable. Keep a copy, but mark it unresolved.
        scale = 1.0
        status = "NEEDS_REVIEW_MISSING_REFERENCE_EXPOSURE_OR_ISO"
        scale_source = "not_applied_missing_metadata"
    else:
        scale = float(selected_product / official_product)
        if not math.isfinite(scale) or scale <= 0:
            raise ValueError(f"Invalid reference exposure scale {scale} for {scene}")
        status = "SCALED_APPROX_EXPOSURE_X_ISO"
        scale_source = "selected_reference_exposure_iso_product_divided_by_official_reference_product"

    valid = mask & np.isfinite(target).all(axis=-1)
    before = {}
    after = {}
    near_white_fraction = {}
    for c, name in enumerate(CHANNELS):
        vals_before = target[..., c][valid]
        before[name] = stats(vals_before)
        near_white_fraction[name] = float(np.mean(vals_before >= 0.999)) if vals_before.size else float("nan")

    scaled_target = target.copy()
    # Never clip. Values >1 may be valid after mapping to a longer reference
    # exposure domain; clipping would destroy linear highlight information.
    scaled_target *= np.float32(scale)
    scaled_target[~mask] = 0.0
    for c, name in enumerate(CHANNELS):
        after[name] = stats(scaled_target[..., c][valid])

    payload["target_raw"] = scaled_target.astype(np.float32, copy=False)
    payload["radiometric_scale_factor"] = np.float32(scale)
    payload["radiometric_scale_applied"] = np.uint8(status == "SCALED_APPROX_EXPOSURE_X_ISO")
    payload["radiometric_scale_status"] = np.asarray(status)
    payload["radiometric_scale_source"] = np.asarray(scale_source)

    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_npz, **payload)

    report = {
        "version": "1.0.0",
        "stage": "supervision_reference_exposure_scaling",
        "scene_id": scene,
        "split": split,
        "status": status,
        "source_target_npz": str(target_path),
        "fusion_npz": str(fusion_path),
        "output_npz": str(out_npz),
        "metadata_reference_index": selected_fusion,
        "official_reference_index": official_fusion,
        "selected_reference_exposure_time_s": positive_number(selected_row.get("exposure_time_s")),
        "selected_reference_iso_speed": positive_number(selected_row.get("iso_speed")),
        "official_reference_exposure_time_s": positive_number(official_row.get("exposure_time_s")),
        "official_reference_iso_speed": positive_number(official_row.get("iso_speed")),
        "selected_reference_exposure_iso_product": selected_product,
        "official_reference_exposure_iso_product": official_product,
        "target_scale_factor": scale,
        "scale_source": scale_source,
        "channel_order": list(CHANNELS),
        "valid_pixel_fraction": float(valid.mean()),
        "target_stats_before_scaling": before,
        "target_stats_after_scaling": after,
        "target_fraction_at_or_above_0_999_before_scaling": near_white_fraction,
        "clipping_applied": False,
        "interpretation": (
            "The target has been mapped to the metadata-selected reference exposure/gain domain "
            "using the same approximate exposure_time_s x ISO convention used by the fusion stage. "
            "This is not absolute radiometric calibration; post-scaling pair audit and visual QA are required."
        ),
        "warning": (
            "Do not treat SCALED_APPROX_EXPOSURE_X_ISO or IDENTITY_SAME_REFERENCE as automatic "
            "ground-truth approval. Missing-metadata scenes remain unresolved."
        ),
    }
    out_report.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    return {
        "scene_id": scene,
        "split": split,
        "status": status,
        "metadata_reference_index": selected_fusion,
        "official_reference_index": official_fusion,
        "target_scale_factor": scale,
        "selected_reference_exposure_iso_product": selected_product,
        "official_reference_exposure_iso_product": official_product,
        "valid_pixel_fraction": float(valid.mean()),
        "target_p99_before_max": max(before[k]["p99"] for k in CHANNELS),
        "target_max_after_max": max(after[k]["max"] for k in CHANNELS),
        "output_npz": str(out_npz),
    }


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--project-root", type=Path, default=Path("."))
    p.add_argument("--split-manifest", type=Path, default=DEFAULT_MANIFEST)
    p.add_argument("--metadata-csv", type=Path, default=DEFAULT_METADATA)
    p.add_argument("--fusion-root", type=Path, default=DEFAULT_FUSION_ROOT)
    p.add_argument("--target-root", type=Path, default=DEFAULT_TARGET_ROOT)
    p.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    p.add_argument("--splits", nargs="+", choices=("train", "validation"), default=("train", "validation"))
    p.add_argument("--scene", type=str, default=None)
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()

    root = args.project_root.resolve()
    manifest_path = resolve(root, args.split_manifest)
    metadata_path = resolve(root, args.metadata_csv)
    fusion_root = resolve(root, args.fusion_root)
    target_root = resolve(root, args.target_root)
    output_root = resolve(root, args.output_root)

    for path in (manifest_path, metadata_path, fusion_root, target_root):
        if not path.exists():
            raise FileNotFoundError(path)

    manifest = pd.read_csv(manifest_path, dtype={"scene": str, "split": str})
    required = {"scene", "split", "paired_spatial_loss_ready", "crop_mismatch_requires_geometry_review"}
    missing = required.difference(manifest.columns)
    if missing:
        raise ValueError(f"Manifest missing columns: {sorted(missing)}")
    eligible = manifest[
        manifest["split"].astype(str).str.strip().str.lower().isin(args.splits)
        & manifest["paired_spatial_loss_ready"].map(as_bool)
        & ~manifest["crop_mismatch_requires_geometry_review"].map(as_bool)
    ].copy().reset_index(drop=True)
    if args.scene:
        eligible = eligible[eligible["scene"].astype(str).eq(args.scene)].copy().reset_index(drop=True)
    if eligible.empty:
        raise RuntimeError("No eligible train/validation scenes selected")
    if eligible["split"].astype(str).str.strip().str.lower().eq("test").any():
        raise RuntimeError("Safety guard: test scene entered processing queue")

    metadata = pd.read_csv(metadata_path, dtype={"scene_id": str})
    for col in ("scene_id", "frame_index", "exposure_time_s", "iso_speed"):
        if col not in metadata.columns:
            raise ValueError(f"Canonical metadata CSV missing required column: {col}")

    print(f"Eligible scenes: {len(eligible)}")
    print(f"Splits: {eligible['split'].value_counts().to_dict()}")
    print("Test scenes read: 0")
    results: list[dict[str, Any]] = []
    for i, row in eligible.iterrows():
        scene = str(row["scene"])
        split = str(row["split"]).strip().lower()
        print(f"[{i+1}/{len(eligible)}] {split.upper()}: {scene}", flush=True)
        try:
            result = process_scene(
                scene, split, root, fusion_root, target_root, output_root,
                metadata, args.overwrite,
            )
        except Exception as exc:
            result = {
                "scene_id": scene,
                "split": split,
                "status": "FAILED",
                "error": str(exc),
                "traceback": traceback.format_exc(limit=8),
            }
        results.append(result)
        print(json.dumps(result, ensure_ascii=False, default=str), flush=True)

    output_root.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(results)
    summary_csv = output_root / "supervision_reference_exposure_scaling_summary_v1.csv"
    summary_json = output_root / "supervision_reference_exposure_scaling_summary_v1.json"
    df.to_csv(summary_csv, index=False)
    summary = {
        "version": "1.0.0",
        "stage": "supervision_reference_exposure_scaling",
        "scenes_selected": len(results),
        "status_counts": {str(k): int(v) for k, v in df["status"].value_counts().to_dict().items()},
        "split_counts": {str(k): int(v) for k, v in eligible["split"].value_counts().to_dict().items()},
        "test_scenes_read": 0,
        "source_target_root": str(target_root),
        "output_target_root": str(output_root),
        "summary_csv": str(summary_csv),
        "summary_json": str(summary_json),
        "interpretation": (
            "Scaling uses the same approximate exposure_time_s x ISO convention as fusion. "
            "No image-fitted scale is used and no values are clipped. Unresolved metadata cases "
            "must be reviewed. Run the pair audit against this output root before training."
        ),
    }
    summary_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("\n========== SCALING SUMMARY ==========")
    print(json.dumps(summary, indent=2))
    print("====================================")
    failed = int((df["status"] == "FAILED").sum())
    return 2 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
