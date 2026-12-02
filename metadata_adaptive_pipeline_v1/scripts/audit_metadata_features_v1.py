#!/usr/bin/env python3
"""Audit metadata candidate features and derive train-only preprocessing statistics.

This script is deliberately diagnostic: it does not alter source CSVs, remove rows,
clip values, or approve the candidate vector for training. It joins each frame to
the scene-level 107/23/23 split manifest and fits all preprocessing statistics on
TRAIN scenes only.

Expected project layout:
IVP/
  .venv/
  metadata_adaptive_pipeline_v1/scripts/audit_metadata_features_v1.py
  outputs/metadata_adaptive_pipeline_v1/metadata/run_002/metadata_vector_candidates.csv
  outputs/metadata_adaptive_pipeline_v1/metadata/scene_split_manifest_v1.csv

Run from the IVP project root, or pass explicit paths with the CLI arguments.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

SCRIPT_VERSION = "1.0"
EXPECTED_SPLIT_COUNTS = {"train": 107, "validation": 23, "test": 23}
IDENTIFIER_COLUMNS = ["scene_id", "frame_index", "frame_id"]
EXPECTED_FEATURE_COUNT = 33
EXPECTED_SCENES = 153
EXPECTED_FRAMES = 1355
MEANINGFUL_MISSING_FEATURES = [
    "log10_exposure_time_s",
    "log10_iso",
    "aperture_f_number",
    "log10_focal_length_mm",
    "log10_noise_shot_mean",
    "log1p_noise_read_mean",
]
BINARY_FEATURES = ["cfa_2310", "cfa_0132"]


def parse_args() -> argparse.Namespace:
    project_root = Path(__file__).resolve().parents[2]
    default_metadata = (
        project_root
        / "outputs"
        / "metadata_adaptive_pipeline_v1"
        / "metadata"
        / "run_002"
        / "metadata_vector_candidates.csv"
    )
    default_manifest = (
        project_root
        / "outputs"
        / "metadata_adaptive_pipeline_v1"
        / "training"
        / "scene_split_manifest_v1.csv"
    )
    default_schema = (
        project_root
        / "outputs"
        / "metadata_adaptive_pipeline_v1"
        / "metadata"
        / "run_002"
        / "metadata_feature_schema.json"
    )
    default_output = (
        project_root
        / "outputs"
        / "metadata_adaptive_pipeline_v1"
        / "metadata"
        / "feature_audit_v1"
    )

    parser = argparse.ArgumentParser(
        description="Audit metadata features; fit preprocessing statistics on train scenes only."
    )
    parser.add_argument("--metadata-csv", type=Path, default=default_metadata)
    parser.add_argument("--split-manifest", type=Path, default=default_manifest)
    parser.add_argument("--schema-json", type=Path, default=default_schema)
    parser.add_argument("--output-dir", type=Path, default=default_output)
    parser.add_argument(
        "--no-plots", action="store_true", help="Skip optional per-feature histogram PNGs."
    )
    parser.add_argument(
        "--expected-frames", type=int, default=EXPECTED_FRAMES,
        help="Expected metadata rows; set to 0 to disable this exact-count check.",
    )
    parser.add_argument(
        "--expected-scenes", type=int, default=EXPECTED_SCENES,
        help="Expected scenes; set to 0 to disable this exact-count check.",
    )
    return parser.parse_args()


def json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        number = float(value)
        return number if math.isfinite(number) else None
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if pd.isna(value):
        return None
    if isinstance(value, (Path,)):
        return str(value)
    return value


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(
        json.dumps(json_safe(payload), indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def require_columns(df: pd.DataFrame, columns: list[str], source_name: str) -> None:
    missing = [column for column in columns if column not in df.columns]
    if missing:
        raise ValueError(f"{source_name} is missing required columns: {missing}")


def load_feature_order(metadata: pd.DataFrame, schema_path: Path) -> list[str]:
    if schema_path.exists():
        try:
            schema = json.loads(schema_path.read_text(encoding="utf-8"))
            feature_order = schema.get("feature_order")
            if not isinstance(feature_order, list) or not feature_order:
                raise ValueError("schema JSON has no non-empty feature_order list")
            features = [str(item) for item in feature_order]
        except Exception as exc:
            raise ValueError(f"Could not read feature schema {schema_path}: {exc}") from exc
    else:
        # Fallback is intentionally strict and follows the CSV's source feature order.
        features = [
            column for column in metadata.columns
            if column not in IDENTIFIER_COLUMNS and not column.startswith("missing__")
        ]

    missing = [feature for feature in features if feature not in metadata.columns]
    if missing:
        raise ValueError(f"Candidate CSV lacks schema features: {missing}")
    return features


def quantile_or_none(series: pd.Series, q: float) -> float | None:
    value = series.quantile(q)
    return None if pd.isna(value) else float(value)


def describe_feature(series: pd.Series) -> dict[str, Any]:
    numeric = pd.to_numeric(series, errors="coerce")
    valid = numeric.dropna()
    if valid.empty:
        return {
            "count": 0, "missing_count": int(numeric.isna().sum()),
            "missing_fraction": float(numeric.isna().mean()), "unique_count": 0,
            "mean": None, "std": None, "min": None, "p01": None,
            "p05": None, "q25": None, "median": None, "q75": None,
            "p95": None, "p99": None, "max": None, "skew": None,
        }
    return {
        "count": int(valid.size),
        "missing_count": int(numeric.isna().sum()),
        "missing_fraction": float(numeric.isna().mean()),
        "unique_count": int(valid.nunique()),
        "mean": float(valid.mean()),
        "std": float(valid.std(ddof=1)) if valid.size > 1 else 0.0,
        "min": float(valid.min()),
        "p01": quantile_or_none(valid, 0.01),
        "p05": quantile_or_none(valid, 0.05),
        "q25": quantile_or_none(valid, 0.25),
        "median": float(valid.median()),
        "q75": quantile_or_none(valid, 0.75),
        "p95": quantile_or_none(valid, 0.95),
        "p99": quantile_or_none(valid, 0.99),
        "max": float(valid.max()),
        "skew": float(valid.skew()) if valid.size > 2 and valid.nunique() > 1 else 0.0,
    }


def build_summary_tables(
    joined: pd.DataFrame, features: list[str]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    all_rows: list[dict[str, Any]] = []
    split_rows: list[dict[str, Any]] = []
    for feature in features:
        all_rows.append({"feature": feature, **describe_feature(joined[feature])})
        for split in ["train", "validation", "test"]:
            subset = joined.loc[joined["split"] == split, feature]
            split_rows.append({"feature": feature, "split": split, **describe_feature(subset)})
    return pd.DataFrame(all_rows), pd.DataFrame(split_rows)


def build_missingness_tables(
    joined: pd.DataFrame, features: list[str], meaningful_masks: list[str]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows: list[dict[str, Any]] = []
    for feature in features:
        for split in ["train", "validation", "test", "all"]:
            subset = joined if split == "all" else joined.loc[joined["split"] == split]
            missing = pd.to_numeric(subset[feature], errors="coerce").isna()
            rows.append({
                "feature": feature,
                "split": split,
                "rows": int(len(subset)),
                "missing_count": int(missing.sum()),
                "present_count": int((~missing).sum()),
                "missing_fraction": float(missing.mean()) if len(subset) else None,
            })
    missingness_summary = pd.DataFrame(rows)

    patterns = (
        joined.groupby(meaningful_masks + ["split"], dropna=False)
        .size().rename("frame_count").reset_index()
    )
    # Add the corresponding scene count for each missingness pattern and split.
    scene_patterns = joined[IDENTIFIER_COLUMNS[:1] + meaningful_masks + ["split"]].drop_duplicates()
    scene_counts = (
        scene_patterns.groupby(meaningful_masks + ["split"], dropna=False)["scene_id"]
        .nunique().rename("scene_count").reset_index()
    )
    patterns = patterns.merge(scene_counts, on=meaningful_masks + ["split"], how="left")
    return missingness_summary, patterns


def build_outlier_reports(
    joined: pd.DataFrame, features: list[str]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    summary_rows: list[dict[str, Any]] = []
    flag_rows: list[dict[str, Any]] = []
    train = joined.loc[joined["split"] == "train"]

    for feature in features:
        train_values = pd.to_numeric(train[feature], errors="coerce").dropna()
        if train_values.empty:
            summary_rows.append({"feature": feature, "status": "no_training_values"})
            continue

        # IQR/MAD flags are not meaningful for binary or very low-cardinality
        # metadata (for example CFA indicators and aperture values). Report those
        # distributions separately instead of labelling valid categories as outliers.
        train_unique_count = int(train_values.nunique())
        if feature in BINARY_FEATURES or train_unique_count <= 5:
            summary_rows.append({
                "feature": feature,
                "status": "skipped_low_cardinality_review_value_counts_instead",
                "train_observed_count": int(train_values.size),
                "train_unique_count": train_unique_count,
                "all_iqr_flag_count": 0,
                "all_robust_z_flag_count": 0,
                "interpretation": "low_cardinality_feature_not_subject_to_continuous_outlier_rules",
            })
            continue

        q1 = float(train_values.quantile(0.25))
        median = float(train_values.median())
        q3 = float(train_values.quantile(0.75))
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        mad = float((train_values - median).abs().median())
        robust_scale = 1.4826 * mad

        all_values = pd.to_numeric(joined[feature], errors="coerce")
        iqr_flags = all_values.notna() & ((all_values < lower) | (all_values > upper))
        if robust_scale > 0:
            robust_z = (all_values - median) / robust_scale
            robust_flags = all_values.notna() & (robust_z.abs() > 3.5)
        else:
            robust_z = pd.Series(np.nan, index=joined.index, dtype=float)
            robust_flags = pd.Series(False, index=joined.index)

        summary_rows.append({
            "feature": feature,
            "status": "continuous_feature_reviewed_with_train_only_fences",
            "train_observed_count": int(train_values.size),
            "train_q1": q1,
            "train_median": median,
            "train_q3": q3,
            "train_iqr": iqr,
            "train_iqr_lower_fence": lower,
            "train_iqr_upper_fence": upper,
            "train_mad": mad,
            "train_robust_scale_1_4826_mad": robust_scale,
            "all_iqr_flag_count": int(iqr_flags.sum()),
            "train_iqr_flag_count": int((iqr_flags & (joined["split"] == "train")).sum()),
            "validation_iqr_flag_count": int((iqr_flags & (joined["split"] == "validation")).sum()),
            "test_iqr_flag_count": int((iqr_flags & (joined["split"] == "test")).sum()),
            "all_robust_z_flag_count": int(robust_flags.sum()),
            "robust_z_threshold": 3.5,
            "interpretation": "review_flag_only_no_clipping_or_row_removal",
        })

        flagged_indices = joined.index[iqr_flags | robust_flags]
        for idx in flagged_indices:
            row = joined.loc[idx]
            flag_rows.append({
                "scene_id": row["scene_id"],
                "frame_index": int(row["frame_index"]),
                "frame_id": row["frame_id"],
                "split": row["split"],
                "feature": feature,
                "value": float(all_values.loc[idx]),
                "iqr_flag": bool(iqr_flags.loc[idx]),
                "robust_z_flag": bool(robust_flags.loc[idx]),
                "train_iqr_lower_fence": lower,
                "train_iqr_upper_fence": upper,
                "train_median": median,
                "train_robust_z": (
                    float(robust_z.loc[idx]) if pd.notna(robust_z.loc[idx]) else None
                ),
            })

    outlier_summary = pd.DataFrame(summary_rows)
    outlier_records = pd.DataFrame(flag_rows)
    if not outlier_records.empty:
        outlier_records = outlier_records.sort_values(
            ["feature", "split", "scene_id", "frame_index"]
        )
    return outlier_summary, outlier_records


def build_low_cardinality_value_counts(
    joined: pd.DataFrame, features: list[str], max_unique: int = 5
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    train = joined.loc[joined["split"] == "train"]
    for feature in features:
        train_values = pd.to_numeric(train[feature], errors="coerce").dropna()
        if train_values.nunique() > max_unique:
            continue
        all_values = pd.to_numeric(joined[feature], errors="coerce")
        for value in sorted(all_values.dropna().unique().tolist()):
            item: dict[str, Any] = {
                "feature": feature,
                "value": float(value),
                "all_frame_count": int((all_values == value).sum()),
            }
            for split in ["train", "validation", "test"]:
                split_values = pd.to_numeric(
                    joined.loc[joined["split"] == split, feature], errors="coerce"
                )
                item[f"{split}_frame_count"] = int((split_values == value).sum())
            rows.append(item)
    return pd.DataFrame(rows)


def build_preprocessing_candidate(
    joined: pd.DataFrame, features: list[str], meaningful_masks: list[str]
) -> dict[str, Any]:
    train = joined.loc[joined["split"] == "train"]
    medians: dict[str, float] = {}
    standardization: dict[str, dict[str, float]] = {}
    constant_features: list[str] = []
    continuous_features = [feature for feature in features if feature not in BINARY_FEATURES]

    for feature in features:
        values = pd.to_numeric(train[feature], errors="coerce")
        if values.notna().sum() == 0:
            raise ValueError(f"Feature '{feature}' has no observed values in training split")
        medians[feature] = float(values.median())
        imputed = values.fillna(medians[feature])
        std = float(imputed.std(ddof=0))
        mean = float(imputed.mean())
        if std <= 1e-12:
            constant_features.append(feature)
        if feature in continuous_features:
            standardization[feature] = {
                "mean_after_train_median_imputation": mean,
                "std_after_train_median_imputation": std,
            }

    # Only masks that vary in the current dataset carry information.
    active_masks = []
    constant_masks = []
    for feature in features:
        mask_name = f"missing__{feature}"
        if mask_name not in joined.columns:
            continue
        unique_values = set(pd.to_numeric(joined[mask_name], errors="coerce").dropna().unique())
        if len(unique_values) > 1:
            active_masks.append(mask_name)
        else:
            constant_masks.append(mask_name)

    model_feature_order = features + active_masks
    return {
        "status": "proposed_preprocessing_only_not_approved_for_training",
        "fit_scope": "train_split_frames_only",
        "split_scene_counts": EXPECTED_SPLIT_COUNTS,
        "candidate_feature_count": len(features),
        "candidate_feature_order": features,
        "informative_missingness_indicator_count": len(active_masks),
        "informative_missingness_indicators": active_masks,
        "constant_missingness_indicators_excluded": constant_masks,
        "proposed_model_input_feature_count": len(model_feature_order),
        "proposed_model_input_feature_order": model_feature_order,
        "imputation": {
            "method": "training_split_median_per_feature",
            "medians_fit_on_train_only": medians,
            "apply_before_standardization": True,
        },
        "standardization": {
            "method": "z_score",
            "statistics_fit_on_train_only_after_train_median_imputation": standardization,
            "features_to_standardize": continuous_features,
            "features_not_to_standardize": BINARY_FEATURES + active_masks,
            "zero_or_near_zero_variance_features": constant_features,
        },
        "missingness_policy": (
            "Use the six varying missingness indicators; constant all-zero masks are excluded. "
            "Do not confuse a valid numeric zero with a missing value."
        ),
        "outlier_policy": "flag_for_review_only; no clipping, deletion, or automatic replacement",
        "weighting_note": "Statistics are frame-weighted across training frames, not scene-balanced.",
        "important_limitations": [
            "This is a preprocessing proposal, not a frozen training contract.",
            "Review outlier records and split-wise distribution differences before approval.",
            "The two CFA indicators are complementary one-hot indicators and remain unscaled.",
            "Lens-map planes retain stored order; their physical channel semantics are not asserted here.",
        ],
    }


def validate_inputs(
    metadata: pd.DataFrame,
    manifest: pd.DataFrame,
    features: list[str],
    expected_frames: int,
    expected_scenes: int,
) -> tuple[pd.DataFrame, dict[str, Any], list[str]]:
    require_columns(metadata, IDENTIFIER_COLUMNS, "Metadata CSV")
    require_columns(manifest, ["scene", "split"], "Scene split manifest")
    require_columns(metadata, features, "Metadata CSV")

    checks: dict[str, Any] = {}
    errors: list[str] = []

    # Numeric conversion is explicit; non-numeric nonblank values become an error.
    for feature in features:
        original = metadata[feature]
        converted = pd.to_numeric(original, errors="coerce")
        invalid_text = original.notna() & converted.isna()
        if invalid_text.any():
            errors.append(f"Feature '{feature}' has {int(invalid_text.sum())} non-numeric nonblank values")
        non_finite = converted.notna() & ~np.isfinite(converted.astype(float))
        if non_finite.any():
            errors.append(f"Feature '{feature}' has {int(non_finite.sum())} infinite values")
        metadata[feature] = converted

    if metadata["frame_id"].duplicated().any():
        errors.append("Metadata CSV contains duplicate frame_id values")
    if metadata["scene_id"].isna().any():
        errors.append("Metadata CSV contains blank scene_id values")
    if metadata["frame_id"].isna().any():
        errors.append("Metadata CSV contains blank frame_id values")

    duplicate_scenes = manifest["scene"].duplicated().sum()
    if duplicate_scenes:
        errors.append(f"Split manifest contains {int(duplicate_scenes)} duplicate scene rows")
    unexpected_splits = sorted(set(manifest["split"].dropna().astype(str)) - set(EXPECTED_SPLIT_COUNTS))
    if unexpected_splits:
        errors.append(f"Unexpected split labels: {unexpected_splits}")

    scene_counts = manifest["split"].value_counts().to_dict()
    for split, expected in EXPECTED_SPLIT_COUNTS.items():
        observed = int(scene_counts.get(split, 0))
        if observed != expected:
            errors.append(f"Split '{split}' has {observed} scenes; expected {expected}")

    metadata_scenes = set(metadata["scene_id"].astype(str).unique())
    manifest_scenes = set(manifest["scene"].astype(str).unique())
    missing_in_manifest = sorted(metadata_scenes - manifest_scenes)
    missing_in_metadata = sorted(manifest_scenes - metadata_scenes)
    if missing_in_manifest:
        errors.append(f"Metadata scenes absent from manifest: {missing_in_manifest[:10]}")
    if missing_in_metadata:
        errors.append(f"Manifest scenes absent from metadata: {missing_in_metadata[:10]}")

    if expected_frames and len(metadata) != expected_frames:
        errors.append(f"Metadata row count is {len(metadata)}; expected {expected_frames}")
    if expected_scenes and len(metadata_scenes) != expected_scenes:
        errors.append(f"Metadata scene count is {len(metadata_scenes)}; expected {expected_scenes}")

    joined = metadata.merge(
        manifest[["scene", "split"]].rename(columns={"scene": "scene_id"}),
        on="scene_id", how="left", validate="many_to_one", indicator=True,
    )
    if (joined["_merge"] != "both").any():
        errors.append("Some metadata rows did not receive a split assignment")
    joined = joined.drop(columns=["_merge"])

    # Verify CSV missingness indicators exactly match the feature null masks.
    mask_columns_present = []
    mask_mismatches = {}
    for feature in features:
        mask_name = f"missing__{feature}"
        if mask_name not in metadata.columns:
            continue
        mask_columns_present.append(mask_name)
        mask_values = pd.to_numeric(metadata[mask_name], errors="coerce")
        if mask_values.isna().any() or not set(mask_values.unique()).issubset({0, 1}):
            mask_mismatches[mask_name] = "mask is not complete binary 0/1"
            continue
        expected_mask = metadata[feature].isna().astype(int)
        mismatch_count = int((mask_values.astype(int) != expected_mask).sum())
        if mismatch_count:
            mask_mismatches[mask_name] = mismatch_count
    expected_mask_columns = [f"missing__{feature}" for feature in features]
    missing_mask_columns = [name for name in expected_mask_columns if name not in metadata.columns]
    if missing_mask_columns:
        errors.append(f"Missing expected missingness indicator columns: {missing_mask_columns}")
    if mask_mismatches:
        errors.append(f"Missingness indicator inconsistencies: {mask_mismatches}")

    # Canonical CFA indicators should be binary and mutually exclusive, with no missing rows.
    cfa_status = "not_checked"
    if all(column in metadata.columns for column in BINARY_FEATURES):
        cfa = metadata[BINARY_FEATURES].apply(pd.to_numeric, errors="coerce")
        valid_binary = all(set(cfa[column].dropna().unique()).issubset({0, 1}) for column in BINARY_FEATURES)
        complete = not cfa.isna().any().any()
        mutually_exclusive = bool((cfa.sum(axis=1) == 1).all())
        cfa_status = {
            "binary": bool(valid_binary),
            "complete": bool(complete),
            "exactly_one_active_per_frame": mutually_exclusive,
        }
        if not (valid_binary and complete and mutually_exclusive):
            errors.append(f"CFA indicators failed binary/complete/one-hot validation: {cfa_status}")

    checks.update({
        "metadata_rows": int(len(metadata)),
        "metadata_scenes": int(len(metadata_scenes)),
        "duplicate_frame_ids": int(metadata["frame_id"].duplicated().sum()),
        "manifest_scene_counts": {key: int(scene_counts.get(key, 0)) for key in EXPECTED_SPLIT_COUNTS},
        "metadata_scenes_missing_from_manifest": missing_in_manifest,
        "manifest_scenes_missing_from_metadata": missing_in_metadata,
        "missingness_mask_columns_present": int(len(mask_columns_present)),
        "missingness_mask_mismatches": mask_mismatches,
        "cfa_indicator_validation": cfa_status,
        "feature_count": int(len(features)),
    })

    if errors:
        raise ValueError("Input validation failed:\n - " + "\n - ".join(errors))
    return joined, checks, mask_columns_present


def create_histograms(joined: pd.DataFrame, features: list[str], output_dir: Path) -> dict[str, Any]:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:  # plotting is optional; numerical audit remains valid
        return {"created": False, "reason": f"matplotlib unavailable: {exc}"}

    output_dir.mkdir(parents=True, exist_ok=True)
    created = 0
    for feature in features:
        values = pd.to_numeric(joined[feature], errors="coerce").dropna()
        if values.empty:
            continue
        fig, ax = plt.subplots(figsize=(7, 4.5))
        ax.hist(values.to_numpy(), bins="auto")
        ax.set_title(feature)
        ax.set_xlabel("Value")
        ax.set_ylabel("Frame count")
        ax.grid(True, alpha=0.25)
        fig.tight_layout()
        safe_name = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in feature)
        fig.savefig(output_dir / f"{safe_name}.png", dpi=140)
        plt.close(fig)
        created += 1
    return {"created": True, "histograms_created": created, "directory": str(output_dir)}


def main() -> int:
    args = parse_args()
    metadata_path = args.metadata_csv.expanduser().resolve()
    manifest_path = args.split_manifest.expanduser().resolve()
    schema_path = args.schema_json.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()

    for path, label in [
        (metadata_path, "metadata CSV"),
        (manifest_path, "scene split manifest"),
    ]:
        if not path.is_file():
            print(f"ERROR: {label} not found: {path}", file=sys.stderr)
            return 2

    print("Metadata Feature Audit v1")
    print(f"Metadata CSV : {metadata_path}")
    print(f"Split manifest: {manifest_path}")
    print(f"Output dir   : {output_dir}")

    try:
        metadata = pd.read_csv(metadata_path, low_memory=False)
        manifest = pd.read_csv(manifest_path, low_memory=False)
        features = load_feature_order(metadata, schema_path)
        if len(features) != EXPECTED_FEATURE_COUNT:
            raise ValueError(
                f"Expected {EXPECTED_FEATURE_COUNT} candidate features from schema; found {len(features)}"
            )
        joined, input_checks, mask_columns_present = validate_inputs(
            metadata.copy(), manifest, features, args.expected_frames, args.expected_scenes
        )
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    if output_dir.exists():
        print(
            f"ERROR: Output directory already exists; refusing to overwrite it: {output_dir}\n"
            "Choose a new output directory or archive the previous audit first.",
            file=sys.stderr,
        )
        return 2
    output_dir.mkdir(parents=True, exist_ok=False)

    try:
        # Preserve a joined audit table, but do not write altered source inputs.
        joined.to_csv(output_dir / "metadata_with_split_v1.csv", index=False)

        summary_all, summary_by_split = build_summary_tables(joined, features)
        summary_all.to_csv(output_dir / "feature_summary_all_v1.csv", index=False)
        summary_by_split.to_csv(output_dir / "feature_summary_by_split_v1.csv", index=False)

        meaningful_masks = [
            f"missing__{feature}" for feature in MEANINGFUL_MISSING_FEATURES
            if f"missing__{feature}" in joined.columns
        ]
        missingness_summary, missingness_patterns = build_missingness_tables(
            joined, features, meaningful_masks
        )
        missingness_summary.to_csv(output_dir / "missingness_summary_v1.csv", index=False)
        missingness_patterns.to_csv(output_dir / "missingness_patterns_by_split_v1.csv", index=False)

        outlier_summary, outlier_records = build_outlier_reports(joined, features)
        outlier_summary.to_csv(output_dir / "outlier_summary_train_fences_v1.csv", index=False)
        outlier_records.to_csv(output_dir / "outlier_records_train_fences_v1.csv", index=False)
        low_cardinality_counts = build_low_cardinality_value_counts(joined, features)
        low_cardinality_counts.to_csv(
            output_dir / "low_cardinality_value_counts_v1.csv", index=False
        )

        train_numeric = joined.loc[joined["split"] == "train", features].apply(
            pd.to_numeric, errors="coerce"
        )
        train_numeric.corr(method="pearson", min_periods=3).to_csv(
            output_dir / "correlation_matrix_train_only_v1.csv"
        )

        preprocessing = build_preprocessing_candidate(joined, features, meaningful_masks)
        write_json(output_dir / "preprocessing_candidate_train_only_v1.json", preprocessing)

        plot_result = {"created": False, "reason": "skipped by --no-plots"}
        if not args.no_plots:
            plot_result = create_histograms(joined, features, output_dir / "histograms")

        missingness_mismatch_count = sum(
            int(value) if isinstance(value, int) else 1
            for value in input_checks["missingness_mask_mismatches"].values()
        )
        report = {
            "script": "audit_metadata_features_v1.py",
            "script_version": SCRIPT_VERSION,
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "metadata_csv": str(metadata_path),
            "split_manifest": str(manifest_path),
            "schema_json": str(schema_path) if schema_path.exists() else None,
            "output_dir": str(output_dir),
            "status": "completed_diagnostic_review_not_schema_approval",
            "input_checks": input_checks,
            "split_frame_counts": {
                key: int(value) for key, value in joined["split"].value_counts().to_dict().items()
            },
            "meaningful_missingness_indicators": meaningful_masks,
            "constant_or_absent_missingness_indicators": [
                f"missing__{feature}" for feature in features
                if f"missing__{feature}" not in meaningful_masks
            ],
            "outlier_flagged_feature_value_pairs": int(len(outlier_records)),
            "outlier_policy": "review_only_no_clipping_no_row_removal",
            "histograms": plot_result,
            "outputs": [
                "metadata_with_split_v1.csv",
                "feature_summary_all_v1.csv",
                "feature_summary_by_split_v1.csv",
                "missingness_summary_v1.csv",
                "missingness_patterns_by_split_v1.csv",
                "outlier_summary_train_fences_v1.csv",
                "outlier_records_train_fences_v1.csv",
                "low_cardinality_value_counts_v1.csv",
                "correlation_matrix_train_only_v1.csv",
                "preprocessing_candidate_train_only_v1.json",
            ],
            "important_notes": [
                "All imputation, scaling, IQR fences, and robust outlier reference values are fit on train frames only.",
                "Validation and test rows are only evaluated against train-derived statistics.",
                "Outlier flags do not mean data errors; inspect source metadata before taking action.",
                "The preprocessing JSON is a proposal and does not approve training or freeze the schema.",
                "Source candidate CSV and scene split manifest are read-only inputs.",
            ],
        }
        write_json(output_dir / "audit_report_v1.json", report)

    except Exception as exc:
        print(f"ERROR while writing audit outputs: {exc}", file=sys.stderr)
        print(f"Partial outputs, if any, are in: {output_dir}", file=sys.stderr)
        return 3

    print("\n========== FEATURE AUDIT SUMMARY ==========")
    print(f"Scenes: {joined['scene_id'].nunique()}")
    print(f"Frames: {len(joined)}")
    print(f"Candidate features: {len(features)}")
    print(f"Train / validation / test frames: "
          f"{int((joined['split']=='train').sum())} / "
          f"{int((joined['split']=='validation').sum())} / "
          f"{int((joined['split']=='test').sum())}")
    print(f"Meaningful missingness indicators: {len(meaningful_masks)}")
    print(f"Outlier feature-value flags (review only): {len(outlier_records)}")
    print(f"Histograms: {plot_result}")
    print(f"Reports saved to: {output_dir}")
    print("\nNOTE: This is a diagnostic audit. Candidate features are NOT yet approved for training.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
