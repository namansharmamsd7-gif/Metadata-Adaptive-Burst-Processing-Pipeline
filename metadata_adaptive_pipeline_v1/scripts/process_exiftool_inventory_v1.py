#!/usr/bin/env python3
"""Build canonical, source-traceable frame metadata from an ExifTool JSON dump.

This script is intentionally conservative:
- ExifTool group-specific values are preserved; IFD0 and ExifIFD are never silently merged.
- For camera scalars, valid IFD0 values are preferred; ExifIFD is used if IFD0 is absent/invalid.
- Disagreements are written to metadata_conflicts_v1.csv.
- Zero/invalid values are distinct from absent tags.
- NoiseProfile coefficients are preserved exactly; a zero read-noise coefficient is valid.
- run_002 is supplemental only for RAWpy cross-checks, lens-map statistics and rgb2rgb values.
- No normalization or final neural-network feature vector is produced here.

Example (PowerShell):
python metadata_adaptive_pipeline_v1/scripts/process_exiftool_inventory_v1.py `
  --inventory outputs/metadata_adaptive_pipeline_v1/metadata/exiftool_full_inventory_v1.json `
  --run2-csv outputs/metadata_adaptive_pipeline_v1/metadata/run_002/frame_metadata.csv `
  --split-manifest outputs/metadata_adaptive_pipeline_v1/evaluation/scene_split_manifest_v1.csv `
  --output-dir outputs/metadata_adaptive_pipeline_v1/metadata/canonical_v1
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import re
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

CAMERA_TAGS = {
    "exposure_time_s": ("ExposureTime", 1e-4),
    "aperture_f_number": ("FNumber", 1e-4),
    "iso_speed": ("ISO", 1e-4),
    "focal_length_mm": ("FocalLength", 1e-4),
}
RAW_FEATURE_TAGS = {
    "dng_cfa_pattern": "IFD0:CFAPattern2",
    "cfa_repeat_pattern_dim": "IFD0:CFARepeatPatternDim",
    "cfa_plane_color": "IFD0:CFAPlaneColor",
    "black_level_repeat_dim": "IFD0:BlackLevelRepeatDim",
    "black_level": "IFD0:BlackLevel",
    "white_level": "IFD0:WhiteLevel",
    "as_shot_neutral": "IFD0:AsShotNeutral",
    "color_matrix1": "IFD0:ColorMatrix1",
    "color_matrix2": "IFD0:ColorMatrix2",
    "camera_calibration1": "IFD0:CameraCalibration1",
    "camera_calibration2": "IFD0:CameraCalibration2",
    "analog_balance": "IFD0:AnalogBalance",
    "baseline_exposure": "IFD0:BaselineExposure",
    "baseline_noise": "IFD0:BaselineNoise",
    "baseline_sharpness": "IFD0:BaselineSharpness",
    "bayer_green_split": "IFD0:BayerGreenSplit",
    "dng_version": "IFD0:DNGVersion",
    "dng_backward_version": "IFD0:DNGBackwardVersion",
    "unique_camera_model": "IFD0:UniqueCameraModel",
    "camera_make": "IFD0:Make",
    "camera_model": "IFD0:Model",
    "orientation": "IFD0:Orientation",
    "software": "IFD0:Software",
    "opcode_list2": "IFD0:OpcodeList2",
}
SIDECAR_COLUMNS = [
    "canonical_cfa_pattern_key", "lens_map_present", "lens_map_shape",
    "lens_map_min", "lens_map_max", "lens_map_mean", "lens_map_std",
    *[f"lens_map_plane{i}_{stat}" for i in range(4) for stat in ("mean", "std")],
    *[f"rgb2rgb_{i}" for i in range(9)], "rawpy_error",
]
SPLIT_COLUMNS = [
    "split", "reference_index_20171023", "reference_file",
    "development_exposed", "paired_spatial_loss_ready", "burst_length",
    "burst_length_bucket", "cfa_pattern", "input_reference_shape",
    "merged_shape", "crop_mismatch_requires_geometry_review",
]


def is_number(x: Any) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(float(x))


def as_float(x: Any) -> Optional[float]:
    if is_number(x):
        return float(x)
    if isinstance(x, str):
        s = x.strip()
        if not s or s.lower() in {"none", "null", "nan", "n/a"}:
            return None
        try:
            v = float(s)
            return v if math.isfinite(v) else None
        except ValueError:
            return None
    return None


def parse_number_vector(value: Any) -> List[float]:
    """Parse ExifTool -n numeric vectors, commonly serialized as space strings."""
    if value is None:
        return []
    if isinstance(value, (list, tuple)):
        out: List[float] = []
        for item in value:
            v = as_float(item)
            if v is not None:
                out.append(v)
        return out
    if is_number(value):
        return [float(value)]
    if isinstance(value, str):
        s = value.strip()
        if not s or s.startswith("(Binary data"):
            return []
        # ExifTool -n output for ordinary numeric arrays is space-separated.
        tokens = re.split(r"[\s,]+", s)
        out = []
        for token in tokens:
            if not token:
                continue
            v = as_float(token)
            if v is None:
                return []
            out.append(v)
        return out
    return []


def scene_frame_from_source(source: str) -> Tuple[str, int, str]:
    normalized = str(source).replace("\\", "/")
    m = re.search(r"/bursts/([^/]+)/payload_N(\d+)\.dng$", normalized, re.IGNORECASE)
    if not m:
        raise ValueError(f"Cannot derive scene/frame from SourceFile: {source}")
    scene_id = m.group(1)
    frame_index = int(m.group(2))
    return scene_id, frame_index, f"{scene_id}_N{frame_index:03d}"


def load_csv_index(path: Optional[str], key_fields: Tuple[str, ...], label: str) -> Dict[Any, Dict[str, str]]:
    if not path:
        return {}
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"{label} not found: {p}")
    index: Dict[Any, Dict[str, str]] = {}
    with p.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames:
            raise ValueError(f"{label} has no CSV header: {p}")
        for row in reader:
            if len(key_fields) == 1:
                key: Any = row.get(key_fields[0], "")
            else:
                parts = []
                for field in key_fields:
                    raw = row.get(field, "")
                    if field == "frame_index":
                        try:
                            raw = str(int(float(raw)))
                        except (ValueError, TypeError):
                            raw = str(raw)
                    parts.append(str(raw))
                key = tuple(parts)
            if key in index:
                raise ValueError(f"Duplicate key {key!r} in {label}: {p}")
            index[key] = row
    return index


def scalar_resolution(record: Dict[str, Any], tag: str, rel_tol: float) -> Dict[str, Any]:
    """Resolve a camera scalar without hiding where it came from or conflicts."""
    key0, keye = f"IFD0:{tag}", f"ExifIFD:{tag}"
    present0, presente = key0 in record, keye in record
    v0 = as_float(record.get(key0)) if present0 else None
    ve = as_float(record.get(keye)) if presente else None
    valid0 = v0 is not None and v0 > 0
    valide = ve is not None and ve > 0
    mismatch = bool(valid0 and valide and not math.isclose(v0, ve, rel_tol=rel_tol, abs_tol=1e-12))

    if valid0:
        chosen, source = v0, "IFD0"
        status = "valid_ifd0_preferred_conflict" if mismatch else ("valid_both_groups_agree" if valide else "valid_ifd0")
    elif valide:
        chosen, source = ve, "ExifIFD_fallback"
        status = "valid_exif_fallback_ifd0_invalid" if present0 else "valid_exif_fallback"
    elif present0 or presente:
        chosen, source, status = None, "", "present_but_zero_or_invalid"
    else:
        chosen, source, status = None, "", "absent_from_exiftool_inventory"

    return {
        "value": chosen,
        "source": source,
        "status": status,
        "IFD0_value": v0,
        "ExifIFD_value": ve,
        "IFD0_tag_present": present0,
        "ExifIFD_tag_present": presente,
        "group_conflict": mismatch,
    }


def json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    if is_number(value):
        return float(value) if isinstance(value, float) else int(value)
    if value is None or isinstance(value, (str, bool)):
        return value
    return str(value)


def write_csv(path: Path, rows: List[Dict[str, Any]], fieldnames: List[str]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            cooked = {}
            for k in fieldnames:
                v = row.get(k)
                if isinstance(v, (dict, list, tuple)):
                    cooked[k] = json.dumps(json_safe(v), ensure_ascii=False)
                elif v is None:
                    cooked[k] = ""
                else:
                    cooked[k] = v
            writer.writerow(cooked)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--inventory", required=True, help="ExifTool full inventory JSON")
    ap.add_argument("--run2-csv", default=None, help="Optional run_002/frame_metadata.csv for supplemental fields and RAWpy cross-checks")
    ap.add_argument("--split-manifest", default=None, help="Optional scene_split_manifest_v1.csv")
    ap.add_argument("--output-dir", required=True, help="New output folder; non-empty folders are protected")
    ap.add_argument("--expected-records", type=int, default=1355)
    ap.add_argument("--overwrite", action="store_true", help="Allow replacing files in output directory")
    args = ap.parse_args()

    inventory_path = Path(args.inventory)
    if not inventory_path.exists():
        raise FileNotFoundError(f"ExifTool inventory not found: {inventory_path}")
    out_dir = Path(args.output_dir)
    if out_dir.exists() and any(out_dir.iterdir()) and not args.overwrite:
        raise FileExistsError(f"Output directory is non-empty: {out_dir}. Choose a new folder or pass --overwrite.")
    out_dir.mkdir(parents=True, exist_ok=True)

    with inventory_path.open("r", encoding="utf-8-sig") as f:
        inventory = json.load(f)
    if not isinstance(inventory, list):
        raise TypeError("Expected ExifTool JSON to be a list of per-file objects.")
    if args.expected_records and len(inventory) != args.expected_records:
        raise ValueError(f"Expected {args.expected_records} records, found {len(inventory)}. Refusing to create a partial canonical dataset.")

    run2 = load_csv_index(args.run2_csv, ("scene_id", "frame_index"), "run_002 frame metadata") if args.run2_csv else {}
    split = load_csv_index(args.split_manifest, ("scene",), "scene split manifest") if args.split_manifest else {}

    canonical_rows: List[Dict[str, Any]] = []
    jsonl_records: List[Dict[str, Any]] = []
    conflicts: List[Dict[str, Any]] = []
    tag_counts = Counter()
    group_tag_counts = Counter()
    tag_values = defaultdict(set)
    scene_ids = set()
    seen_frame_keys = set()
    status_counts = {field: Counter() for field in CAMERA_TAGS}
    sidecar_matches = 0
    split_matches = 0
    noise_profile_valid = 0
    noise_profile_absent = 0
    noise_profile_invalid = 0
    noise_profile_lengths = Counter()

    for rec in inventory:
        source = rec.get("SourceFile")
        if not source:
            raise ValueError("A JSON record has no SourceFile; cannot establish frame identity.")
        scene_id, frame_index, frame_id = scene_frame_from_source(source)
        frame_key = (scene_id, frame_index)
        if frame_key in seen_frame_keys:
            raise ValueError(f"Duplicate DNG frame identity: {frame_key}")
        seen_frame_keys.add(frame_key)
        scene_ids.add(scene_id)

        for full_tag, value in rec.items():
            if ":" in full_tag:
                group, tag = full_tag.split(":", 1)
                group_tag_counts[(group, tag)] += 1
                tag_counts[tag] += 1
                if value is not None:
                    tag_values[(group, tag)].add(json.dumps(json_safe(value), sort_keys=True, ensure_ascii=False))

        row: Dict[str, Any] = {
            "scene_id": scene_id,
            "frame_index": frame_index,
            "frame_id": frame_id,
            "raw_filename": Path(str(source).replace("\\", "/")).name,
            "source_file": source,
            "exiftool_version": rec.get("ExifTool:ExifToolVersion"),
        }

        # Camera exposure scalars: IFD0 is primary; ExifIFD is a valid fallback.
        for field, (tag, tol) in CAMERA_TAGS.items():
            result = scalar_resolution(rec, tag, tol)
            row[field] = result["value"]
            row[f"{field}_source"] = result["source"]
            row[f"{field}_status"] = result["status"]
            row[f"{field}_IFD0_value"] = result["IFD0_value"]
            row[f"{field}_ExifIFD_value"] = result["ExifIFD_value"]
            row[f"{field}_IFD0_tag_present"] = result["IFD0_tag_present"]
            row[f"{field}_ExifIFD_tag_present"] = result["ExifIFD_tag_present"]
            row[f"{field}_missing_indicator"] = 1 if result["value"] is None else 0
            status_counts[field][result["status"]] += 1
            if result["group_conflict"]:
                conflicts.append({
                    "scene_id": scene_id, "frame_index": frame_index, "frame_id": frame_id,
                    "field": field, "conflict_type": "IFD0_vs_ExifIFD_disagreement",
                    "IFD0_value": result["IFD0_value"], "ExifIFD_value": result["ExifIFD_value"],
                    "canonical_value": result["value"], "canonical_source": result["source"],
                    "resolution_rule": "IFD0 preferred when both are valid; conflict retained for review",
                })
            elif result["status"] == "present_but_zero_or_invalid":
                conflicts.append({
                    "scene_id": scene_id, "frame_index": frame_index, "frame_id": frame_id,
                    "field": field, "conflict_type": "present_but_zero_or_invalid",
                    "IFD0_value": result["IFD0_value"], "ExifIFD_value": result["ExifIFD_value"],
                    "canonical_value": None, "canonical_source": "",
                    "resolution_rule": "Preserve source values; mark unavailable for positive-valued camera feature",
                })

        # DNG metadata fields: retain both parsed feature values and exact raw ExifTool record.
        for field, tag_key in RAW_FEATURE_TAGS.items():
            row[field] = rec.get(tag_key)
            row[f"{field}_tag_present"] = tag_key in rec

        # Parsed, typed vectors used later by preprocessing/alignment.
        for field in ("dng_cfa_pattern", "cfa_repeat_pattern_dim", "cfa_plane_color",
                      "black_level_repeat_dim", "black_level", "as_shot_neutral",
                      "color_matrix1", "color_matrix2", "camera_calibration1",
                      "camera_calibration2", "analog_balance"):
            row[f"{field}_values"] = parse_number_vector(row.get(field))

        # NoiseProfile: 6 coefficients are expected for the RGB planes (shot/read pairs).
        noise_raw = rec.get("IFD0:NoiseProfile")
        noise_values = parse_number_vector(noise_raw)
        row["noise_profile_raw"] = noise_raw
        row["noise_profile_values"] = noise_values
        row["noise_profile_count"] = len(noise_values)
        if noise_raw is None:
            row["noise_profile_status"] = "absent"
            row["noise_profile_missing_indicator"] = 1
            noise_profile_absent += 1
        elif len(noise_values) == 6 and all(math.isfinite(v) and v >= 0 for v in noise_values):
            row["noise_profile_status"] = "valid_six_coefficients"
            row["noise_profile_missing_indicator"] = 0
            row["noise_shot_mean"] = statistics.mean(noise_values[0::2])
            row["noise_read_mean"] = statistics.mean(noise_values[1::2])
            row["log10_noise_shot_mean"] = math.log10(row["noise_shot_mean"]) if row["noise_shot_mean"] > 0 else None
            row["log1p_noise_read_mean"] = math.log1p(row["noise_read_mean"])
            noise_profile_valid += 1
            noise_profile_lengths[6] += 1
        else:
            row["noise_profile_status"] = "present_but_unparsed_or_unexpected_length"
            row["noise_profile_missing_indicator"] = 0
            row["noise_shot_mean"] = None
            row["noise_read_mean"] = None
            row["log10_noise_shot_mean"] = None
            row["log1p_noise_read_mean"] = None
            noise_profile_invalid += 1
            noise_profile_lengths[len(noise_values)] += 1
            conflicts.append({
                "scene_id": scene_id, "frame_index": frame_index, "frame_id": frame_id,
                "field": "NoiseProfile", "conflict_type": "present_but_unparsed_or_unexpected_length",
                "IFD0_value": noise_raw, "ExifIFD_value": None,
                "canonical_value": json.dumps(noise_values), "canonical_source": "IFD0:NoiseProfile",
                "resolution_rule": "Preserve raw coefficients; do not impute or discard",
            })

        # Optional run_002 sidecar: ONLY supplemental fields and independent cross-checks.
        side = run2.get((scene_id, str(frame_index)))
        if side is not None:
            sidecar_matches += 1
            row["run002_sidecar_present"] = True
            for col in SIDECAR_COLUMNS:
                row[f"run002_{col}"] = side.get(col, "")
            # Preserve the old extractor's values as cross-checks; never overwrite ExifTool canonical values.
            for field, side_col in (("exposure_time_s", "exposure_time_s"),
                                    ("iso_speed", "iso_speed"),
                                    ("aperture_f_number", "aperture_f_number"),
                                    ("focal_length_mm", "focal_length_mm")):
                old_v = as_float(side.get(side_col))
                new_v = as_float(row.get(field))
                row[f"run002_{field}_crosscheck"] = old_v
                if old_v is not None and new_v is not None:
                    # A tolerant relative comparison; ISO integer differences are also caught.
                    if not math.isclose(old_v, new_v, rel_tol=1e-3, abs_tol=1e-8):
                        conflicts.append({
                            "scene_id": scene_id, "frame_index": frame_index, "frame_id": frame_id,
                            "field": field, "conflict_type": "run002_vs_exiftool_disagreement",
                            "IFD0_value": new_v, "ExifIFD_value": None,
                            "canonical_value": new_v, "canonical_source": "ExifTool group resolution",
                            "resolution_rule": f"run_002 value {old_v} retained as cross-check only; ExifTool value not overwritten",
                        })
        else:
            row["run002_sidecar_present"] = False
            for col in SIDECAR_COLUMNS:
                row[f"run002_{col}"] = ""

        # Existing split/reference manifest: diagnostics and training partition only.
        split_row = split.get(scene_id)
        if split_row is not None:
            split_matches += 1
            for col in SPLIT_COLUMNS:
                row[f"manifest_{col}"] = split_row.get(col, "")
        else:
            for col in SPLIT_COLUMNS:
                row[f"manifest_{col}"] = ""

        # Frame order is explicit and deterministic; no reference assumption is made here.
        row["frame_position"] = None
        json_record = {
            "metadata": json_safe(row),
            "exiftool_original_record": json_safe(rec),
            "run002_supplemental_record": json_safe(side) if side is not None else None,
            "scene_split_record": json_safe(split_row) if split_row is not None else None,
        }
        canonical_rows.append(row)
        jsonl_records.append(json_record)

    # Compute relative position only within each burst after all records are known.
    by_scene: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for row in canonical_rows:
        by_scene[row["scene_id"]].append(row)
    for scene_id, rows in by_scene.items():
        rows.sort(key=lambda x: x["frame_index"])
        n = len(rows)
        for row in rows:
            row["frame_position"] = row["frame_index"] / max(n - 1, 1)
    # Re-sync nested metadata after frame_position is assigned.
    by_key = {(r["scene_id"], r["frame_index"]): r for r in canonical_rows}
    for jr in jsonl_records:
        m = jr["metadata"]
        key = (m["scene_id"], m["frame_index"])
        m["frame_position"] = by_key[key]["frame_position"]

    # Frame-level catalogue: all source groups and tags, including System/XMP/Composite,
    # so downstream code can explicitly exclude non-sensor/editorial fields.
    catalogue_rows = []
    for (group, tag), count in sorted(group_tag_counts.items()):
        catalogue_rows.append({
            "group": group, "tag": tag, "records_present": count,
            "records_absent": len(inventory) - count,
            "distinct_serialized_values": len(tag_values[(group, tag)]),
            "usage_class": (
                "filesystem_or_tool_diagnostic" if group in {"System", "File", "ExifTool"}
                else "computed_composite" if group == "Composite"
                else "editing_or_xmp_metadata" if group.startswith("XMP")
                else "source_metadata_requires_feature_review"
            ),
        })

    # Sort outputs for stable reproducibility.
    canonical_rows.sort(key=lambda r: (r["scene_id"], r["frame_index"]))
    conflicts.sort(key=lambda r: (r["scene_id"], r["frame_index"], r["field"], r["conflict_type"]))

    # Explicit CSV columns; vector/raw structured fields are JSON-encoded strings.
    preferred_cols = [
        "scene_id", "frame_index", "frame_id", "raw_filename", "source_file", "exiftool_version",
        *[x for field in CAMERA_TAGS for x in (
            field, f"{field}_source", f"{field}_status", f"{field}_IFD0_value",
            f"{field}_ExifIFD_value", f"{field}_IFD0_tag_present",
            f"{field}_ExifIFD_tag_present", f"{field}_missing_indicator")],
        *RAW_FEATURE_TAGS.keys(), *[f"{k}_values" for k in (
            "dng_cfa_pattern", "cfa_repeat_pattern_dim", "cfa_plane_color", "black_level_repeat_dim",
            "black_level", "as_shot_neutral", "color_matrix1", "color_matrix2",
            "camera_calibration1", "camera_calibration2", "analog_balance")],
        "noise_profile_raw", "noise_profile_values", "noise_profile_count", "noise_profile_status",
        "noise_profile_missing_indicator", "noise_shot_mean", "noise_read_mean",
        "log10_noise_shot_mean", "log1p_noise_read_mean", "frame_position",
        "run002_sidecar_present", *[f"run002_{x}" for x in SIDECAR_COLUMNS],
        *[f"run002_{f}_crosscheck" for f in CAMERA_TAGS], *[f"manifest_{x}" for x in SPLIT_COLUMNS],
    ]
    all_cols = []
    for c in preferred_cols:
        if c not in all_cols:
            all_cols.append(c)
    # Include any newly added metadata fields to avoid dropping them accidentally.
    for r in canonical_rows:
        for c in r:
            if c not in all_cols:
                all_cols.append(c)

    write_csv(out_dir / "canonical_frame_metadata_v1.csv", canonical_rows, all_cols)
    write_csv(out_dir / "metadata_conflicts_v1.csv", conflicts,
              ["scene_id", "frame_index", "frame_id", "field", "conflict_type",
               "IFD0_value", "ExifIFD_value", "canonical_value", "canonical_source", "resolution_rule"])
    write_csv(out_dir / "metadata_tag_catalogue_v1.csv", catalogue_rows,
              ["group", "tag", "records_present", "records_absent", "distinct_serialized_values", "usage_class"])
    with (out_dir / "canonical_frame_metadata_v1.jsonl").open("w", encoding="utf-8") as f:
        for jr in jsonl_records:
            f.write(json.dumps(jr, ensure_ascii=False, allow_nan=False) + "\n")

    camera_summary = {
        field: {"statuses": dict(counts), "valid_positive": sum(n for k, n in counts.items() if k.startswith("valid_")),
                "invalid_or_zero": counts.get("present_but_zero_or_invalid", 0),
                "absent": counts.get("absent_from_exiftool_inventory", 0)}
        for field, counts in status_counts.items()
    }
    report = {
        "pipeline": "metadata_adaptive_pipeline_v1",
        "processor_version": "1.0.0",
        "inventory_path": str(inventory_path),
        "run002_sidecar_path": args.run2_csv,
        "split_manifest_path": args.split_manifest,
        "record_count": len(inventory),
        "unique_frame_count": len(seen_frame_keys),
        "unique_scene_count": len(scene_ids),
        "expected_record_count": args.expected_records,
        "camera_scalar_summary": camera_summary,
        "noise_profile": {
            "valid_six_coefficient_frames": noise_profile_valid,
            "absent_frames": noise_profile_absent,
            "present_but_invalid_frames": noise_profile_invalid,
            "coefficient_length_counts": dict(noise_profile_lengths),
            "coefficient_interpretation": "alternating shot/read coefficients; original vector preserved",
        },
        "run002_sidecar": {"records_in_file": len(run2), "matched_frames": sidecar_matches,
                           "unmatched_inventory_frames": len(inventory) - sidecar_matches},
        "scene_split_manifest": {"scenes_in_file": len(split), "matched_scenes": split_matches,
                                  "unmatched_scenes": len(scene_ids) - split_matches},
        "distinct_group_tag_pairs": len(group_tag_counts),
        "distinct_tag_names": len(tag_counts),
        "group_counts": dict(Counter({g: sum(n for (gg, _), n in group_tag_counts.items() if gg == g)
                                       for g in sorted({g for g, _ in group_tag_counts})})),
        "conflict_rows": len(conflicts),
        "camera_scalar_resolution_policy": "Prefer positive IFD0 value; fallback to positive ExifIFD when IFD0 is absent/invalid; preserve both source values and flag disagreement; zero is invalid for exposure/FNumber/ISO/focal length, not treated as absence.",
        "feature_policy": "No normalization and no final neural-network vector generated. Run_002 is supplemental only for lens-map/rgb2rgb/canonical-CFA and independent RAWpy cross-checks.",
        "outputs": [
            "canonical_frame_metadata_v1.csv", "canonical_frame_metadata_v1.jsonl",
            "metadata_conflicts_v1.csv", "metadata_tag_catalogue_v1.csv",
            "metadata_processing_report_v1.json",
        ],
    }
    with (out_dir / "metadata_processing_report_v1.json").open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False, allow_nan=False)

    print("\nMETADATA PROCESSING COMPLETE")
    print(f"Records: {len(inventory)} | Scenes: {len(scene_ids)} | Unique frames: {len(seen_frame_keys)}")
    print("Camera metadata status:")
    for field, summary in camera_summary.items():
        print(f"  {field}: valid={summary['valid_positive']}, zero/invalid={summary['invalid_or_zero']}, absent={summary['absent']}")
    print(f"NoiseProfile: valid={noise_profile_valid}, absent={noise_profile_absent}, invalid={noise_profile_invalid}")
    print(f"run_002 matches: {sidecar_matches}/{len(inventory)}")
    print(f"split manifest scene matches: {split_matches}/{len(scene_ids)}")
    print(f"Conflict rows: {len(conflicts)}")
    print(f"Outputs: {out_dir.resolve()}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise
