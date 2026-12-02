#!/usr/bin/env python3
"""Metadata extraction for the independent metadata-adaptive HDR+ pipeline.

Read-only with respect to the source dataset. Writes fresh reports under the
requested output directory. Requires: numpy, tifffile, rawpy.

The generated numeric vectors are CANDIDATE features, not the final model input.
Do not standardise them until the training split is applied and distributions
have been inspected.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import math
import re
import sys
import traceback
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import rawpy
import tifffile

EXPECTED_SCENES = 153
EXPECTED_FRAMES = 1355
EXPECTED_LENS_MAPS = 1355
EXPECTED_CFA_COUNTS = {
    "2,3,1,0": 819,
    "0,1,3,2": 536,
}
EXPECTED_DNG_VERSION_COUNTS = {
    "1.4.0.0": 1213,
    "1.3.0.0": 142,
}

PAYLOAD_RE = re.compile(r"^payload_N(\d+)\.dng$", re.IGNORECASE)
LENS_RE = re.compile(r"^lens_shading_map_N(\d+)\.tiff$", re.IGNORECASE)

# TIFF/DNG tags used by the audit and this extractor.
TAG_IDS = {
    "DNGVersion": 50706,
    "DNGBackwardVersion": 50707,
    "UniqueCameraModel": 50708,
    "CFARepeatPatternDim": 33421,
    "CFAPattern": 33422,
    "ExposureTime": 33434,
    "FNumber": 33437,
    "ISOSpeedRatings": 34855,
    "DateTimeOriginal": 36867,
    "FocalLength": 37386,
    "BlackLevel": 50714,
    "WhiteLevel": 50717,
    "DefaultCropOrigin": 50719,
    "DefaultCropSize": 50720,
    "ColorMatrix1": 50721,
    "ColorMatrix2": 50722,
    "AsShotNeutral": 50728,
    "CalibrationIlluminant1": 50778,
    "CalibrationIlluminant2": 50779,
    "NoiseProfile": 51041,
    "ActiveArea": 50829,
    "Make": 271,
    "Model": 272,
    "Orientation": 274,
}


def jsonable(value: Any) -> Any:
    """Convert common TIFF/numpy values into JSON-safe Python values."""
    if value is None:
        return None
    if isinstance(value, (str, bool, int, float)):
        if isinstance(value, float) and not math.isfinite(value):
            return None
        return value
    if isinstance(value, bytes):
        try:
            return value.decode("utf-8", errors="replace").rstrip("\x00")
        except Exception:
            return repr(value)
    if isinstance(value, np.generic):
        return jsonable(value.item())
    if isinstance(value, np.ndarray):
        return [jsonable(x) for x in value.tolist()]
    if isinstance(value, (list, tuple)):
        return [jsonable(x) for x in value]
    if hasattr(value, "numerator") and hasattr(value, "denominator"):
        den = float(value.denominator)
        return float(value.numerator) / den if den else None
    try:
        return str(value)
    except Exception:
        return repr(value)


def scalar_number(value: Any) -> float | None:
    """Convert a TIFF scalar (including a rational numerator/denominator pair)."""
    if value is None:
        return None
    if hasattr(value, "numerator") and hasattr(value, "denominator"):
        den = float(value.denominator)
        return float(value.numerator) / den if den else None
    if isinstance(value, (tuple, list)) and len(value) == 2:
        if all(isinstance(x, (int, float, np.number)) for x in value):
            den = float(value[1])
            return float(value[0]) / den if den else None
    try:
        out = float(value)
        return out if math.isfinite(out) else None
    except (TypeError, ValueError, OverflowError):
        return None


def flatten_numbers(value: Any) -> list[float]:
    """Flatten numeric/rational arrays while preserving each rational value."""
    if value is None:
        return []
    if isinstance(value, bytes):
        return [float(x) for x in value]
    if hasattr(value, "numerator") and hasattr(value, "denominator"):
        x = scalar_number(value)
        return [] if x is None else [x]
    if isinstance(value, np.ndarray):
        value = value.tolist()
    if isinstance(value, (list, tuple)):
        if len(value) == 2 and all(isinstance(x, (int, float, np.number)) for x in value):
            x = scalar_number(value)
            return [] if x is None else [x]
        out: list[float] = []
        for item in value:
            out.extend(flatten_numbers(item))
        return out
    x = scalar_number(value)
    return [] if x is None else [x]


def get_tag(page: tifffile.TiffPage, name: str) -> Any:
    tag = page.tags.get(name)
    if tag is None:
        tag = page.tags.get(TAG_IDS[name])
    return None if tag is None else tag.value


def tag_text(value: Any) -> str | None:
    if value is None:
        return None
    out = jsonable(value)
    if isinstance(out, list):
        out = " ".join(str(x) for x in out)
    text = str(out).strip().strip("\x00")
    return text or None


def positive_or_none(value: Any) -> float | None:
    x = scalar_number(value)
    return x if x is not None and x > 0 else None


def first_positive(values: list[float]) -> float | None:
    for value in values:
        if value > 0 and math.isfinite(value):
            return float(value)
    return None


def flatten_integers(value: Any) -> list[int]:
    """Flatten integer-valued tags without treating two integers as a rational."""
    if value is None:
        return []
    if isinstance(value, bytes):
        return [int(x) for x in value]
    if isinstance(value, np.ndarray):
        value = value.tolist()
    if isinstance(value, (list, tuple)):
        out: list[int] = []
        for item in value:
            out.extend(flatten_integers(item))
        return out
    try:
        number = float(value)
        if math.isfinite(number) and abs(number - round(number)) < 1e-9:
            return [int(round(number))]
    except (TypeError, ValueError, OverflowError):
        pass
    return []


def vector3(values: list[float] | None) -> list[float | None]:
    values = values or []
    return [float(values[i]) if i < len(values) else None for i in range(3)]


def vector4(values: list[float] | None) -> list[float | None]:
    values = values or []
    return [float(values[i]) if i < len(values) else None for i in range(4)]


def parse_dng_version(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, bytes):
        return ".".join(str(int(x)) for x in value)
    vals = flatten_numbers(value)
    if len(vals) >= 4:
        return ".".join(str(int(x)) for x in vals[:4])
    raw = jsonable(value)
    if isinstance(raw, list):
        try:
            return ".".join(str(int(x)) for x in raw)
        except Exception:
            return str(raw)
    return str(raw)


def parse_reference_index(path: Path) -> int | None:
    if not path.exists():
        return None
    text = path.read_text(encoding="utf-8", errors="replace")
    match = re.search(r"-?\d+", text)
    return int(match.group(0)) if match else None


def safe_log10(value: float | None) -> float | None:
    if value is None or value <= 0 or not math.isfinite(value):
        return None
    return math.log10(value)


def lens_map_features(path: Path | None) -> dict[str, Any]:
    result: dict[str, Any] = {
        "lens_map_present": bool(path and path.exists()),
        "lens_map_shape": None,
        "lens_map_dtype": None,
        "lens_map_min": None,
        "lens_map_max": None,
        "lens_map_mean": None,
        "lens_map_std": None,
        "lens_map_plane_stats": [],
        "lens_map_error": None,
    }
    if path is None or not path.exists():
        return result
    try:
        arr_original = np.asarray(tifffile.imread(path))
        result["lens_map_dtype"] = str(arr_original.dtype)
        arr = np.asarray(arr_original, dtype=np.float64)
        finite = arr[np.isfinite(arr)]
        result["lens_map_shape"] = list(arr.shape)
        if finite.size:
            result["lens_map_min"] = float(finite.min())
            result["lens_map_max"] = float(finite.max())
            result["lens_map_mean"] = float(finite.mean())
            result["lens_map_std"] = float(finite.std())
        # Dataset audit found 13x17x4 maps. Keep the stored plane order; do not
        # assume these planes are semantic R/G1/G2/B until separately verified.
        if arr.ndim == 3 and arr.shape[-1] == 4:
            planes = [arr[..., i] for i in range(4)]
        elif arr.ndim == 3 and arr.shape[0] == 4:
            planes = [arr[i, ...] for i in range(4)]
        else:
            planes = []
        for plane in planes:
            p = plane[np.isfinite(plane)]
            result["lens_map_plane_stats"].append({
                "min": float(p.min()) if p.size else None,
                "max": float(p.max()) if p.size else None,
                "mean": float(p.mean()) if p.size else None,
                "std": float(p.std()) if p.size else None,
            })
    except Exception as exc:
        result["lens_map_error"] = repr(exc)
    return result


def rawpy_fallback(path: Path) -> tuple[dict[str, Any], str | None]:
    fallback = {
        "iso_speed": None,
        "shutter_speed_s": None,
        "aperture": None,
        "focal_length_mm": None,
        "timestamp": None,
        "shot_order": None,
    }
    try:
        with rawpy.imread(str(path)) as raw:
            other = raw.other
            rawpy_attribute_names = {
                "iso_speed": "iso_speed",
                "shutter_speed_s": "shutter_speed",
                "aperture": "aperture",
                "focal_length_mm": "focal_length",
                "timestamp": "timestamp",
                "shot_order": "shot_order",
            }
            for output_key, attribute_name in rawpy_attribute_names.items():
                try:
                    fallback[output_key] = jsonable(getattr(other, attribute_name, None))
                except Exception:
                    fallback[output_key] = None
        # Treat zero placeholders as missing.
        for key in ("iso_speed", "shutter_speed_s", "aperture", "focal_length_mm"):
            n = scalar_number(fallback[key])
            fallback[key] = n if n is not None and n > 0 else None
        return fallback, None
    except Exception as exc:
        return fallback, repr(exc)


def extract_frame(scene_id: str, frame_index: int, dng_path: Path,
                  lens_path: Path | None, scene_rgb_matrix: list[float] | None,
                  burst_count: int) -> dict[str, Any]:
    with tifffile.TiffFile(dng_path) as tif:
        if not tif.pages:
            raise RuntimeError("DNG contains no TIFF pages")
        page = tif.pages[0]

        tag_values = {name: get_tag(page, name) for name in TAG_IDS}
        shape = list(page.shape) if page.shape is not None else None
        width = int(page.imagewidth) if page.imagewidth else None
        height = int(page.imagelength) if page.imagelength else None

    rawpy_meta, rawpy_error = rawpy_fallback(dng_path)

    # Primary acquisition values come from DNG/EXIF tags; rawpy is a fallback.
    exposure_vals = flatten_numbers(tag_values["ExposureTime"])
    exposure = first_positive(exposure_vals)
    exposure_source = "tiff_tag" if exposure is not None else None
    if exposure is None:
        exposure = positive_or_none(rawpy_meta["shutter_speed_s"])
        exposure_source = "rawpy_fallback" if exposure is not None else None

    iso_vals = flatten_numbers(tag_values["ISOSpeedRatings"])
    iso = first_positive(iso_vals)
    iso_source = "tiff_tag" if iso is not None else None
    if iso is None:
        iso = positive_or_none(rawpy_meta["iso_speed"])
        iso_source = "rawpy_fallback" if iso is not None else None

    aperture = first_positive(flatten_numbers(tag_values["FNumber"]))
    aperture_source = "tiff_tag" if aperture is not None else None
    if aperture is None:
        aperture = positive_or_none(rawpy_meta["aperture"])
        aperture_source = "rawpy_fallback" if aperture is not None else None

    focal = first_positive(flatten_numbers(tag_values["FocalLength"]))
    focal_source = "tiff_tag" if focal is not None else None
    if focal is None:
        focal = positive_or_none(rawpy_meta["focal_length_mm"])
        focal_source = "rawpy_fallback" if focal is not None else None

    black = flatten_numbers(tag_values["BlackLevel"])
    white_vals = flatten_numbers(tag_values["WhiteLevel"])
    white = first_positive(white_vals)
    as_shot_neutral = flatten_numbers(tag_values["AsShotNeutral"])
    noise_profile = flatten_numbers(tag_values["NoiseProfile"])
    color_matrix1 = flatten_numbers(tag_values["ColorMatrix1"])
    color_matrix2 = flatten_numbers(tag_values["ColorMatrix2"])
    cfa_pattern_int = flatten_integers(tag_values["CFAPattern"])
    cfa_key = ",".join(str(x) for x in cfa_pattern_int) if cfa_pattern_int else None
    dng_version = parse_dng_version(tag_values["DNGVersion"])
    dng_backward_version = parse_dng_version(tag_values["DNGBackwardVersion"])

    # DNG NoiseProfile stores alternating shot/read coefficients per plane.
    # Preserve the complete vector and derive means only when it is well-formed.
    noise_shot_mean = None
    noise_read_mean = None
    noise_profile_parse_status = "missing"
    if noise_profile:
        if len(noise_profile) >= 2 and len(noise_profile) % 2 == 0:
            shot_values = noise_profile[0::2]
            read_values = noise_profile[1::2]
            noise_shot_mean = float(np.mean(shot_values))
            noise_read_mean = float(np.mean(read_values))
            noise_profile_parse_status = "even_pairs"
        else:
            noise_profile_parse_status = "unexpected_length"

    lens = lens_map_features(lens_path)
    plane_stats = lens["lens_map_plane_stats"]

    black_norm = [
        (float(black[i]) / white) if i < len(black) and white and white > 0 else None
        for i in range(4)
    ]
    neutral4 = vector3(as_shot_neutral)
    rgb_matrix = vector9(scene_rgb_matrix)

    features: dict[str, float | None] = {
        "log10_exposure_time_s": safe_log10(exposure),
        "log10_iso": safe_log10(iso),
        "aperture_f_number": float(aperture) if aperture is not None else None,
        "log10_focal_length_mm": safe_log10(focal),
        "as_shot_neutral_0": neutral4[0],
        "as_shot_neutral_1": neutral4[1],
        "as_shot_neutral_2": neutral4[2],
        "black_level_norm_slot0": black_norm[0],
        "black_level_norm_slot1": black_norm[1],
        "black_level_norm_slot2": black_norm[2],
        "black_level_norm_slot3": black_norm[3],
        "log10_noise_shot_mean": safe_log10(noise_shot_mean),
        "log10_noise_read_mean": safe_log10(noise_read_mean),
    }
    for i in range(4):
        stats = plane_stats[i] if i < len(plane_stats) else {}
        features[f"lens_map_plane{i}_mean"] = stats.get("mean")
        features[f"lens_map_plane{i}_std"] = stats.get("std")
    for i in range(9):
        features[f"rgb2rgb_{i}"] = rgb_matrix[i]
    features["cfa_2310"] = 1.0 if cfa_key == "2,3,1,0" else (0.0 if cfa_key else None)
    features["cfa_0132"] = 1.0 if cfa_key == "0,1,3,2" else (0.0 if cfa_key else None)
    features["frame_position"] = (frame_index / (burst_count - 1)) if burst_count > 1 else 0.0

    feature_missing = {key: value is None for key, value in features.items()}

    timestamp = tag_text(tag_values["DateTimeOriginal"])
    if not timestamp or timestamp.startswith("1970:01:01"):
        timestamp = tag_text(rawpy_meta.get("timestamp"))

    record = {
        "scene_id": scene_id,
        "frame_index": frame_index,
        "frame_id": f"{scene_id}_N{frame_index:03d}",
        "raw_filename": dng_path.name,
        "raw_path_relative": str(dng_path),
        "lens_map_filename": lens_path.name if lens_path and lens_path.exists() else None,
        "raw_dimensions_page": {"height": height, "width": width, "shape": shape},
        "camera_make": tag_text(tag_values["Make"]),
        "camera_model": tag_text(tag_values["Model"]),
        "unique_camera_model": tag_text(tag_values["UniqueCameraModel"]),
        "dng_version": dng_version,
        "dng_backward_version": dng_backward_version,
        "cfa_repeat_pattern_dim": jsonable(tag_values["CFARepeatPatternDim"]),
        "cfa_pattern_stored": cfa_pattern_int,
        "cfa_pattern_key": cfa_key,
        "exposure_time_s": exposure,
        "exposure_time_source": exposure_source,
        "iso_speed": iso,
        "iso_source": iso_source,
        "aperture_f_number": aperture,
        "aperture_source": aperture_source,
        "focal_length_mm": focal,
        "focal_length_source": focal_source,
        "timestamp": timestamp,
        "rawpy_shot_order": rawpy_meta.get("shot_order"),
        "black_level_stored": black,
        "white_level_stored": jsonable(tag_values["WhiteLevel"]),
        "white_level_scalar": white,
        "as_shot_neutral": as_shot_neutral,
        "noise_profile": noise_profile,
        "noise_profile_count": len(noise_profile),
        "noise_profile_parse_status": noise_profile_parse_status,
        "noise_shot_mean": noise_shot_mean,
        "noise_read_mean": noise_read_mean,
        "color_matrix1": color_matrix1,
        "color_matrix2": color_matrix2,
        "calibration_illuminant1": jsonable(tag_values["CalibrationIlluminant1"]),
        "calibration_illuminant2": jsonable(tag_values["CalibrationIlluminant2"]),
        "active_area": jsonable(tag_values["ActiveArea"]),
        "default_crop_origin": jsonable(tag_values["DefaultCropOrigin"]),
        "default_crop_size": jsonable(tag_values["DefaultCropSize"]),
        "orientation": jsonable(tag_values["Orientation"]),
        "lens_shading": lens,
        "rawpy_fallback": rawpy_meta,
        "rawpy_error": rawpy_error,
        "metadata_features_raw": features,
        "metadata_feature_missing_mask": feature_missing,
    }
    return record


def vector9(values: list[float] | None) -> list[float | None]:
    values = values or []
    return [float(values[i]) if i < len(values) else None for i in range(9)]


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: csv_value(row.get(k)) for k in fieldnames})


def csv_value(value: Any) -> Any:
    if value is None:
        return ""
    if isinstance(value, (dict, list, tuple)):
        return json.dumps(jsonable(value), ensure_ascii=False)
    return value


def write_json(path: Path, data: Any) -> None:
    path.write_text(json.dumps(jsonable(data), indent=2, ensure_ascii=False), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Extract RAW burst metadata and candidate vectors.")
    parser.add_argument("--dataset-root", required=True, type=Path,
                        help="Dataset root containing bursts/ and results_20171023/.")
    parser.add_argument("--output-dir", required=True, type=Path,
                        help="Fresh output directory for this extraction run.")
    args = parser.parse_args()

    dataset_root = args.dataset_root.expanduser().resolve()
    bursts_root = dataset_root / "bursts"
    results_root = dataset_root / "results_20171023"
    output_dir = args.output_dir.expanduser().resolve()

    if not bursts_root.is_dir():
        print(f"ERROR: bursts folder not found: {bursts_root}", file=sys.stderr)
        return 2
    if not results_root.is_dir():
        print(f"ERROR: results_20171023 folder not found: {results_root}", file=sys.stderr)
        return 2

    output_dir.mkdir(parents=True, exist_ok=True)
    expected_outputs = [
        "frame_metadata.jsonl", "frame_metadata.csv", "metadata_vector_candidates.jsonl",
        "metadata_vector_candidates.csv", "scene_metadata.json", "metadata_feature_schema.json",
        "validation_report.json", "extraction_errors.csv", "run_config.json",
    ]
    existing = [name for name in expected_outputs if (output_dir / name).exists()]
    if existing:
        print("ERROR: refusing to overwrite existing output files:", ", ".join(existing), file=sys.stderr)
        print("Choose a fresh output directory or move the previous run aside.", file=sys.stderr)
        return 3

    scene_dirs = sorted(p for p in bursts_root.iterdir() if p.is_dir())
    frame_records: list[dict[str, Any]] = []
    scene_records: dict[str, dict[str, Any]] = {}
    errors: list[dict[str, Any]] = []
    scene_frame_counts: dict[str, int] = {}
    cfa_counts: Counter[str] = Counter()
    dng_counts: Counter[str] = Counter()
    noise_profile_frames = 0
    rawpy_error_count = 0
    lens_map_count = 0
    missing_lens_map_count = 0
    frame_index_gaps: list[dict[str, Any]] = []
    lens_map_id_anomalies: list[dict[str, Any]] = []
    duplicate_ids: list[str] = []
    seen_ids: set[str] = set()

    print(f"Dataset: {dataset_root}")
    print(f"Scenes discovered: {len(scene_dirs)}")

    for scene_no, scene_dir in enumerate(scene_dirs, start=1):
        scene_id = scene_dir.name
        dngs: list[tuple[int, Path]] = []
        lens_by_index: dict[int, Path] = {}
        for path in scene_dir.iterdir():
            if path.is_file():
                m = PAYLOAD_RE.match(path.name)
                if m:
                    dngs.append((int(m.group(1)), path))
                lm = LENS_RE.match(path.name)
                if lm:
                    lens_by_index[int(lm.group(1))] = path
        dngs.sort(key=lambda x: x[0])
        indices = [idx for idx, _ in dngs]
        scene_frame_counts[scene_id] = len(dngs)
        expected_indices = list(range(len(indices)))
        if indices != expected_indices:
            frame_index_gaps.append({"scene_id": scene_id, "indices": indices, "expected": expected_indices})
        missing_lens_ids = sorted(set(indices) - set(lens_by_index))
        extra_lens_ids = sorted(set(lens_by_index) - set(indices))
        if missing_lens_ids or extra_lens_ids:
            lens_map_id_anomalies.append({"scene_id": scene_id,
                                          "missing_lens_map_indices": missing_lens_ids,
                                          "extra_lens_map_indices": extra_lens_ids})

        matrix_path = scene_dir / "rgb2rgb.txt"
        rgb_matrix = None
        matrix_error = None
        if matrix_path.exists():
            try:
                mat = np.loadtxt(matrix_path, dtype=np.float64)
                if mat.size == 9:
                    rgb_matrix = mat.reshape(-1).tolist()
                else:
                    matrix_error = f"Expected 9 values, found {mat.size}"
            except Exception as exc:
                matrix_error = repr(exc)
        else:
            matrix_error = "rgb2rgb.txt missing"

        reference_index = parse_reference_index(results_root / scene_id / "reference_frame.txt")
        scene_records[scene_id] = {
            "scene_id": scene_id,
            "burst_frame_count": len(dngs),
            "frame_indices": indices,
            "rgb2rgb_matrix": rgb_matrix,
            "rgb2rgb_error": matrix_error,
            "google_2017_reference_index_diagnostic_only": reference_index,
            "reference_index_is_model_input": False,
            "lens_map_count": len(lens_by_index),
        }

        for frame_index, dng_path in dngs:
            frame_id = f"{scene_id}_N{frame_index:03d}"
            if frame_id in seen_ids:
                duplicate_ids.append(frame_id)
            seen_ids.add(frame_id)
            lens_path = lens_by_index.get(frame_index)
            if lens_path and lens_path.exists():
                lens_map_count += 1
            else:
                missing_lens_map_count += 1
            try:
                record = extract_frame(
                    scene_id=scene_id,
                    frame_index=frame_index,
                    dng_path=dng_path,
                    lens_path=lens_path,
                    scene_rgb_matrix=rgb_matrix,
                    burst_count=len(dngs),
                )
                frame_records.append(record)
                if record["cfa_pattern_key"]:
                    cfa_counts[record["cfa_pattern_key"]] += 1
                if record["dng_version"]:
                    dng_counts[record["dng_version"]] += 1
                if record["noise_profile_count"] > 0:
                    noise_profile_frames += 1
                if record["rawpy_error"]:
                    rawpy_error_count += 1
                    errors.append({"scene_id": scene_id, "frame_index": frame_index,
                                   "file": dng_path.name, "stage": "rawpy_fallback",
                                   "error": record["rawpy_error"]})
                if record["lens_shading"]["lens_map_error"]:
                    errors.append({"scene_id": scene_id, "frame_index": frame_index,
                                   "file": lens_path.name if lens_path else "",
                                   "stage": "lens_map_read", "error": record["lens_shading"]["lens_map_error"]})
            except Exception as exc:
                errors.append({"scene_id": scene_id, "frame_index": frame_index,
                               "file": dng_path.name, "stage": "dng_metadata_extract",
                               "error": repr(exc)})
        print(f"[{scene_no:03d}/{len(scene_dirs):03d}] {scene_id}: {len(dngs)} frames")

    # Candidate vector fields remain raw/unstandardised. Missing numeric values
    # are blank/null with a parallel missingness mask; they are never replaced by 0.
    feature_names = list(frame_records[0]["metadata_features_raw"].keys()) if frame_records else []
    frame_rows = []
    vector_rows = []
    for record in frame_records:
        flat = {
            "scene_id": record["scene_id"],
            "frame_index": record["frame_index"],
            "frame_id": record["frame_id"],
            "raw_filename": record["raw_filename"],
            "camera_make": record["camera_make"],
            "camera_model": record["camera_model"],
            "unique_camera_model": record["unique_camera_model"],
            "exposure_time_s": record["exposure_time_s"],
            "iso_speed": record["iso_speed"],
            "aperture_f_number": record["aperture_f_number"],
            "focal_length_mm": record["focal_length_mm"],
            "timestamp": record["timestamp"],
            "dng_version": record["dng_version"],
            "cfa_pattern_key": record["cfa_pattern_key"],
            "white_level_scalar": record["white_level_scalar"],
            "noise_profile_count": record["noise_profile_count"],
            "lens_map_present": record["lens_shading"]["lens_map_present"],
        }
        flat.update(record["metadata_features_raw"])
        for name, is_missing in record["metadata_feature_missing_mask"].items():
            flat[f"missing__{name}"] = int(is_missing)
        frame_rows.append(flat)
        vector_rows.append({
            "scene_id": record["scene_id"],
            "frame_index": record["frame_index"],
            "frame_id": record["frame_id"],
            "feature_order": feature_names,
            "values": [record["metadata_features_raw"].get(k) for k in feature_names],
            "missing_mask": [bool(record["metadata_feature_missing_mask"].get(k, True)) for k in feature_names],
            "feature_names": feature_names,
            "status": "candidate_unstandardised",
        })

    # Missingness and range report.
    missing_counts = {}
    for feature in feature_names:
        missing_counts[feature] = sum(
            1 for r in frame_records if r["metadata_features_raw"].get(feature) is None
        )

    white_values = [r["white_level_scalar"] for r in frame_records if r["white_level_scalar"] is not None]
    asn_missing = sum(1 for r in frame_records if not r["as_shot_neutral"])
    color1_missing = sum(1 for r in frame_records if not r["color_matrix1"])
    color2_missing = sum(1 for r in frame_records if not r["color_matrix2"])
    valid_references = 0
    invalid_references = []
    for scene_id, scene in scene_records.items():
        ref = scene["google_2017_reference_index_diagnostic_only"]
        count = scene["burst_frame_count"]
        if ref is not None and 0 <= ref < count:
            valid_references += 1
        else:
            invalid_references.append({"scene_id": scene_id, "reference_index": ref, "burst_count": count})

    checks = {
        "scene_count_matches_audit_153": {"passed": len(scene_dirs) == EXPECTED_SCENES, "observed": len(scene_dirs), "expected": EXPECTED_SCENES},
        "raw_frame_count_matches_audit_1355": {"passed": len(frame_records) == EXPECTED_FRAMES, "observed": len(frame_records), "expected": EXPECTED_FRAMES},
        "lens_map_count_matches_audit_1355": {"passed": lens_map_count == EXPECTED_LENS_MAPS and missing_lens_map_count == 0, "observed_present": lens_map_count, "observed_missing": missing_lens_map_count, "expected_present": EXPECTED_LENS_MAPS},
        "no_duplicate_frame_ids": {"passed": not duplicate_ids, "duplicates": duplicate_ids[:20]},
        "contiguous_frame_indices_per_scene": {"passed": not frame_index_gaps, "problem_scenes": frame_index_gaps[:20]},
        "lens_map_indices_match_raw_frames": {"passed": not lens_map_id_anomalies, "problem_scenes": lens_map_id_anomalies[:20]},
        "reference_indices_valid": {"passed": len(invalid_references) == 0 and valid_references == len(scene_dirs), "valid": valid_references, "invalid": invalid_references[:20]},
        "as_shot_neutral_present_all_frames": {"passed": asn_missing == 0, "missing": asn_missing, "total": len(frame_records)},
        "color_matrix1_present_all_frames": {"passed": color1_missing == 0, "missing": color1_missing, "total": len(frame_records)},
        "color_matrix2_present_all_frames": {"passed": color2_missing == 0, "missing": color2_missing, "total": len(frame_records)},
        "white_level_is_1023_for_all_frames": {"passed": len(white_values) == len(frame_records) and all(abs(x - 1023.0) < 1e-6 for x in white_values), "unique_values": sorted(set(white_values)), "missing": len(frame_records) - len(white_values)},
        "cfa_pattern_counts_match_audit": {"passed": dict(cfa_counts) == EXPECTED_CFA_COUNTS, "observed": dict(cfa_counts), "expected": EXPECTED_CFA_COUNTS},
        "dng_version_counts_match_audit": {"passed": dict(dng_counts) == EXPECTED_DNG_VERSION_COUNTS, "observed": dict(dng_counts), "expected": EXPECTED_DNG_VERSION_COUNTS},
        "noise_profile_presence_matches_audit": {"passed": noise_profile_frames == 469, "observed_present": noise_profile_frames, "expected_present": 469, "note": "NoiseProfile is optional; missing values are not filled with zero."},
        "no_frame_extraction_errors": {"passed": not any(e["stage"] == "dng_metadata_extract" for e in errors), "count": sum(e["stage"] == "dng_metadata_extract" for e in errors)},
        "rawpy_fallback_audit": {"passed": rawpy_error_count == 0, "errors": rawpy_error_count, "note": "DNG/EXIF tags remain primary; rawpy is a fallback for capture metadata."},
    }
    all_passed = all(item["passed"] for item in checks.values())

    # Write outputs only after the scan has completed.
    jsonl_path = output_dir / "frame_metadata.jsonl"
    with jsonl_path.open("w", encoding="utf-8") as f:
        for rec in frame_records:
            f.write(json.dumps(jsonable(rec), ensure_ascii=False) + "\n")

    metadata_fields = [
        "scene_id", "frame_index", "frame_id", "raw_filename", "camera_make", "camera_model",
        "unique_camera_model", "exposure_time_s", "exposure_time_source",
        "iso_speed", "iso_source", "aperture_f_number", "aperture_source", "focal_length_mm", "focal_length_source",
        "timestamp", "dng_version", "cfa_pattern_key", "white_level_scalar", "noise_profile_count",
        "noise_profile_parse_status", "lens_map_present", "lens_map_shape", "lens_map_min", "lens_map_max",
        "lens_map_mean", "lens_map_std", "rawpy_error",
    ]
    metadata_fields += feature_names
    metadata_fields += [f"missing__{name}" for name in feature_names]
    metadata_fields = list(dict.fromkeys(metadata_fields))
    write_csv(output_dir / "frame_metadata.csv", frame_rows, metadata_fields)

    vector_jsonl = output_dir / "metadata_vector_candidates.jsonl"
    with vector_jsonl.open("w", encoding="utf-8") as f:
        for row in vector_rows:
            f.write(json.dumps(jsonable(row), ensure_ascii=False) + "\n")

    vector_fields = ["scene_id", "frame_index", "frame_id"] + feature_names + [f"missing__{name}" for name in feature_names]
    vector_csv_rows = []
    for rec in frame_records:
        row = {"scene_id": rec["scene_id"], "frame_index": rec["frame_index"], "frame_id": rec["frame_id"]}
        row.update(rec["metadata_features_raw"])
        row.update({f"missing__{k}": int(v) for k, v in rec["metadata_feature_missing_mask"].items()})
        vector_csv_rows.append(row)
    write_csv(output_dir / "metadata_vector_candidates.csv", vector_csv_rows, vector_fields)

    schema = {
        "schema_version": "1.0",
        "status": "candidate_only_not_final_model_input",
        "feature_order": feature_names,
        "feature_count": len(feature_names),
        "missing_value_policy": "null/blank plus parallel missing__ indicator; never silently replace missing metadata with zero",
        "normalisation_policy": "not applied; estimate transforms using training scenes only after feature distribution review",
        "cfa_policy": "stored CFA pattern one-hot flags refer to the two audited DNG pattern encodings; verify semantic mapping before network use",
        "lens_shading_policy": "plane statistics preserve stored plane order; do not assume semantic RGB ordering",
        "noise_profile_policy": "full NoiseProfile retained; candidate shot/read means derived from alternating coefficients only for even-length vectors",
        "diagnostic_only_fields_excluded_from_vector": ["google_2017_reference_index_diagnostic_only", "timing.txt", "final.jpg", "merged.dng"],
    }
    write_json(output_dir / "metadata_feature_schema.json", schema)
    write_json(output_dir / "scene_metadata.json", {
        "dataset_root": str(dataset_root),
        "scene_count": len(scene_records),
        "scenes": scene_records,
    })
    write_csv(output_dir / "extraction_errors.csv", errors,
              ["scene_id", "frame_index", "file", "stage", "error"])

    validation = {
        "run_timestamp_local": dt.datetime.now().astimezone().isoformat(timespec="seconds"),
        "dataset_root": str(dataset_root),
        "output_dir": str(output_dir),
        "scene_count": len(scene_dirs),
        "frame_record_count": len(frame_records),
        "lens_maps_present": lens_map_count,
        "lens_maps_missing": missing_lens_map_count,
        "noise_profile_frames_present": noise_profile_frames,
        "rawpy_fallback_errors": rawpy_error_count,
        "cfa_pattern_counts": dict(cfa_counts),
        "dng_version_counts": dict(dng_counts),
        "feature_missing_counts": missing_counts,
        "checks": checks,
        "all_checks_passed": all_passed,
        "warning": "Candidate metadata vectors are not yet approved for training. Review distributions and missingness, then fit transforms on train split only.",
    }
    write_json(output_dir / "validation_report.json", validation)
    write_json(output_dir / "run_config.json", {
        "script": Path(__file__).name,
        "python_version": sys.version,
        "numpy_version": np.__version__,
        "tifffile_version": tifffile.__version__,
        "rawpy_version": getattr(rawpy, "__version__", "unknown"),
        "dataset_root": str(dataset_root),
        "output_dir": str(output_dir),
        "source_data_modified": False,
        "old_pipeline_outputs_modified": False,
    })

    print("\n========== EXTRACTION SUMMARY ==========")
    print(f"Scenes: {len(scene_dirs)}")
    print(f"Frames extracted: {len(frame_records)}")
    print(f"Lens maps present: {lens_map_count}; missing: {missing_lens_map_count}")
    print(f"NoiseProfile present: {noise_profile_frames}")
    print(f"Rawpy fallback errors: {rawpy_error_count}")
    print(f"Candidate vector dimensions: {len(feature_names)}")
    print("\n========== VALIDATION CHECKS ==========")
    for name, item in checks.items():
        print(f"{'PASS' if item['passed'] else 'FAIL'}  {name}")
    print(f"\nALL CHECKS PASSED: {all_passed}")
    print(f"Reports saved to: {output_dir}")
    return 0 if all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
