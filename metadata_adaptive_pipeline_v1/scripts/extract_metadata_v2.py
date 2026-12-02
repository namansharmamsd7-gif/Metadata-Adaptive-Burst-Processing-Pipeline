#!/usr/bin/env python3
"""Metadata extraction v2 for the independent metadata-adaptive HDR+ pipeline.

Read-only with respect to source data. Writes a new extraction run to a fresh
output directory. The candidate feature vector is still NOT approved for model
training until distributions, missingness, and train-only normalization are
reviewed.

Key v2 corrections:
- TIFF RATIONAL/SRATIONAL tags are decoded using tag dtype and count.
- DNG CFAPattern (3-colour-plane encoding) is retained separately from the
  canonical 4-channel Bayer pattern obtained from rawpy.
- NoiseProfile zero read-noise offsets remain valid zero values.
- JSON serialization recursively handles dictionaries, lists, tuples, and
  NumPy values.
- A raw-domain read-noise feature uses log1p, which preserves valid zero.

Requirements: Python 3.11+, numpy, tifffile, rawpy.
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import math
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import rawpy
import tifffile

EXPECTED_SCENES = 153
EXPECTED_FRAMES = 1355
EXPECTED_LENS_MAPS = 1355
EXPECTED_DNG_CFA_COUNTS = {
    "2,1,1,0": 819,
    "0,1,1,2": 536,
}
EXPECTED_CANONICAL_CFA_COUNTS = {
    "2,3,1,0": 819,
    "0,1,3,2": 536,
}
EXPECTED_DNG_VERSION_COUNTS = {
    "1.4.0.0": 1213,
    "1.3.0.0": 142,
}
EXPECTED_CFA_PLANE_COLOR_FRAMES = 142

PAYLOAD_RE = re.compile(r"^payload_N(\d+)\.dng$", re.IGNORECASE)
LENS_RE = re.compile(r"^lens_shading_map_N(\d+)\.tiff$", re.IGNORECASE)

# TIFF/DNG tags used by this extractor.
TAG_IDS = {
    "DNGVersion": 50706,
    "DNGBackwardVersion": 50707,
    "UniqueCameraModel": 50708,
    "CFAPlaneColor": 50710,
    "CFARepeatPatternDim": 33421,
    "CFAPattern": 33422,
    "ExposureTime": 33434,
    "FNumber": 33437,
    "ISOSpeedRatings": 34855,
    "DateTimeOriginal": 36867,
    "FocalLength": 37386,
    "BlackLevelRepeatDim": 50713,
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
    """Recursively convert TIFF/NumPy/Python values to strict JSON values."""
    if value is None:
        return None
    if isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, bytes):
        try:
            return value.decode("utf-8", errors="replace").rstrip("\x00")
        except Exception:
            return value.hex()
    if isinstance(value, np.generic):
        return jsonable(value.item())
    if isinstance(value, np.ndarray):
        return jsonable(value.tolist())
    if isinstance(value, dict):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(v) for v in value]
    if hasattr(value, "numerator") and hasattr(value, "denominator"):
        den = float(value.denominator)
        return (float(value.numerator) / den) if den else None
    try:
        return str(value)
    except Exception:
        return repr(value)


def _flatten_plain_numbers(value: Any) -> list[float]:
    """Flatten values without guessing that any 2-item sequence is rational."""
    if value is None:
        return []
    if isinstance(value, bytes):
        return [float(x) for x in value]
    if isinstance(value, np.ndarray):
        value = value.tolist()
    if isinstance(value, (list, tuple)):
        out: list[float] = []
        for item in value:
            out.extend(_flatten_plain_numbers(item))
        return out
    if isinstance(value, (bool, int, float, np.number)):
        x = float(value)
        return [x] if math.isfinite(x) else []
    if hasattr(value, "numerator") and hasattr(value, "denominator"):
        den = float(value.denominator)
        if den == 0:
            return []
        x = float(value.numerator) / den
        return [x] if math.isfinite(x) else []
    try:
        x = float(value)
        return [x] if math.isfinite(x) else []
    except (TypeError, ValueError, OverflowError):
        return []


def tag_numbers(page: tifffile.TiffPage, name: str) -> list[float]:
    """Read a numeric tag, honoring TIFF RATIONAL and SRATIONAL data types.

    TIFF type 5 = RATIONAL; type 10 = SRATIONAL. For these types TIFF stores
    `count` numerator/denominator pairs. tifffile exposes them as a flat tuple
    in the versions used by this project. The fallback also handles versions
    that expose already-decoded scalar values.
    """
    tag = page.tags.get(name) or page.tags.get(TAG_IDS[name])
    if tag is None:
        return []

    value = tag.value
    dtype_code = int(tag.dtype)
    count = int(tag.count)

    if dtype_code in (5, 10):
        flat = _flatten_plain_numbers(value)
        if len(flat) == count * 2:
            decoded: list[float] = []
            for i in range(0, len(flat), 2):
                numerator, denominator = flat[i], flat[i + 1]
                if denominator == 0:
                    decoded.append(float("nan"))
                else:
                    decoded.append(numerator / denominator)
            return [x for x in decoded if math.isfinite(x)]
        # Compatibility path: some TIFF readers return one decoded scalar per
        # rational rather than the raw numerator/denominator pairs.
        decoded = _flatten_plain_numbers(value)
        if len(decoded) == count:
            return decoded
        raise ValueError(
            f"Unexpected {name} rational payload: TIFF type={dtype_code}, "
            f"count={count}, flattened_values={len(flat)}"
        )

    return _flatten_plain_numbers(value)


def tag_value(page: tifffile.TiffPage, name: str) -> Any:
    tag = page.tags.get(name) or page.tags.get(TAG_IDS[name])
    return None if tag is None else tag.value


def scalar_number(value: Any) -> float | None:
    values = _flatten_plain_numbers(value)
    if len(values) != 1:
        return None
    return values[0]


def flatten_integers(value: Any) -> list[int]:
    vals = _flatten_plain_numbers(value)
    out: list[int] = []
    for number in vals:
        if math.isfinite(number) and abs(number - round(number)) < 1e-9:
            out.append(int(round(number)))
    return out


def tag_text(value: Any) -> str | None:
    if value is None:
        return None
    out = jsonable(value)
    if isinstance(out, list):
        out = " ".join(str(x) for x in out)
    text = str(out).strip().strip("\x00")
    return text or None


def first_positive(values: list[float]) -> float | None:
    for value in values:
        if value > 0 and math.isfinite(value):
            return float(value)
    return None


def safe_log10(value: float | None) -> float | None:
    if value is None or value <= 0 or not math.isfinite(value):
        return None
    return math.log10(value)


def vector3(values: list[float]) -> list[float | None]:
    return [float(values[i]) if i < len(values) else None for i in range(3)]


def vector9(values: list[float]) -> list[float | None]:
    return [float(values[i]) if i < len(values) else None for i in range(9)]


def parse_dng_version(value: Any) -> str | None:
    if value is None:
        return None
    vals = flatten_integers(value)
    if len(vals) >= 4:
        return ".".join(str(x) for x in vals[:4])
    return tag_text(value)


def parse_reference_index(path: Path) -> int | None:
    if not path.exists():
        return None
    text = path.read_text(encoding="utf-8", errors="replace")
    match = re.search(r"-?\d+", text)
    return int(match.group(0)) if match else None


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
        original = np.asarray(tifffile.imread(path))
        arr = np.asarray(original, dtype=np.float64)
        result["lens_map_dtype"] = str(original.dtype)
        result["lens_map_shape"] = list(arr.shape)
        finite = arr[np.isfinite(arr)]
        if finite.size:
            result["lens_map_min"] = float(finite.min())
            result["lens_map_max"] = float(finite.max())
            result["lens_map_mean"] = float(finite.mean())
            result["lens_map_std"] = float(finite.std())

        # Preserve stored plane order. Semantic plane-to-CFA mapping is a
        # separate audit and is deliberately not inferred here.
        if arr.ndim == 3 and arr.shape[-1] == 4:
            planes = [arr[..., i] for i in range(4)]
        elif arr.ndim == 3 and arr.shape[0] == 4:
            planes = [arr[i, ...] for i in range(4)]
        else:
            planes = []
        for plane in planes:
            finite_plane = plane[np.isfinite(plane)]
            result["lens_map_plane_stats"].append({
                "min": float(finite_plane.min()) if finite_plane.size else None,
                "max": float(finite_plane.max()) if finite_plane.size else None,
                "mean": float(finite_plane.mean()) if finite_plane.size else None,
                "std": float(finite_plane.std()) if finite_plane.size else None,
            })
    except Exception as exc:
        result["lens_map_error"] = repr(exc)
    return result


def rawpy_metadata(path: Path) -> tuple[dict[str, Any], str | None]:
    result: dict[str, Any] = {
        "iso_speed": None,
        "shutter_speed_s": None,
        "aperture": None,
        "focal_length_mm": None,
        "timestamp": None,
        "shot_order": None,
        "canonical_cfa_pattern": None,
        "color_description": None,
    }
    try:
        with rawpy.imread(str(path)) as raw:
            other = raw.other
            for out_key, attr in {
                "iso_speed": "iso_speed",
                "shutter_speed_s": "shutter_speed",
                "aperture": "aperture",
                "focal_length_mm": "focal_length",
                "timestamp": "timestamp",
                "shot_order": "shot_order",
            }.items():
                try:
                    result[out_key] = jsonable(getattr(other, attr, None))
                except Exception:
                    result[out_key] = None

            try:
                pattern = np.asarray(raw.raw_pattern)
                if pattern.shape == (2, 2):
                    result["canonical_cfa_pattern"] = [
                        [int(x) for x in row] for row in pattern.tolist()
                    ]
            except Exception:
                pass
            try:
                result["color_description"] = tag_text(raw.color_desc)
            except Exception:
                pass

        for key in ("iso_speed", "shutter_speed_s", "aperture", "focal_length_mm"):
            value = scalar_number(result[key])
            result[key] = value if value is not None and value > 0 else None
        return result, None
    except Exception as exc:
        return result, repr(exc)


def extract_frame(
    scene_id: str,
    frame_index: int,
    dng_path: Path,
    lens_path: Path | None,
    scene_rgb_matrix: list[float] | None,
    burst_count: int,
) -> dict[str, Any]:
    with tifffile.TiffFile(dng_path) as tif:
        if not tif.pages:
            raise RuntimeError("DNG contains no TIFF pages")
        page = tif.pages[0]

        raw_tag_values = {name: tag_value(page, name) for name in TAG_IDS}
        tag_arrays = {
            name: tag_numbers(page, name)
            for name in (
                "ExposureTime", "ISOSpeedRatings", "FNumber", "FocalLength",
                "BlackLevel", "WhiteLevel", "AsShotNeutral", "NoiseProfile",
                "ColorMatrix1", "ColorMatrix2", "CFAPattern",
                "CFARepeatPatternDim", "CFAPlaneColor", "DNGVersion",
                "DNGBackwardVersion", "ActiveArea", "DefaultCropOrigin",
                "DefaultCropSize", "BlackLevelRepeatDim",
            )
        }
        page_shape = list(page.shape) if page.shape is not None else None
        width = int(page.imagewidth) if page.imagewidth else None
        height = int(page.imagelength) if page.imagelength else None

    camera, rawpy_error = rawpy_metadata(dng_path)

    exposure = first_positive(tag_arrays["ExposureTime"])
    exposure_source = "tiff_tag" if exposure is not None else None
    if exposure is None:
        exposure = camera["shutter_speed_s"]
        exposure_source = "rawpy_fallback" if exposure is not None else None

    iso = first_positive(tag_arrays["ISOSpeedRatings"])
    iso_source = "tiff_tag" if iso is not None else None
    if iso is None:
        iso = camera["iso_speed"]
        iso_source = "rawpy_fallback" if iso is not None else None

    aperture = first_positive(tag_arrays["FNumber"])
    aperture_source = "tiff_tag" if aperture is not None else None
    if aperture is None:
        aperture = camera["aperture"]
        aperture_source = "rawpy_fallback" if aperture is not None else None

    focal = first_positive(tag_arrays["FocalLength"])
    focal_source = "tiff_tag" if focal is not None else None
    if focal is None:
        focal = camera["focal_length_mm"]
        focal_source = "rawpy_fallback" if focal is not None else None

    black = tag_arrays["BlackLevel"]
    white = first_positive(tag_arrays["WhiteLevel"])
    as_shot_neutral = tag_arrays["AsShotNeutral"]
    noise_profile = tag_arrays["NoiseProfile"]
    color_matrix1 = tag_arrays["ColorMatrix1"]
    color_matrix2 = tag_arrays["ColorMatrix2"]
    dng_cfa_int = flatten_integers(raw_tag_values["CFAPattern"])
    dng_cfa_key = ",".join(str(x) for x in dng_cfa_int) if dng_cfa_int else None

    canonical_pattern = camera["canonical_cfa_pattern"]
    canonical_flat = flatten_integers(canonical_pattern) if canonical_pattern else []
    canonical_cfa_key = ",".join(str(x) for x in canonical_flat) if canonical_flat else None

    noise_shot_mean: float | None = None
    noise_read_mean: float | None = None
    noise_parse_status = "missing"
    if noise_profile:
        if len(noise_profile) >= 2 and len(noise_profile) % 2 == 0:
            shot_values = noise_profile[0::2]
            read_values = noise_profile[1::2]
            if all(math.isfinite(x) and x >= 0 for x in noise_profile):
                noise_shot_mean = float(np.mean(shot_values))
                noise_read_mean = float(np.mean(read_values))
                noise_parse_status = "valid_alternating_shot_read_pairs"
            else:
                noise_parse_status = "invalid_negative_or_nonfinite_coefficient"
        else:
            noise_parse_status = "unexpected_length"

    lens = lens_map_features(lens_path)
    plane_stats = lens["lens_map_plane_stats"]
    black_norm = [
        (float(black[i]) / white)
        if i < len(black) and white is not None and white > 0 else None
        for i in range(4)
    ]
    neutral3 = vector3(as_shot_neutral)
    rgb_matrix = vector9(scene_rgb_matrix or [])

    features: dict[str, float | None] = {
        "log10_exposure_time_s": safe_log10(exposure),
        "log10_iso": safe_log10(iso),
        "aperture_f_number": float(aperture) if aperture is not None else None,
        "log10_focal_length_mm": safe_log10(focal),
        "as_shot_neutral_0": neutral3[0],
        "as_shot_neutral_1": neutral3[1],
        "as_shot_neutral_2": neutral3[2],
        "black_level_norm_slot0": black_norm[0],
        "black_level_norm_slot1": black_norm[1],
        "black_level_norm_slot2": black_norm[2],
        "black_level_norm_slot3": black_norm[3],
        "log10_noise_shot_mean": safe_log10(noise_shot_mean),
        # log1p is defined at zero; a valid zero offset is not marked missing.
        "log1p_noise_read_mean": (
            math.log1p(noise_read_mean) if noise_read_mean is not None else None
        ),
    }
    for i in range(4):
        stats = plane_stats[i] if i < len(plane_stats) else {}
        features[f"lens_map_plane{i}_mean"] = stats.get("mean")
        features[f"lens_map_plane{i}_std"] = stats.get("std")
    for i in range(9):
        features[f"rgb2rgb_{i}"] = rgb_matrix[i]
    features["cfa_2310"] = (
        1.0 if canonical_cfa_key == "2,3,1,0"
        else 0.0 if canonical_cfa_key else None
    )
    features["cfa_0132"] = (
        1.0 if canonical_cfa_key == "0,1,3,2"
        else 0.0 if canonical_cfa_key else None
    )
    features["frame_position"] = (
        frame_index / (burst_count - 1) if burst_count > 1 else 0.0
    )
    missing_mask = {key: value is None for key, value in features.items()}

    timestamp = tag_text(raw_tag_values["DateTimeOriginal"])
    if not timestamp or timestamp.startswith("1970:01:01"):
        timestamp = tag_text(camera.get("timestamp"))

    return {
        "scene_id": scene_id,
        "frame_index": frame_index,
        "frame_id": f"{scene_id}_N{frame_index:03d}",
        "raw_filename": dng_path.name,
        "raw_path_relative": str(dng_path),
        "lens_map_filename": lens_path.name if lens_path and lens_path.exists() else None,
        "raw_dimensions_page": {"height": height, "width": width, "shape": page_shape},
        "camera_make": tag_text(raw_tag_values["Make"]),
        "camera_model": tag_text(raw_tag_values["Model"]),
        "unique_camera_model": tag_text(raw_tag_values["UniqueCameraModel"]),
        "dng_version": parse_dng_version(raw_tag_values["DNGVersion"]),
        "dng_backward_version": parse_dng_version(raw_tag_values["DNGBackwardVersion"]),
        "cfa_repeat_pattern_dim": tag_arrays["CFARepeatPatternDim"],
        "dng_cfa_pattern_stored": dng_cfa_int,
        "dng_cfa_pattern_key": dng_cfa_key,
        "cfa_plane_color": flatten_integers(raw_tag_values["CFAPlaneColor"]),
        "canonical_cfa_pattern": canonical_pattern,
        "canonical_cfa_pattern_key": canonical_cfa_key,
        "rawpy_color_description": camera.get("color_description"),
        "exposure_time_s": exposure,
        "exposure_time_source": exposure_source,
        "iso_speed": iso,
        "iso_source": iso_source,
        "aperture_f_number": aperture,
        "aperture_source": aperture_source,
        "focal_length_mm": focal,
        "focal_length_source": focal_source,
        "timestamp": timestamp,
        "rawpy_shot_order": camera.get("shot_order"),
        "black_level_stored": black,
        "black_level_repeat_dim": tag_arrays["BlackLevelRepeatDim"],
        "white_level_stored": jsonable(raw_tag_values["WhiteLevel"]),
        "white_level_scalar": white,
        "as_shot_neutral": as_shot_neutral,
        "noise_profile": noise_profile,
        "noise_profile_count": len(noise_profile),
        "noise_profile_parse_status": noise_parse_status,
        "noise_shot_mean": noise_shot_mean,
        "noise_read_mean": noise_read_mean,
        "color_matrix1": color_matrix1,
        "color_matrix2": color_matrix2,
        "calibration_illuminant1": jsonable(raw_tag_values["CalibrationIlluminant1"]),
        "calibration_illuminant2": jsonable(raw_tag_values["CalibrationIlluminant2"]),
        "active_area": tag_arrays["ActiveArea"],
        "default_crop_origin": tag_arrays["DefaultCropOrigin"],
        "default_crop_size": tag_arrays["DefaultCropSize"],
        "orientation": jsonable(raw_tag_values["Orientation"]),
        "lens_shading": lens,
        "rawpy_metadata": camera,
        "rawpy_error": rawpy_error,
        "metadata_features_raw": features,
        "metadata_feature_missing_mask": missing_mask,
    }


def csv_value(value: Any) -> Any:
    if value is None:
        return ""
    if isinstance(value, (dict, list, tuple, np.ndarray)):
        return json.dumps(jsonable(value), ensure_ascii=False, allow_nan=False)
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return ""
    return value


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: csv_value(row.get(key)) for key in fieldnames})


def write_json(path: Path, data: Any) -> None:
    path.write_text(
        json.dumps(jsonable(data), indent=2, ensure_ascii=False, allow_nan=False),
        encoding="utf-8",
    )


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Extract metadata for the independent metadata-adaptive RAW pipeline."
    )
    parser.add_argument("--dataset-root", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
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
    if output_dir.exists() and any(output_dir.iterdir()):
        print(f"ERROR: output directory is not empty; refusing to overwrite: {output_dir}", file=sys.stderr)
        return 3
    output_dir.mkdir(parents=True, exist_ok=True)

    scene_dirs = sorted(path for path in bursts_root.iterdir() if path.is_dir())
    frame_records: list[dict[str, Any]] = []
    scene_records: dict[str, dict[str, Any]] = {}
    errors: list[dict[str, Any]] = []
    frame_index_gaps: list[dict[str, Any]] = []
    lens_map_id_anomalies: list[dict[str, Any]] = []
    duplicate_ids: list[str] = []
    seen_ids: set[str] = set()
    cfa_dng_counts: Counter[str] = Counter()
    cfa_canonical_counts: Counter[str] = Counter()
    dng_counts: Counter[str] = Counter()
    cfa_plane_color_count = 0
    noise_profile_frames = 0
    noise_profile_parse_errors = 0
    rawpy_error_count = 0
    lens_map_count = 0
    missing_lens_map_count = 0

    print(f"Dataset: {dataset_root}")
    print(f"Scenes discovered: {len(scene_dirs)}")

    for scene_no, scene_dir in enumerate(scene_dirs, start=1):
        scene_id = scene_dir.name
        dngs: list[tuple[int, Path]] = []
        lens_by_index: dict[int, Path] = {}
        for path in scene_dir.iterdir():
            if not path.is_file():
                continue
            match = PAYLOAD_RE.match(path.name)
            if match:
                dngs.append((int(match.group(1)), path))
            lens_match = LENS_RE.match(path.name)
            if lens_match:
                lens_by_index[int(lens_match.group(1))] = path
        dngs.sort(key=lambda item: item[0])
        indices = [index for index, _ in dngs]
        if indices != list(range(len(indices))):
            frame_index_gaps.append({"scene_id": scene_id, "indices": indices})
        missing_lens = sorted(set(indices) - set(lens_by_index))
        extra_lens = sorted(set(lens_by_index) - set(indices))
        if missing_lens or extra_lens:
            lens_map_id_anomalies.append({
                "scene_id": scene_id,
                "missing_lens_map_indices": missing_lens,
                "extra_lens_map_indices": extra_lens,
            })

        matrix_path = scene_dir / "rgb2rgb.txt"
        rgb_matrix: list[float] | None = None
        matrix_error = None
        if matrix_path.exists():
            try:
                matrix = np.loadtxt(matrix_path, dtype=np.float64)
                if matrix.size == 9 and np.all(np.isfinite(matrix)):
                    rgb_matrix = matrix.reshape(-1).tolist()
                else:
                    matrix_error = f"Expected 9 finite values, found {matrix.size}"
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
                    scene_id, frame_index, dng_path, lens_path, rgb_matrix, len(dngs)
                )
                frame_records.append(record)
                if record["dng_cfa_pattern_key"]:
                    cfa_dng_counts[record["dng_cfa_pattern_key"]] += 1
                if record["canonical_cfa_pattern_key"]:
                    cfa_canonical_counts[record["canonical_cfa_pattern_key"]] += 1
                if record["cfa_plane_color"]:
                    cfa_plane_color_count += 1
                if record["dng_version"]:
                    dng_counts[record["dng_version"]] += 1
                if record["noise_profile_count"]:
                    noise_profile_frames += 1
                    if not record["noise_profile_parse_status"].startswith("valid_"):
                        noise_profile_parse_errors += 1
                if record["rawpy_error"]:
                    rawpy_error_count += 1
                    errors.append({
                        "scene_id": scene_id, "frame_index": frame_index,
                        "file": dng_path.name, "stage": "rawpy_metadata",
                        "error": record["rawpy_error"],
                    })
                if record["lens_shading"]["lens_map_error"]:
                    errors.append({
                        "scene_id": scene_id, "frame_index": frame_index,
                        "file": lens_path.name if lens_path else "",
                        "stage": "lens_map_read",
                        "error": record["lens_shading"]["lens_map_error"],
                    })
            except Exception as exc:
                errors.append({
                    "scene_id": scene_id, "frame_index": frame_index,
                    "file": dng_path.name, "stage": "dng_metadata_extract",
                    "error": repr(exc),
                })
        print(f"[{scene_no:03d}/{len(scene_dirs):03d}] {scene_id}: {len(dngs)} frames")

    feature_names = (
        list(frame_records[0]["metadata_features_raw"].keys()) if frame_records else []
    )
    frame_rows: list[dict[str, Any]] = []
    vector_rows: list[dict[str, Any]] = []
    for record in frame_records:
        flat: dict[str, Any] = {
            "scene_id": record["scene_id"],
            "frame_index": record["frame_index"],
            "frame_id": record["frame_id"],
            "raw_filename": record["raw_filename"],
            "camera_make": record["camera_make"],
            "camera_model": record["camera_model"],
            "unique_camera_model": record["unique_camera_model"],
            "exposure_time_s": record["exposure_time_s"],
            "exposure_time_source": record["exposure_time_source"],
            "iso_speed": record["iso_speed"],
            "iso_source": record["iso_source"],
            "aperture_f_number": record["aperture_f_number"],
            "aperture_source": record["aperture_source"],
            "focal_length_mm": record["focal_length_mm"],
            "focal_length_source": record["focal_length_source"],
            "timestamp": record["timestamp"],
            "dng_version": record["dng_version"],
            "dng_cfa_pattern_key": record["dng_cfa_pattern_key"],
            "canonical_cfa_pattern_key": record["canonical_cfa_pattern_key"],
            "white_level_scalar": record["white_level_scalar"],
            "noise_profile_count": record["noise_profile_count"],
            "noise_profile_parse_status": record["noise_profile_parse_status"],
            "noise_read_mean": record["noise_read_mean"],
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
            "values": [record["metadata_features_raw"].get(key) for key in feature_names],
            "missing_mask": [
                bool(record["metadata_feature_missing_mask"].get(key, True))
                for key in feature_names
            ],
            "feature_names": feature_names,
            "status": "candidate_unstandardised_not_approved_for_training",
        })

    missing_counts = {
        feature: sum(
            1 for record in frame_records
            if record["metadata_features_raw"].get(feature) is None
        )
        for feature in feature_names
    }
    white_values = [
        record["white_level_scalar"] for record in frame_records
        if record["white_level_scalar"] is not None
    ]
    asn_bad = sum(len(record["as_shot_neutral"]) != 3 for record in frame_records)
    black_bad = sum(len(record["black_level_stored"]) != 4 for record in frame_records)
    valid_references = 0
    invalid_references: list[dict[str, Any]] = []
    for scene_id, scene in scene_records.items():
        ref = scene["google_2017_reference_index_diagnostic_only"]
        count = scene["burst_frame_count"]
        if ref is not None and 0 <= ref < count:
            valid_references += 1
        else:
            invalid_references.append({
                "scene_id": scene_id, "reference_index": ref, "burst_count": count
            })

    extraction_errors = sum(e["stage"] == "dng_metadata_extract" for e in errors)
    checks = {
        "scene_count_matches_audit_153": {
            "passed": len(scene_dirs) == EXPECTED_SCENES,
            "observed": len(scene_dirs), "expected": EXPECTED_SCENES,
        },
        "raw_frame_count_matches_audit_1355": {
            "passed": len(frame_records) == EXPECTED_FRAMES,
            "observed": len(frame_records), "expected": EXPECTED_FRAMES,
        },
        "lens_map_count_matches_audit_1355": {
            "passed": lens_map_count == EXPECTED_LENS_MAPS and missing_lens_map_count == 0,
            "observed_present": lens_map_count, "observed_missing": missing_lens_map_count,
            "expected_present": EXPECTED_LENS_MAPS,
        },
        "no_duplicate_frame_ids": {"passed": not duplicate_ids, "duplicates": duplicate_ids[:20]},
        "contiguous_frame_indices_per_scene": {
            "passed": not frame_index_gaps, "problem_scenes": frame_index_gaps[:20]
        },
        "lens_map_indices_match_raw_frames": {
            "passed": not lens_map_id_anomalies, "problem_scenes": lens_map_id_anomalies[:20]
        },
        "reference_indices_valid": {
            "passed": len(invalid_references) == 0 and valid_references == len(scene_dirs),
            "valid": valid_references, "invalid": invalid_references[:20],
        },
        "as_shot_neutral_has_three_decoded_values": {
            "passed": asn_bad == 0, "bad_count": asn_bad, "expected_values_per_frame": 3,
        },
        "black_level_has_four_decoded_values": {
            "passed": black_bad == 0, "bad_count": black_bad, "expected_values_per_frame": 4,
        },
        "white_level_is_1023_for_all_frames": {
            "passed": len(white_values) == len(frame_records)
            and all(abs(x - 1023.0) < 1e-6 for x in white_values),
            "unique_values": sorted(set(white_values)),
            "missing": len(frame_records) - len(white_values),
        },
        "dng_cfa_pattern_counts_match_audit": {
            "passed": dict(cfa_dng_counts) == EXPECTED_DNG_CFA_COUNTS,
            "observed": dict(cfa_dng_counts), "expected": EXPECTED_DNG_CFA_COUNTS,
        },
        "canonical_cfa_pattern_counts_match_audit": {
            "passed": dict(cfa_canonical_counts) == EXPECTED_CANONICAL_CFA_COUNTS,
            "observed": dict(cfa_canonical_counts),
            "expected": EXPECTED_CANONICAL_CFA_COUNTS,
        },
        "cfa_plane_color_presence_matches_audit": {
            "passed": cfa_plane_color_count == EXPECTED_CFA_PLANE_COLOR_FRAMES,
            "observed": cfa_plane_color_count,
            "expected": EXPECTED_CFA_PLANE_COLOR_FRAMES,
        },
        "dng_version_counts_match_audit": {
            "passed": dict(dng_counts) == EXPECTED_DNG_VERSION_COUNTS,
            "observed": dict(dng_counts), "expected": EXPECTED_DNG_VERSION_COUNTS,
        },
        "noise_profile_presence_matches_audit": {
            "passed": noise_profile_frames == 469,
            "observed_present": noise_profile_frames, "expected_present": 469,
        },
        "noise_profile_values_parse_cleanly": {
            "passed": noise_profile_parse_errors == 0,
            "parse_errors": noise_profile_parse_errors,
        },
        "no_frame_extraction_errors": {
            "passed": extraction_errors == 0, "count": extraction_errors,
        },
        "rawpy_metadata_audit": {
            "passed": rawpy_error_count == 0, "errors": rawpy_error_count,
        },
    }
    all_passed = all(item["passed"] for item in checks.values())

    # Persist complete frame records and feature candidate files.
    with (output_dir / "frame_metadata.jsonl").open("w", encoding="utf-8") as handle:
        for record in frame_records:
            handle.write(json.dumps(jsonable(record), ensure_ascii=False, allow_nan=False) + "\n")

    metadata_fields = [
        "scene_id", "frame_index", "frame_id", "raw_filename", "camera_make",
        "camera_model", "unique_camera_model", "dng_version", "dng_cfa_pattern_key",
        "canonical_cfa_pattern_key", "cfa_plane_color", "exposure_time_s",
        "exposure_time_source", "iso_speed", "iso_source", "aperture_f_number",
        "aperture_source", "focal_length_mm", "focal_length_source", "timestamp",
        "white_level_scalar", "noise_profile_count", "noise_profile_parse_status",
        "noise_shot_mean", "noise_read_mean", "lens_map_present", "lens_map_shape",
        "lens_map_min", "lens_map_max", "lens_map_mean", "lens_map_std", "rawpy_error",
    ] + feature_names + [f"missing__{name}" for name in feature_names]
    metadata_fields = list(dict.fromkeys(metadata_fields))
    write_csv(output_dir / "frame_metadata.csv", frame_rows, metadata_fields)

    with (output_dir / "metadata_vector_candidates.jsonl").open("w", encoding="utf-8") as handle:
        for row in vector_rows:
            handle.write(json.dumps(jsonable(row), ensure_ascii=False, allow_nan=False) + "\n")

    vector_fields = ["scene_id", "frame_index", "frame_id"] + feature_names + [
        f"missing__{name}" for name in feature_names
    ]
    vector_csv_rows = []
    for record in frame_records:
        row = {
            "scene_id": record["scene_id"],
            "frame_index": record["frame_index"],
            "frame_id": record["frame_id"],
        }
        row.update(record["metadata_features_raw"])
        row.update({
            f"missing__{key}": int(value)
            for key, value in record["metadata_feature_missing_mask"].items()
        })
        vector_csv_rows.append(row)
    write_csv(output_dir / "metadata_vector_candidates.csv", vector_csv_rows, vector_fields)

    schema = {
        "schema_version": "2.0-candidate",
        "status": "candidate_only_not_final_model_input",
        "feature_order": feature_names,
        "feature_count": len(feature_names),
        "missing_value_policy": (
            "null/blank plus parallel missing__ indicator; never silently replace missing metadata with zero"
        ),
        "normalisation_policy": (
            "not applied; estimate transforms using training scenes only after feature distribution review"
        ),
        "rational_policy": (
            "TIFF RATIONAL/SRATIONAL tags decoded as numerator/denominator pairs using TIFF tag dtype and count"
        ),
        "cfa_policy": (
            "DNG CFAPattern stored separately; canonical 4-channel Bayer pattern is read from rawpy raw_pattern"
        ),
        "noise_profile_policy": (
            "preserve full profile; alternating shot/read coefficients; valid zero read offsets remain zero; "
            "log1p is used for the read-mean candidate feature"
        ),
        "lens_shading_policy": (
            "plane statistics preserve stored plane order; do not assume semantic channel ordering"
        ),
        "diagnostic_only_fields_excluded_from_vector": [
            "google_2017_reference_index_diagnostic_only", "timing.txt", "final.jpg", "merged.dng"
        ],
    }
    write_json(output_dir / "metadata_feature_schema.json", schema)
    write_json(output_dir / "scene_metadata.json", {
        "dataset_root": str(dataset_root),
        "scene_count": len(scene_records),
        "scenes": scene_records,
    })
    write_csv(
        output_dir / "extraction_errors.csv", errors,
        ["scene_id", "frame_index", "file", "stage", "error"],
    )
    validation = {
        "run_timestamp_local": dt.datetime.now().astimezone().isoformat(timespec="seconds"),
        "script": Path(__file__).name,
        "dataset_root": str(dataset_root),
        "output_dir": str(output_dir),
        "scene_count": len(scene_dirs),
        "frame_record_count": len(frame_records),
        "lens_maps_present": lens_map_count,
        "lens_maps_missing": missing_lens_map_count,
        "noise_profile_frames_present": noise_profile_frames,
        "noise_profile_parse_errors": noise_profile_parse_errors,
        "cfa_plane_color_frames_present": cfa_plane_color_count,
        "rawpy_metadata_errors": rawpy_error_count,
        "dng_cfa_pattern_counts": dict(cfa_dng_counts),
        "canonical_cfa_pattern_counts": dict(cfa_canonical_counts),
        "dng_version_counts": dict(dng_counts),
        "feature_missing_counts": missing_counts,
        "checks": checks,
        "all_checks_passed": all_passed,
        "warning": (
            "Candidate vectors are not approved for training until feature distributions, "
            "missingness, outliers, and train-only transforms are reviewed."
        ),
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
        "previous_run_overwritten": False,
    })

    print("\n========== EXTRACTION V2 SUMMARY ==========")
    print(f"Scenes: {len(scene_dirs)}")
    print(f"Frames extracted: {len(frame_records)}")
    print(f"Lens maps present: {lens_map_count}; missing: {missing_lens_map_count}")
    print(f"NoiseProfile frames: {noise_profile_frames}; parse errors: {noise_profile_parse_errors}")
    print(f"DNG CFA counts: {dict(cfa_dng_counts)}")
    print(f"Canonical CFA counts: {dict(cfa_canonical_counts)}")
    print(f"CFAPlaneColor frames: {cfa_plane_color_count}")
    print(f"Candidate vector dimensions: {len(feature_names)}")
    print("\n========== VALIDATION CHECKS ==========")
    for name, item in checks.items():
        print(f"{'PASS' if item['passed'] else 'FAIL'}  {name}")
    print(f"\nALL CHECKS PASSED: {all_passed}")
    print(f"Reports saved to: {output_dir}")
    return 0 if all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
