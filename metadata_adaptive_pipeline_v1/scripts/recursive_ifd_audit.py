
from __future__ import annotations

import argparse
import csv
import json
import math
import re
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import rawpy
import tifffile


TAG_IDS = {
    "ExposureTime": 33434,
    "ISOSpeedRatings": 34855,
    "FNumber": 33437,
    "FocalLength": 37386,
    "NoiseProfile": 51041,
}

PAYLOAD_RE = re.compile(r"^payload_N(\d+)\.dng$", re.IGNORECASE)


def json_safe(value: Any) -> Any:
    if value is None or isinstance(value, (str, bool, int)):
        return value

    if isinstance(value, float):
        return value if math.isfinite(value) else None

    if isinstance(value, bytes):
        return {"bytes_hex": value.hex()}

    if isinstance(value, np.generic):
        return json_safe(value.item())

    if isinstance(value, np.ndarray):
        return [json_safe(x) for x in value.tolist()]

    if isinstance(value, (list, tuple)):
        return [json_safe(x) for x in value]

    if hasattr(value, "numerator") and hasattr(value, "denominator"):
        return {
            "numerator": int(value.numerator),
            "denominator": int(value.denominator),
            "decoded": (
                float(value.numerator) / float(value.denominator)
                if value.denominator else None
            ),
        }

    try:
        return float(value)
    except (TypeError, ValueError, OverflowError):
        return repr(value)


def numeric_values(value: Any) -> list[float]:
    """Flatten numeric values without interpreting arbitrary pairs as rationals."""
    result = []

    if value is None:
        return result

    if isinstance(value, np.ndarray):
        value = value.tolist()

    if isinstance(value, (list, tuple)):
        for item in value:
            result.extend(numeric_values(item))
        return result

    if isinstance(value, (int, float, np.number)):
        number = float(value)
        if math.isfinite(number):
            result.append(number)
        return result

    if hasattr(value, "numerator") and hasattr(value, "denominator"):
        denominator = float(value.denominator)
        if denominator != 0:
            number = float(value.numerator) / denominator
            if math.isfinite(number):
                result.append(number)

    return result


def get_rawpy_metadata(path: Path) -> dict:
    result = {
        "rawpy_exposure_time_s": None,
        "rawpy_iso": None,
        "rawpy_aperture": None,
        "rawpy_focal_length_mm": None,
        "rawpy_error": None,
    }

    try:
        with rawpy.imread(str(path)) as raw:
            other = raw.other

            result["rawpy_exposure_time_s"] = json_safe(
                getattr(other, "shutter_speed", None)
            )
            result["rawpy_iso"] = json_safe(
                getattr(other, "iso_speed", None)
            )
            result["rawpy_aperture"] = json_safe(
                getattr(other, "aperture", None)
            )
            result["rawpy_focal_length_mm"] = json_safe(
                getattr(other, "focal_length", None)
            )

    except Exception as exc:
        result["rawpy_error"] = repr(exc)

    return result


def collect_ifd_tree(tif: tifffile.TiffFile) -> list:
    """
    Collect main-chain IFDs and recursively reachable SubIFDs.
    Does not decode image pixel arrays.
    """
    collected = []
    visited_offsets = set()

    def visit(page, directory_path):
        offset = getattr(page, "offset", None)

        if offset is not None and offset in visited_offsets:
            return

        if offset is not None:
            visited_offsets.add(offset)

        collected.append((page, directory_path))

        try:
            children = page.pages
        except Exception:
            children = None

        if children is not None:
            try:
                for child_index, child in enumerate(children):
                    visit(
                        child,
                        f"{directory_path}/SubIFD[{child_index}]"
                    )
            except Exception:
                pass

    for index, page in enumerate(tif.pages):
        visit(page, f"IFD[{index}]")

    return collected


def inspect_dng(path: Path) -> dict:
    record = {
        "file": str(path),
        "ifd_count_inspected": 0,
        "tag_results": {},
        "ifd_scan_error": None,
    }

    try:
        with tifffile.TiffFile(path) as tif:
            directories = collect_ifd_tree(tif)
            record["ifd_count_inspected"] = len(directories)

            for tag_name, tag_id in TAG_IDS.items():
                occurrences = []

                for page, directory_path in directories:
                    try:
                        tag = page.tags.get(tag_id)
                    except Exception:
                        tag = None

                    if tag is None:
                        continue

                    raw_value = tag.value
                    numbers = numeric_values(raw_value)

                    occurrences.append({
                        "directory": directory_path,
                        "ifd_offset": getattr(page, "offset", None),
                        "page_shape": json_safe(page.shape),
                        "tag_id": tag_id,
                        "dtype": str(tag.dtype),
                        "count": int(tag.count),
                        "raw_value": json_safe(raw_value),
                        "numeric_values": numbers,
                    })

                record["tag_results"][tag_name] = {
                    "present_anywhere": bool(occurrences),
                    "occurrence_count": len(occurrences),
                    "occurrences": occurrences,
                }

    except Exception as exc:
        record["ifd_scan_error"] = repr(exc)

    record["rawpy"] = get_rawpy_metadata(path)
    return record


def classify_tag(tag_result: dict) -> str:
    occurrences = tag_result["occurrences"]

    if not occurrences:
        return "absent_from_inspected_ifds"

    values = [
        value
        for occurrence in occurrences
        for value in occurrence["numeric_values"]
    ]

    if not values:
        return "present_non_numeric_or_unparsed"

    if all(value == 0 for value in values):
        return "present_but_zero"

    if any(value > 0 for value in values):
        return "present_with_positive_value"

    return "present_but_nonpositive"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()

    dataset_root = Path(args.dataset_root)
    output_dir = Path(args.output_dir)

    bursts_dir = dataset_root / "bursts"

    if not bursts_dir.is_dir():
        raise FileNotFoundError(f"Missing bursts directory: {bursts_dir}")

    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(
            f"Output directory is not empty: {output_dir}\n"
            "Choose a fresh output directory. Existing results are protected."
        )

    output_dir.mkdir(parents=True, exist_ok=True)

    dng_files = []

    for scene_dir in sorted(bursts_dir.iterdir()):
        if not scene_dir.is_dir():
            continue

        for path in sorted(scene_dir.glob("payload_N*.dng")):
            if PAYLOAD_RE.match(path.name):
                dng_files.append((scene_dir.name, path))

    records = []
    summary = {
        tag: Counter()
        for tag in TAG_IDS
    }

    print(f"Found {len(dng_files)} DNG files.")

    for index, (scene_id, path) in enumerate(dng_files, start=1):
        record = inspect_dng(path)
        record["scene_id"] = scene_id
        record["frame_id"] = path.stem

        records.append(record)

        for tag_name, tag_result in record["tag_results"].items():
            summary[tag_name][classify_tag(tag_result)] += 1

        if index % 50 == 0 or index == len(dng_files):
            print(f"Audited {index}/{len(dng_files)}")

    jsonl_path = output_dir / "recursive_ifd_details.jsonl"
    with jsonl_path.open("w", encoding="utf-8") as file:
        for record in records:
            file.write(json.dumps(record, ensure_ascii=False) + "\n")

    csv_path = output_dir / "recursive_ifd_summary.csv"

    columns = [
        "scene_id",
        "frame_id",
        "file",
        "ifd_count_inspected",
        "ifd_scan_error",
    ]

    for tag in TAG_IDS:
        columns.extend([
            f"{tag}_present_anywhere",
            f"{tag}_occurrence_count",
            f"{tag}_classification",
            f"{tag}_directories",
            f"{tag}_values",
        ])

    columns.extend([
        "rawpy_exposure_time_s",
        "rawpy_iso",
        "rawpy_aperture",
        "rawpy_focal_length_mm",
        "rawpy_error",
    ])

    with csv_path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()

        for record in records:
            row = {
                "scene_id": record["scene_id"],
                "frame_id": record["frame_id"],
                "file": record["file"],
                "ifd_count_inspected": record["ifd_count_inspected"],
                "ifd_scan_error": record["ifd_scan_error"],
            }

            for tag_name, tag_result in record["tag_results"].items():
                row[f"{tag_name}_present_anywhere"] = (
                    tag_result["present_anywhere"]
                )
                row[f"{tag_name}_occurrence_count"] = (
                    tag_result["occurrence_count"]
                )
                row[f"{tag_name}_classification"] = classify_tag(
                    tag_result
                )
                row[f"{tag_name}_directories"] = json.dumps([
                    item["directory"]
                    for item in tag_result["occurrences"]
                ])
                row[f"{tag_name}_values"] = json.dumps([
                    item["raw_value"]
                    for item in tag_result["occurrences"]
                ])

            row.update(record["rawpy"])
            writer.writerow(row)

    summary_json = {
        "dataset_root": str(dataset_root),
        "dng_count": len(dng_files),
        "tag_summary": {
            tag: dict(counts)
            for tag, counts in summary.items()
        },
        "ifd_scan_errors": sum(
            record["ifd_scan_error"] is not None
            for record in records
        ),
        "rawpy_errors": sum(
            record["rawpy"]["rawpy_error"] is not None
            for record in records
        ),
        "note": (
            "A tag absent from the inspected IFD tree is not necessarily "
            "absent from every possible external metadata source."
        ),
    }

    with (output_dir / "recursive_ifd_audit_report.json").open(
        "w", encoding="utf-8"
    ) as file:
        json.dump(summary_json, file, indent=2)

    print("\n========== AUDIT COMPLETE ==========")
    print(f"DNG files: {len(dng_files)}")
    print(f"IFD scan errors: {summary_json['ifd_scan_errors']}")
    print(f"rawpy errors: {summary_json['rawpy_errors']}")

    for tag, counts in summary_json["tag_summary"].items():
        print(f"\n{tag}")
        for classification, count in counts.items():
            print(f"  {classification}: {count}")

    print(f"\nReports saved to: {output_dir}")


if __name__ == "__main__":
    main()
