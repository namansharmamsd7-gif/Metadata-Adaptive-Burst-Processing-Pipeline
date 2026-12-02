#!/usr/bin/env python3
"""
Read-only CFA / packed-green-channel audit for the IVP MA-NAFNet v1 pipeline.

What it checks:
1. Reads only train/validation rows from the frozen scene split manifest.
2. Checks fusion and registered-target NPZ channel_order metadata.
3. Checks target-registration decoder provenance against the manifest CFA.
4. Reconstructs each target Bayer mosaic using:
   A) the OLD training-data mapping (green 1 = green on red row), and
   B) the PHYSICAL row-major mapping used by align_burst_v1.decode_pack_dng().
5. If an existing training_data NPZ exists, compares its saved target_rgb against
   both reconstructions. This identifies which mapping generated the saved target.
6. Runs synthetic tests for both common CFA layouts.

This script DOES NOT modify, overwrite, or delete any project file.
It does not open test-scene image/NPZ data.
"""

from __future__ import annotations

import argparse
import ast
import csv
import json
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np


DEFAULT_MANIFEST = Path(
    "outputs/metadata_adaptive_pipeline_v1/evaluation/scene_split_manifest_v1.csv"
)
DEFAULT_FUSION_ROOT = Path(
    "outputs/metadata_adaptive_pipeline_v1/fusion_confidence_weighted_v1"
)
DEFAULT_TARGET_ROOT = Path(
    "outputs/metadata_adaptive_pipeline_v1/supervision_targets_radiometric_v1"
)
DEFAULT_TRAINING_ROOT = Path(
    "outputs/metadata_adaptive_pipeline_v1/training_data_v1"
)
DEFAULT_OUTPUT_ROOT = Path(
    "outputs/metadata_adaptive_pipeline_v1/evaluation/cfa_green_mapping_audit_v1"
)

EXPECTED_CHANNEL_ORDER = ["R", "G_on_R_row", "G_on_B_row", "B"]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Read-only audit of packed Bayer green-plane mapping."
    )
    p.add_argument("--project-root", type=Path, default=Path("."))
    p.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    p.add_argument("--fusion-root", type=Path, default=DEFAULT_FUSION_ROOT)
    p.add_argument("--target-root", type=Path, default=DEFAULT_TARGET_ROOT)
    p.add_argument("--training-root", type=Path, default=DEFAULT_TRAINING_ROOT)
    p.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    return p.parse_args()


def resolve(root: Path, value: Path) -> Path:
    return value if value.is_absolute() else root / value


def parse_cfa(value: Any) -> list[list[int]]:
    if isinstance(value, str):
        try:
            value = ast.literal_eval(value)
        except Exception:
            value = json.loads(value)
    arr = np.asarray(value, dtype=np.int64)
    if arr.shape != (2, 2):
        raise ValueError(f"Expected 2x2 CFA, got {arr.tolist()}")
    if sorted(arr.reshape(-1).tolist()) != [0, 1, 2, 3]:
        raise ValueError(f"Expected CFA codes [0,1,2,3], got {arr.tolist()}")
    return arr.tolist()


def cfa_labels(cfa: list[list[int]]) -> list[list[str]]:
    # The project CFA numeric convention: 0=R, 1/3=G, 2=B.
    return [
        ["R" if x == 0 else "B" if x == 2 else "G" for x in row]
        for row in cfa
    ]


def old_training_mapping(packed: np.ndarray, cfa: list[list[int]]) -> np.ndarray:
    """Exact green-plane placement logic in the existing training-data script."""
    h, w, channels = packed.shape
    if channels != 4:
        raise ValueError(f"Expected [H,W,4], got {packed.shape}")
    mosaic = np.empty((2 * h, 2 * w), dtype=np.float32)
    for r in range(2):
        row = cfa[r]
        has_red = 0 in row
        has_blue = 2 in row
        if not (has_red ^ has_blue):
            raise ValueError(f"Invalid Bayer row: {cfa}")
        for col, code in enumerate(row):
            if code == 0:
                plane = 0
            elif code == 2:
                plane = 3
            elif code in (1, 3):
                plane = 1 if has_red else 2
            else:
                raise ValueError(f"Unknown CFA code: {code}")
            mosaic[r::2, col::2] = packed[..., plane]
    return mosaic


def physical_row_major_mapping(
    packed: np.ndarray, cfa: list[list[int]]
) -> np.ndarray:
    """Map packed green 1/2 to the first/second green sensor site in row-major order."""
    h, w, channels = packed.shape
    if channels != 4:
        raise ValueError(f"Expected [H,W,4], got {packed.shape}")
    greens = [
        (r, c)
        for r in range(2)
        for c in range(2)
        if cfa[r][c] in (1, 3)
    ]
    if len(greens) != 2:
        raise ValueError(f"Expected two green sites, got {greens}")
    green_plane_for_position = {greens[0]: 1, greens[1]: 2}

    mosaic = np.empty((2 * h, 2 * w), dtype=np.float32)
    for r in range(2):
        for c in range(2):
            code = cfa[r][c]
            if code == 0:
                plane = 0
            elif code == 2:
                plane = 3
            else:
                plane = green_plane_for_position[(r, c)]
            mosaic[r::2, c::2] = packed[..., plane]
    return mosaic


def opencv_pattern(cfa: list[list[int]]) -> str:
    labels = cfa_labels(cfa)
    key = "".join(labels[0])
    if key not in {"BG", "GB", "RG", "GR"}:
        raise ValueError(f"Unsupported OpenCV Bayer key {key}, CFA={cfa}")
    return key


def demosaic_like_training(packed: np.ndarray, cfa: list[list[int]], mapping: str) -> np.ndarray:
    if mapping == "old":
        mosaic = old_training_mapping(packed, cfa)
    elif mapping == "physical_row_major":
        mosaic = physical_row_major_mapping(packed, cfa)
    else:
        raise ValueError(mapping)

    if not np.isfinite(mosaic).all():
        raise ValueError("Non-finite values in reconstructed Bayer mosaic")
    lo = float(mosaic.min())
    hi = float(mosaic.max())
    if not np.isfinite(lo + hi) or hi <= lo:
        raise ValueError(f"Degenerate mosaic range [{lo}, {hi}]")

    # Reproduce the training-data preparation's affine uint16 conversion.
    scale = 65535.0 / (hi - lo)
    encoded = np.rint(np.clip((mosaic - lo) * scale, 0, 65535)).astype(np.uint16)
    code = getattr(cv2, f"COLOR_Bayer{opencv_pattern(cfa)}2BGR")
    rgb = cv2.cvtColor(encoded, code).astype(np.float32) / scale + lo
    return np.ascontiguousarray(rgb, dtype=np.float32)


def compare_arrays(a: np.ndarray, b: np.ndarray) -> dict[str, float]:
    if a.shape != b.shape:
        return {"shape_match": 0.0, "mae": float("inf"), "max_abs": float("inf")}
    diff = np.asarray(a, dtype=np.float32) - np.asarray(b, dtype=np.float32)
    return {
        "shape_match": 1.0,
        "mae": float(np.mean(np.abs(diff))),
        "max_abs": float(np.max(np.abs(diff))),
    }


def synthetic_tests() -> list[dict[str, Any]]:
    results = []
    for name, cfa in (
        ("RGGB", [[0, 1], [3, 2]]),
        ("BGGR", [[2, 3], [1, 0]]),
    ):
        # Four distinct constants identify which packed plane lands at each CFA site.
        packed = np.zeros((3, 4, 4), dtype=np.float32)
        packed[..., 0] = 10.0  # R
        packed[..., 1] = 20.0  # first green in row-major order
        packed[..., 2] = 30.0  # second green in row-major order
        packed[..., 3] = 40.0  # B

        physical = physical_row_major_mapping(packed, cfa)
        old = old_training_mapping(packed, cfa)
        greens = [(r, c) for r in range(2) for c in range(2) if cfa[r][c] in (1, 3)]
        expected = {
            "first_green_position": list(greens[0]),
            "second_green_position": list(greens[1]),
            "physical_green_values": [float(physical[greens[0][0], greens[0][1]]),
                                      float(physical[greens[1][0], greens[1][1]])],
            "old_green_values": [float(old[greens[0][0], greens[0][1]]),
                                 float(old[greens[1][0], greens[1][1]])],
            "physical_mapping_pass": bool(
                physical[greens[0][0], greens[0][1]] == 20.0
                and physical[greens[1][0], greens[1][1]] == 30.0
            ),
            "old_mapping_matches_physical": bool(np.array_equal(old, physical)),
        }
        results.append({"cfa": name, **expected})
    return results


def load_json_if_exists(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    args = parse_args()
    root = args.project_root.resolve()
    manifest_path = resolve(root, args.manifest)
    fusion_root = resolve(root, args.fusion_root)
    target_root = resolve(root, args.target_root)
    training_root = resolve(root, args.training_root)
    output_root = resolve(root, args.output_root)

    if not manifest_path.is_file():
        raise FileNotFoundError(f"Manifest not found: {manifest_path}")

    with manifest_path.open("r", newline="", encoding="utf-8-sig") as f:
        all_rows = list(csv.DictReader(f))

    # Do not open test scene data. Only the actual training/validation cohort is audited.
    rows = [
        r for r in all_rows
        if str(r.get("split", "")).strip().lower() in {"train", "validation"}
        and str(r.get("paired_spatial_loss_ready", "")).strip().lower() in {"true", "1", "yes", "y"}
        and str(r.get("crop_mismatch_requires_geometry_review", "")).strip().lower() not in {"true", "1", "yes", "y"}
    ]

    synthetic = synthetic_tests()
    scene_results: list[dict[str, Any]] = []

    for row in rows:
        scene = row["scene"]
        split = row["split"].strip().lower()
        cfa = parse_cfa(row["cfa_pattern"])
        labels = cfa_labels(cfa)

        fusion_npz = fusion_root / "metadata" / scene / "fused_raw_v1.npz"
        fusion_report_path = fusion_npz.parent / "fusion_report_v1.json"
        target_npz = target_root / "metadata" / scene / "target_raw_aligned_v1.npz"
        target_report_path = target_npz.parent / "target_registration_report_v1.json"
        training_npz = training_root / split / f"{scene}.npz"

        rec: dict[str, Any] = {
            "scene": scene,
            "split": split,
            "cfa_numeric": json.dumps(cfa),
            "cfa_labels": json.dumps(labels),
            "green_1_physical_position": "",
            "green_2_physical_position": "",
            "fusion_npz_status": "MISSING",
            "target_npz_status": "MISSING",
            "fusion_channel_order": "",
            "target_channel_order": "",
            "decoder_positions_match_cfa": "NOT_CHECKED",
            "old_mapping_vs_physical": "NOT_CHECKED",
            "existing_training_sample": "MISSING",
            "saved_target_rgb_matches_old_mapping_mae": "",
            "saved_target_rgb_matches_physical_mapping_mae": "",
            "scene_verdict": "INCOMPLETE",
            "error": "",
        }

        try:
            greens = [(r, c) for r in range(2) for c in range(2) if cfa[r][c] in (1, 3)]
            rec["green_1_physical_position"] = str(greens[0])
            rec["green_2_physical_position"] = str(greens[1])

            if not fusion_npz.is_file():
                raise FileNotFoundError(f"Missing fusion NPZ: {fusion_npz}")
            if not target_npz.is_file():
                raise FileNotFoundError(f"Missing target NPZ: {target_npz}")

            with np.load(fusion_npz, allow_pickle=False) as z:
                fused = z["fused_raw"]
            with np.load(target_npz, allow_pickle=False) as z:
                packed_target = z["target_raw"].astype(np.float32, copy=False)
                target_order = [str(x) for x in z["channel_order"].tolist()]

            rec["fusion_npz_status"] = "FOUND"
            rec["target_npz_status"] = "FOUND"
            fusion_report = load_json_if_exists(fusion_report_path)
            fusion_order = fusion_report.get("channel_order") if fusion_report else None
            rec["fusion_channel_order"] = json.dumps(fusion_order)
            rec["target_channel_order"] = json.dumps(target_order)

            if fused.ndim != 3 or fused.shape[-1] != 4:
                raise ValueError(f"Bad fused shape: {fused.shape}")
            if packed_target.ndim != 3 or packed_target.shape[-1] != 4:
                raise ValueError(f"Bad target shape: {packed_target.shape}")
            if fused.shape != packed_target.shape:
                raise ValueError(f"Fusion/target shape mismatch: {fused.shape} vs {packed_target.shape}")

            report = load_json_if_exists(target_report_path)
            decoder_info = (report or {}).get("target_decoder_info", {})
            decoder_cfa = decoder_info.get("cfa_tile_labels_row_major")
            decoder_positions = decoder_info.get("canonical_positions")
            if decoder_cfa is not None:
                expected_labels = labels
                rec["decoder_positions_match_cfa"] = str(decoder_cfa == expected_labels)
            if decoder_positions is not None:
                # Decoder packs [R, first row-major G, second row-major G, B].
                expected_positions = []
                for code in (0, None, None, 2):
                    if code == 0:
                        pos = tuple((r, c) for r in range(2) for c in range(2) if cfa[r][c] == 0)[0]
                    elif code == 2:
                        pos = tuple((r, c) for r in range(2) for c in range(2) if cfa[r][c] == 2)[0]
                    else:
                        green_idx = 0 if code is None and len(expected_positions) == 1 else 1
                        pos = greens[green_idx]
                    expected_positions.append(list(pos))
                rec["decoder_positions_match_cfa"] = str(
                    [list(map(int, p)) for p in decoder_positions] == expected_positions
                )

            old_mosaic = old_training_mapping(packed_target, cfa)
            physical_mosaic = physical_row_major_mapping(packed_target, cfa)
            old_equals_physical = bool(np.array_equal(old_mosaic, physical_mosaic))
            rec["old_mapping_vs_physical"] = "SAME" if old_equals_physical else "GREEN_PLANES_SWAPPED"

            if fusion_order != EXPECTED_CHANNEL_ORDER or target_order != EXPECTED_CHANNEL_ORDER:
                rec["scene_verdict"] = "CHANNEL_ORDER_METADATA_MISMATCH"
            elif rec["decoder_positions_match_cfa"] == "False":
                rec["scene_verdict"] = "DECODER_CFA_PROVENANCE_MISMATCH"
            elif old_equals_physical:
                rec["scene_verdict"] = "OLD_MAPPING_PHYSICALLY_CONSISTENT"
            else:
                rec["scene_verdict"] = "OLD_MAPPING_SWAPS_GREEN_PLANES"

            if training_npz.is_file():
                with np.load(training_npz, allow_pickle=False) as z:
                    saved_rgb = z["target_rgb"].astype(np.float32, copy=False)
                rec["existing_training_sample"] = "FOUND"
                old_rgb = demosaic_like_training(packed_target, cfa, "old")
                physical_rgb = demosaic_like_training(packed_target, cfa, "physical_row_major")
                old_cmp = compare_arrays(saved_rgb, old_rgb)
                physical_cmp = compare_arrays(saved_rgb, physical_rgb)
                rec["saved_target_rgb_matches_old_mapping_mae"] = old_cmp["mae"]
                rec["saved_target_rgb_matches_physical_mapping_mae"] = physical_cmp["mae"]
                if old_cmp["shape_match"] == 0 or physical_cmp["shape_match"] == 0:
                    rec["scene_verdict"] += "|SAVED_RGB_SHAPE_MISMATCH"
                elif old_cmp["mae"] <= physical_cmp["mae"]:
                    rec["scene_verdict"] += "|SAVED_RGB_MATCHES_OLD_MAPPING"
                else:
                    rec["scene_verdict"] += "|SAVED_RGB_MATCHES_PHYSICAL_MAPPING"
            else:
                rec["existing_training_sample"] = "NOT_FOUND"

        except Exception as exc:
            rec["error"] = repr(exc)
            rec["scene_verdict"] = "ERROR"

        scene_results.append(rec)

    output_root.mkdir(parents=True, exist_ok=True)
    csv_path = output_root / "cfa_green_mapping_audit_v1.csv"
    json_path = output_root / "cfa_green_mapping_audit_v1.json"

    if scene_results:
        with csv_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(scene_results[0].keys()))
            writer.writeheader()
            writer.writerows(scene_results)

    verdict_counts: dict[str, int] = {}
    for rec in scene_results:
        verdict = rec["scene_verdict"].split("|")[0]
        verdict_counts[verdict] = verdict_counts.get(verdict, 0) + 1

    summary = {
        "audit": "MA-NAFNet v1 packed Bayer green-plane mapping",
        "read_only": True,
        "test_scene_data_opened": 0,
        "manifest_rows_total": len(all_rows),
        "eligible_train_validation_scenes_audited": len(scene_results),
        "split_counts": {
            split: sum(1 for r in scene_results if r["split"] == split)
            for split in ("train", "validation")
        },
        "synthetic_tests": synthetic,
        "verdict_counts": verdict_counts,
        "important_interpretation": (
            "For the actual decoder convention [R, first row-major green, second row-major green, B], "
            "the old training-data mosaic reconstruction is physically consistent only when the first "
            "row-major green lies on the red row. For the opposite Bayer orientation, it swaps the two "
            "green planes. Saved RGB comparison checks whether existing training targets were generated "
            "with the old or physical row-major mapping."
        ),
        "scene_csv": str(csv_path),
        "summary_json": str(json_path),
        "scenes": scene_results,
    }
    json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(json.dumps({k: v for k, v in summary.items() if k != "scenes"}, indent=2))
    print("\nScene-level results:")
    for rec in scene_results:
        print(
            f"{rec['split']:10s} {rec['scene']:32s} "
            f"{rec['scene_verdict']} "
            f"{('ERROR=' + rec['error']) if rec['error'] else ''}"
        )
    print(f"\nCSV : {csv_path}")
    print(f"JSON: {json_path}")


if __name__ == "__main__":
    main()
