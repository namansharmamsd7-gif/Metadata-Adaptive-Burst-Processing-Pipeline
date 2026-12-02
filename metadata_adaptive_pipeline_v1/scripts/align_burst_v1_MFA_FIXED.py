#!/usr/bin/env python3
"""
Metadata-adaptive RAW burst alignment v1.

This is a scene-at-a-time smoke-test implementation. It:
- joins the canonical frame metadata and scene split manifest;
- retains the official reference and computes a metadata-ranked candidate;
- decodes DNG Bayer data with rawpy and packs canonical [R, G_top, G_bottom, B];
- estimates global translation on the average green plane;
- conditionally estimates dense optical flow when phase correlation is unreliable;
- applies the same geometric map to all four Bayer planes;
- writes validity/confidence masks and frame-level diagnostics.

Important: metadata ranks candidate references and records reliability. Pixel motion
is always estimated from image content, never inferred from metadata.
"""

from __future__ import annotations

import argparse
import ast
import csv
import json
import math
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
import rawpy


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Align one metadata-adaptive RAW burst.")
    p.add_argument("--dataset-root", type=Path, required=True,
                   help="HDR+ dataset root containing bursts/<scene>/payload_Nxxx.dng")
    p.add_argument("--metadata-csv", type=Path, required=True)
    p.add_argument("--split-manifest", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--scene", required=True)
    p.add_argument("--reference-policy", choices=("official", "metadata"), default="official")
    p.add_argument("--flow-scale", type=float, default=0.5,
                   help="Scale for dense-flow estimation; 0.5 reduces memory.")
    p.add_argument("--phase-response-threshold", type=float, default=0.20)
    p.add_argument("--max-global-shift", type=float, default=24.0,
                   help="Maximum accepted global shift in flow-resolution pixels.")
    p.add_argument("--fb-threshold", type=float, default=1.5,
                   help="Forward-backward consistency threshold in flow-resolution pixels.")
    p.add_argument("--force-dense", action="store_true")
    return p.parse_args()


def parse_vector(value: Any) -> list[float] | None:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return None
    if isinstance(value, (list, tuple, np.ndarray)):
        vals = [float(x) for x in value]
    else:
        s = str(value).strip()
        if not s:
            return None
        try:
            obj = ast.literal_eval(s)
            if isinstance(obj, (list, tuple)):
                vals = [float(x) for x in obj]
            else:
                vals = [float(x) for x in s.replace(",", " ").split()]
        except Exception:
            try:
                vals = [float(x) for x in s.replace(",", " ").split()]
            except Exception:
                return None
    return vals if vals else None


def truthy(value: Any) -> bool:
    return str(value).strip().lower() in {"1", "true", "yes", "y"}


def finite_positive(value: Any) -> float | None:
    try:
        x = float(value)
        return x if np.isfinite(x) and x > 0 else None
    except Exception:
        return None


def reference_metadata_score(
    row: pd.Series, all_have_noise: bool, burst_length: int
) -> tuple:
    """Return a deterministic lexicographic metadata heuristic; lower is better.

    This is an experimental selector, not a learned or validated quality model.
    NoiseProfile's six coefficients are retained as provided by ExifTool. Their
    arithmetic mean is used only as a coarse within-burst ranking proxy; it is
    not claimed to be a physically calibrated noise estimate.
    """
    exposure = finite_positive(row.get("exposure_time_s"))
    iso = finite_positive(row.get("iso_speed"))
    noise = parse_vector(row.get("noise_profile_values"))
    conflict = str(row.get("exposure_time_s_status", "")).strip().lower().endswith("conflict")

    metadata_complete = int(exposure is not None and iso is not None)
    conflict_penalty = int(conflict)
    if all_have_noise and noise is not None and len(noise) == 6:
        noise_proxy = float(np.mean(noise))
        noise_source_penalty = 0
        noise_source = "noise_profile_six_coefficient_mean_proxy"
    elif iso is not None:
        noise_proxy = float(iso)
        noise_source_penalty = 1
        noise_source = "iso_fallback_proxy"
    else:
        noise_proxy = float("inf")
        noise_source_penalty = 2
        noise_source = "unavailable"

    # frame_position=0.0 is valid. Do not use finite_positive(), which rejects it.
    frame_index = int(row["frame_index"])
    position_value = row.get("frame_position")
    try:
        position = float(position_value)
        position_is_valid = np.isfinite(position) and 0.0 <= position <= 1.0
    except (TypeError, ValueError):
        position_is_valid = False
        position = float("nan")
    if position_is_valid:
        normalized_position = position
    else:
        normalized_position = (
            frame_index / max(int(burst_length) - 1, 1)
        )
    centre_penalty = abs(normalized_position - 0.5)

    score = (
        conflict_penalty,
        -metadata_complete,
        noise_source_penalty,
        noise_proxy,
        centre_penalty,
        frame_index,
    )
    details = {
        "conflict_penalty": conflict_penalty,
        "metadata_complete_exposure_and_iso": metadata_complete,
        "noise_source_penalty": noise_source_penalty,
        "noise_source": noise_source,
        "noise_proxy": noise_proxy,
        "normalized_frame_position": normalized_position,
        "centre_penalty": centre_penalty,
        "frame_index_tiebreak": frame_index,
    }
    return score, details


def load_burst_metadata(metadata_csv: Path, manifest_csv: Path, scene: str):
    metadata = pd.read_csv(metadata_csv, dtype={"scene_id": str, "frame_id": str})
    manifest = pd.read_csv(manifest_csv, dtype={"scene": str})
    m = metadata[metadata["scene_id"] == scene].copy()
    s = manifest[manifest["scene"] == scene].copy()
    if m.empty:
        raise RuntimeError(f"Scene not found in canonical metadata: {scene}")
    if len(s) != 1:
        raise RuntimeError(f"Expected exactly one manifest row for {scene}, found {len(s)}")
    m["frame_index"] = pd.to_numeric(m["frame_index"], errors="raise").astype(int)
    m = m.sort_values("frame_index").reset_index(drop=True)
    expected = int(s.iloc[0]["burst_length"])
    if len(m) != expected:
        raise RuntimeError(f"Manifest expects {expected} frames, metadata has {len(m)}")
    indices = m["frame_index"].tolist()
    if indices != list(range(expected)):
        raise RuntimeError(f"Non-contiguous frame indices for {scene}: {indices}")
    return m, s.iloc[0]


def decode_pack_dng(path: Path) -> tuple[np.ndarray, np.ndarray, dict]:
    if not path.exists():
        raise FileNotFoundError(path)
    with rawpy.imread(str(path)) as raw:
        mosaic = raw.raw_image_visible.copy()
        colors = raw.raw_colors_visible.copy()
        if mosaic.shape != colors.shape:
            raise RuntimeError(f"RAW/color-map shape mismatch in {path.name}")
        tile = colors[:2, :2]
        desc = raw.color_desc.decode("ascii", errors="ignore")
        labels = []
        for y in range(2):
            for x in range(2):
                idx = int(tile[y, x])
                labels.append(desc[idx].upper() if idx < len(desc) else "?")
        positions = {(y, x): labels[y * 2 + x] for y in range(2) for x in range(2)}
        red = [pos for pos, label in positions.items() if label == "R"]
        blue = [pos for pos, label in positions.items() if label == "B"]
        greens = [pos for pos, label in positions.items() if label == "G"]
        if len(red) != 1 or len(blue) != 1 or len(greens) != 2:
            raise RuntimeError(f"Unsupported Bayer tile {positions} ({desc}) in {path.name}")
        ordered = [red[0], sorted(greens)[0], sorted(greens)[1], blue[0]]

        black_levels = list(raw.black_level_per_channel)
        white = float(raw.white_level)
        normalized = np.zeros(mosaic.shape, dtype=np.float32)
        valid = (mosaic > 0) & (mosaic < white) & np.isfinite(mosaic)
        for y in range(2):
            for x in range(2):
                channel_idx = int(tile[y, x])
                black = float(black_levels[channel_idx]) if channel_idx < len(black_levels) else float(np.min(black_levels))
                plane = mosaic[y::2, x::2].astype(np.float32)
                denom = max(white - black, 1.0)
                normalized[y::2, x::2] = np.clip((plane - black) / denom, 0.0, 1.0)

        packed = np.stack(
            [normalized[y::2, x::2] for y, x in ordered], axis=-1
        ).astype(np.float32)
        packed_valid = np.stack(
            [valid[y::2, x::2] for y, x in ordered], axis=-1
        )
        info = {
            "raw_shape": list(mosaic.shape),
            "packed_shape": list(packed.shape),
            "cfa_tile_labels_row_major": labels,
            "canonical_positions": [list(x) for x in ordered],
            "black_level_per_channel": [float(x) for x in black_levels],
            "white_level": white,
            "invalid_raw_pixel_count": int((~valid).sum()),
        }
    return packed, packed_valid, info


def green_luma(packed: np.ndarray) -> np.ndarray:
    g = 0.5 * (packed[..., 1] + packed[..., 2])
    # Robust percentile normalization improves correlation under exposure changes.
    lo, hi = np.percentile(g, [1.0, 99.0])
    if not np.isfinite(lo + hi) or hi <= lo:
        return np.zeros(g.shape, np.float32)
    return np.clip((g - lo) / (hi - lo), 0, 1).astype(np.float32)


def resize_flow(flow: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    h, w = shape
    old_h, old_w = flow.shape[:2]
    out = cv2.resize(flow, (w, h), interpolation=cv2.INTER_LINEAR)
    out[..., 0] *= w / old_w
    out[..., 1] *= h / old_h
    return out


def warp_translation(image: np.ndarray, dx: float, dy: float,
                     interpolation: int = cv2.INTER_LINEAR) -> tuple[np.ndarray, np.ndarray]:
    h, w = image.shape[:2]
    matrix = np.array([[1, 0, -dx], [0, 1, -dy]], dtype=np.float32)
    warped = cv2.warpAffine(image, matrix, (w, h), flags=interpolation,
                            borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    ones = np.ones((h, w), dtype=np.uint8)
    mask = cv2.warpAffine(ones, matrix, (w, h), flags=cv2.INTER_NEAREST,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=0) > 0
    return warped, mask


def dense_inverse_map(ref: np.ndarray, moving: np.ndarray, scale: float,
                      fb_threshold: float):
    h, w = ref.shape
    sh, sw = max(32, int(round(h * scale))), max(32, int(round(w * scale)))
    r = cv2.resize(ref, (sw, sh), interpolation=cv2.INTER_AREA)
    m = cv2.resize(moving, (sw, sh), interpolation=cv2.INTER_AREA)
    # Flow maps each reference pixel to its corresponding source coordinate in moving.
    fwd = cv2.calcOpticalFlowFarneback(r, m, None, 0.5, 3, 21, 3, 5, 1.2, 0)
    bwd = cv2.calcOpticalFlowFarneback(m, r, None, 0.5, 3, 21, 3, 5, 1.2, 0)
    yy, xx = np.mgrid[0:sh, 0:sw].astype(np.float32)
    map_x = xx + fwd[..., 0]
    map_y = yy + fwd[..., 1]
    bwd_at = cv2.remap(bwd, map_x, map_y, cv2.INTER_LINEAR,
                       borderMode=cv2.BORDER_CONSTANT, borderValue=1e6)
    fb = np.sqrt(np.sum((fwd + bwd_at) ** 2, axis=-1))
    inside = (map_x >= 0) & (map_x < sw - 1) & (map_y >= 0) & (map_y < sh - 1)
    confidence = np.exp(-np.minimum(fb, 50.0)).astype(np.float32)
    good = inside & (fb <= fb_threshold)

    full_flow = resize_flow(fwd, (h, w))
    yyf, xxf = np.mgrid[0:h, 0:w].astype(np.float32)
    full_map_x = xxf + full_flow[..., 0]
    full_map_y = yyf + full_flow[..., 1]
    good_full = cv2.resize(good.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0
    conf_full = cv2.resize(confidence, (w, h), interpolation=cv2.INTER_LINEAR)
    return full_map_x, full_map_y, good_full, conf_full, {
        "flow_scale": scale,
        "fb_consistent_fraction": float(good.mean()),
        "fb_error_median": float(np.median(fb[np.isfinite(fb)])),
        "flow_resolution": [sh, sw],
    }


def main() -> int:
    args = parse_args()
    if not (0.1 <= args.flow_scale <= 1.0):
        raise ValueError("--flow-scale must be between 0.1 and 1.0")
    cv2.setNumThreads(2)

    metadata, manifest = load_burst_metadata(args.metadata_csv, args.split_manifest, args.scene)
    split = str(manifest["split"]).lower()
    official_file = str(manifest["reference_file"])
    official_index = int(manifest["reference_index_20171023"])

    all_have_noise = all(
        (lambda v: v is not None and len(v) == 6)(parse_vector(v))
        for v in metadata["noise_profile_values"]
    )
    ranked = []
    for _, row in metadata.iterrows():
        score, score_details = reference_metadata_score(row, all_have_noise, len(metadata))
        ranked.append((score, score_details, row))
    ranked.sort(key=lambda item: item[0])
    candidate_score, candidate_score_details, candidate = ranked[0]
    candidate_file = str(candidate["raw_filename"])
    candidate_index = int(candidate["frame_index"])
    ranking_rows = []
    for rank, (score, details, row) in enumerate(ranked, start=1):
        ranking_rows.append({
            "scene_id": args.scene,
            "rank": rank,
            "frame_index": int(row["frame_index"]),
            "raw_filename": str(row["raw_filename"]),
            "is_metadata_candidate": rank == 1,
            "exposure_time_s": row.get("exposure_time_s"),
            "exposure_time_s_status": row.get("exposure_time_s_status"),
            "iso_speed": row.get("iso_speed"),
            "noise_profile_status": row.get("noise_profile_status"),
            "noise_profile_values": row.get("noise_profile_values"),
            **details,
            "score_tuple": repr(score),
        })

    if args.reference_policy == "metadata":
        selected_file, selected_index = candidate_file, candidate_index
    else:
        selected_file, selected_index = official_file, official_index

    if selected_index < 0 or selected_index >= len(metadata):
        raise RuntimeError("Selected reference index outside burst")
    actual_selected_file = str(metadata.iloc[selected_index]["raw_filename"])
    if actual_selected_file != selected_file:
        raise RuntimeError(
            f"Manifest/reference mismatch: index {selected_index} maps to "
            f"{actual_selected_file}, not {selected_file}"
        )

    decoded = []
    decode_info = []
    for _, row in metadata.iterrows():
        path = args.dataset_root / "bursts" / args.scene / str(row["raw_filename"])
        packed, valid, info = decode_pack_dng(path)
        decoded.append((packed, valid))
        decode_info.append(info)

    ref, ref_valid = decoded[selected_index]
    h, w = ref.shape[:2]
    if any(x[0].shape != ref.shape for x in decoded):
        raise RuntimeError("Packed RAW dimensions differ within burst; geometry review required")

    ref_green = green_luma(ref)
    aligned, valid_masks, confidence_maps = [], [], []
    diagnostics = []

    for i, (packed, valid) in enumerate(decoded):
        moving_green = green_luma(packed)
        if i == selected_index:
            aligned.append(packed)
            valid_masks.append(valid.all(axis=-1) & ref_valid.all(axis=-1))
            confidence_maps.append(np.ones((h, w), np.float32))
            diagnostics.append({
                "frame_index": i, "raw_filename": str(metadata.iloc[i]["raw_filename"]),
                "is_selected_reference": True, "alignment_method": "identity",
                "phase_response": 1.0, "global_dx_flow_scale_px": 0.0,
                "global_dy_flow_scale_px": 0.0, "valid_fraction": float(valid_masks[-1].mean()),
                "fb_consistent_fraction": 1.0, "status": "REFERENCE",
            })
            continue

        # Estimate translation at the same reduced resolution used by dense flow.
        sh, sw = max(32, int(round(h * args.flow_scale))), max(32, int(round(w * args.flow_scale)))
        r_small = cv2.resize(ref_green, (sw, sh), interpolation=cv2.INTER_AREA)
        m_small = cv2.resize(moving_green, (sw, sh), interpolation=cv2.INTER_AREA)
        (dx, dy), response = cv2.phaseCorrelate(r_small, m_small)
        use_dense = (args.force_dense or response < args.phase_response_threshold
                     or math.hypot(dx, dy) > args.max_global_shift)

        if use_dense:
            map_x, map_y, flow_good, flow_conf, flow_stats = dense_inverse_map(
                ref_green, moving_green, args.flow_scale, args.fb_threshold
            )
            warped = np.stack([
                cv2.remap(packed[..., c], map_x, map_y, cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=0)
                for c in range(4)
            ], axis=-1)
            warped_valid = np.stack([
                cv2.remap(valid[..., c].astype(np.uint8), map_x, map_y,
                          cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT,
                          borderValue=0) > 0
                for c in range(4)
            ], axis=-1)
            geometric_valid = flow_good
            confidence = flow_conf * geometric_valid.astype(np.float32)
            method = "dense_farneback_fb"
            dx_full, dy_full = float("nan"), float("nan")
        else:
            # phaseCorrelate(ref, moving) returns moving displacement relative to ref.
            # Apply its negative to bring moving into reference coordinates.
            dx_full, dy_full = float(dx / args.flow_scale), float(dy / args.flow_scale)
            warped = np.stack([
                warp_translation(packed[..., c], dx_full, dy_full)[0]
                for c in range(4)
            ], axis=-1)
            warped_valid = np.stack([
                warp_translation(valid[..., c].astype(np.uint8), dx_full, dy_full,
                                 interpolation=cv2.INTER_NEAREST)[0] > 0
                for c in range(4)
            ], axis=-1)
            _, geometric_valid = warp_translation(np.ones((h, w), np.uint8), dx_full, dy_full)
            confidence = np.full((h, w), float(np.clip(response, 0, 1)), np.float32)
            confidence *= geometric_valid.astype(np.float32)
            flow_stats = {"fb_consistent_fraction": float("nan"), "fb_error_median": float("nan")}
            method = "global_phase_translation"

        final_valid = warped_valid.all(axis=-1) & ref_valid.all(axis=-1) & geometric_valid
        aligned.append(warped.astype(np.float32))
        valid_masks.append(final_valid)
        confidence_maps.append(confidence.astype(np.float32))
        diagnostics.append({
            "frame_index": i, "raw_filename": str(metadata.iloc[i]["raw_filename"]),
            "is_selected_reference": False, "alignment_method": method,
            "phase_response": float(response),
            "global_dx_flow_scale_px": float(dx), "global_dy_flow_scale_px": float(dy),
            "global_dx_packed_px": dx_full, "global_dy_packed_px": dy_full,
            "valid_fraction": float(final_valid.mean()),
            "fb_consistent_fraction": flow_stats.get("fb_consistent_fraction", float("nan")),
            "fb_error_median": flow_stats.get("fb_error_median", float("nan")),
            "status": "OK" if final_valid.mean() > 0.25 else "LOW_VALID_OVERLAP",
        })

    args.output_dir.mkdir(parents=True, exist_ok=True)
    scene_dir = args.output_dir / args.scene
    scene_dir.mkdir(parents=True, exist_ok=True)

    np.savez_compressed(
        scene_dir / "aligned_burst_v1.npz",
        aligned_burst=np.asarray(aligned, dtype=np.float16),
        valid_mask=np.asarray(valid_masks, dtype=np.uint8),
        confidence=np.asarray(confidence_maps, dtype=np.float16),
        selected_reference_index=np.int32(selected_index),
        official_reference_index=np.int32(official_index),
    )

    for i, row in enumerate(diagnostics):
        row["scene_id"] = args.scene
        row["split"] = split
        row["official_reference_index"] = official_index
        row["official_reference_file"] = official_file
        row["metadata_candidate_index"] = candidate_index
        row["metadata_candidate_file"] = candidate_file
        row["selected_reference_index"] = selected_index
        row["selected_reference_file"] = selected_file
    pd.DataFrame(diagnostics).to_csv(scene_dir / "alignment_frame_diagnostics_v1.csv", index=False)
    pd.DataFrame(ranking_rows).to_csv(
        scene_dir / "metadata_reference_ranking_v1.csv", index=False
    )

    safe_candidate_score = {
        key: (value if not isinstance(value, float) or np.isfinite(value) else None)
        for key, value in candidate_score_details.items()
    }
    report = {
        "pipeline": "metadata_adaptive_pipeline_v1",
        "script_version": "align_burst_v1.1.0",
        "scene_id": args.scene,
        "split": split,
        "burst_length": len(metadata),
        "official_reference": {"index": official_index, "file": official_file},
        "metadata_candidate": {"index": candidate_index, "file": candidate_file},
        "metadata_reference_heuristic": {
            "version": "metadata_reference_heuristic_v1.1",
            "candidate_score_details": safe_candidate_score,
            "lexicographic_score_order": [
                "prefer no exposure metadata conflict",
                "prefer valid exposure and ISO metadata",
                "prefer NoiseProfile proxy when all frames have six coefficients; otherwise ISO fallback",
                "prefer lower proxy value",
                "prefer frame nearer burst temporal centre",
                "prefer lower frame index as final deterministic tie-break",
            ],
            "caveat": (
                "Experimental heuristic, not a validated reference-quality model. "
                "The mean of six NoiseProfile coefficients is only a coarse ranking proxy; "
                "the coefficients' physical interpretation has not been independently validated."
            ),
        },
        "selected_reference": {"policy": args.reference_policy, "index": selected_index, "file": selected_file},
        "all_frames_have_noise_profile": all_have_noise,
        "packed_shape": list(ref.shape),
        "canonical_channel_order": ["R", "G_on_R_row", "G_on_B_row", "B"],
        "decode_info": decode_info,
        "alignment_methods": {k: sum(d["alignment_method"] == k for d in diagnostics)
                              for k in sorted({d["alignment_method"] for d in diagnostics})},
        "mean_valid_fraction": float(np.mean([d["valid_fraction"] for d in diagnostics])),
        "outputs": ["aligned_burst_v1.npz", "alignment_frame_diagnostics_v1.csv",
                    "metadata_reference_ranking_v1.csv", "alignment_report_v1.json"],
        "warning": (
            "Smoke-test output only. Inspect diagnostics and overlays before scaling. "
            "Dense flow and phase-correlation directions must be visually validated."
        ),
    }
    (scene_dir / "alignment_report_v1.json").write_text(
        json.dumps(report, indent=2, allow_nan=False, default=str), encoding="utf-8"
    )
    print(json.dumps({
        "scene": args.scene, "split": split, "frames": len(metadata),
        "official_reference": report["official_reference"],
        "metadata_candidate": report["metadata_candidate"],
        "selected_reference": report["selected_reference"],
        "methods": report["alignment_methods"],
        "mean_valid_fraction": report["mean_valid_fraction"],
        "output_dir": str(scene_dir),
    }, indent=2))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise
