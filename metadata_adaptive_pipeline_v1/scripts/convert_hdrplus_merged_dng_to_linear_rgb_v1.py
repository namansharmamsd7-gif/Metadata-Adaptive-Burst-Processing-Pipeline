#!/usr/bin/env python3
"""
Convert one HDR+ 2017 merged.dng Bayer CFA reference into linear camera-native
RGB using the same packed-plane normalization and OpenCV bilinear demosaicing
convention used by MA-NAFNet v1 target preparation.

This script does NOT touch the MA-NAFNet prediction. It does not apply white
balance, a camera color matrix, tone mapping, gamma, clipping, or JPEG encoding.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import rawpy


CHANNELS = ["R", "G_on_R_row", "G_on_B_row", "B"]


def decode_pack_dng(path: Path):
    with rawpy.imread(str(path)) as raw:
        mosaic = raw.raw_image_visible.copy()
        colors = raw.raw_colors_visible.copy()
        if mosaic.shape != colors.shape:
            raise RuntimeError("RAW mosaic and color-map shapes differ")

        tile = colors[:2, :2]
        desc = raw.color_desc.decode("ascii", errors="ignore")
        labels = []
        for y in range(2):
            for x in range(2):
                idx = int(tile[y, x])
                labels.append(desc[idx].upper() if idx < len(desc) else "?")

        positions = {(y, x): labels[y * 2 + x] for y in range(2) for x in range(2)}
        red = [p for p, label in positions.items() if label == "R"]
        blue = [p for p, label in positions.items() if label == "B"]
        greens = [p for p, label in positions.items() if label == "G"]
        if len(red) != 1 or len(blue) != 1 or len(greens) != 2:
            raise RuntimeError(f"Unsupported Bayer tile: {positions}, desc={desc!r}")

        ordered = [red[0], sorted(greens)[0], sorted(greens)[1], blue[0]]
        black_levels = list(raw.black_level_per_channel)
        white = float(raw.white_level)

        normalized = np.zeros(mosaic.shape, dtype=np.float32)
        valid = (mosaic > 0) & (mosaic < white) & np.isfinite(mosaic)
        for y in range(2):
            for x in range(2):
                channel_idx = int(tile[y, x])
                black = (
                    float(black_levels[channel_idx])
                    if channel_idx < len(black_levels)
                    else float(np.min(black_levels))
                )
                plane = mosaic[y::2, x::2].astype(np.float32)
                normalized[y::2, x::2] = np.clip(
                    (plane - black) / max(white - black, 1.0), 0.0, 1.0
                )

        packed = np.stack(
            [normalized[y::2, x::2] for y, x in ordered], axis=-1
        ).astype(np.float32)

        metadata = {
            "raw_visible_shape_hw": list(mosaic.shape),
            "cfa_tile_labels": [[labels[0], labels[1]], [labels[2], labels[3]]],
            "packed_channel_order": CHANNELS,
            "black_level_per_channel": [float(v) for v in black_levels],
            "white_level": white,
            "raw_pattern": np.asarray(raw.raw_pattern).tolist(),
            "color_desc": desc,
        }

    return packed, metadata


def packed_to_mosaic(packed: np.ndarray, cfa_labels):
    h, w, c = packed.shape
    if c != 4:
        raise ValueError(f"Expected 4 packed channels, got {packed.shape}")

    mosaic = np.empty((2 * h, 2 * w), dtype=np.float32)
    for y in range(2):
        for x in range(2):
            label = cfa_labels[y][x]
            if label == "R":
                plane = 0
            elif label == "B":
                plane = 3
            elif label == "G":
                # The two green planes are ordered by row-major sensor position.
                green_positions = [(yy, xx) for yy in range(2) for xx in range(2)
                                   if cfa_labels[yy][xx] == "G"]
                plane = 1 if (y, x) == green_positions[0] else 2
            else:
                raise ValueError(f"Unexpected CFA label {label!r}")
            mosaic[y::2, x::2] = packed[..., plane]

    top = cfa_labels[0]
    key = "".join("R" if v == "R" else "B" if v == "B" else "G" for v in top)
    if key not in {"BG", "GB", "RG", "GR"}:
        raise ValueError(f"Unsupported Bayer row key {key}")
    return mosaic, key


def demosaic_using_training_convention(packed, cfa_labels):
    mosaic, key = packed_to_mosaic(packed, cfa_labels)
    if not np.isfinite(mosaic).all():
        raise ValueError("Non-finite values in reference mosaic")

    lo = float(mosaic.min())
    hi = float(mosaic.max())
    if not np.isfinite(lo + hi) or hi <= lo:
        raise ValueError(f"Degenerate mosaic range [{lo}, {hi}]")

    # Same affine uint16 bridge used in training-data target construction.
    scale = 65535.0 / (hi - lo)
    encoded = np.rint(np.clip((mosaic - lo) * scale, 0, 65535)).astype(np.uint16)
    code = getattr(cv2, f"COLOR_Bayer{key}2BGR")
    rgb = cv2.cvtColor(encoded, code).astype(np.float32) / scale + lo

    expected = (packed.shape[0] * 2, packed.shape[1] * 2, 3)
    if rgb.shape != expected:
        raise RuntimeError(f"Unexpected RGB shape {rgb.shape}, expected {expected}")
    return np.ascontiguousarray(rgb, dtype=np.float32), {"mosaic_min": lo, "mosaic_max": hi,
                                                          "opencv_bayer_code": f"COLOR_Bayer{key}2BGR"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--merged-dng", required=True, type=Path)
    ap.add_argument("--output-npy", required=True, type=Path)
    ap.add_argument("--report-json", required=True, type=Path)
    args = ap.parse_args()

    if not args.merged_dng.is_file():
        raise FileNotFoundError(args.merged_dng)

    packed, raw_info = decode_pack_dng(args.merged_dng)
    rgb, demosaic_info = demosaic_using_training_convention(
        packed, raw_info["cfa_tile_labels"]
    )

    args.output_npy.parent.mkdir(parents=True, exist_ok=True)
    args.report_json.parent.mkdir(parents=True, exist_ok=True)
    np.save(args.output_npy, rgb)

    report = {
        "status": "success",
        "input_dng": str(args.merged_dng.resolve()),
        "output_npy": str(args.output_npy.resolve()),
        "representation": "linear_camera_native_RGB",
        "conversion": "rawpy visible Bayer decode -> same per-CFA black/white normalization as alignment -> semantic packed planes -> OpenCV bilinear demosaic using MA-NAFNet target-preparation convention",
        "raw": raw_info,
        "demosaic": demosaic_info,
        "output": {
            "shape_hwc": list(rgb.shape),
            "dtype": str(rgb.dtype),
            "min": float(rgb.min()),
            "max": float(rgb.max()),
            "fraction_below_zero": float(np.mean(rgb < 0)),
            "fraction_above_one": float(np.mean(rgb > 1)),
        },
        "postprocessing": {
            "white_balance": False,
            "color_matrix": False,
            "tone_mapping": False,
            "gamma": False,
            "clipping_rgb": False,
            "jpeg": False,
        },
        "warning": "This creates an RGB comparison reference, not ground-truth colorimetric RGB. Confirm that merged.dng is in the same spatial reference coordinates as the MA-NAFNet input before computing pixelwise metrics."
    }
    args.report_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
