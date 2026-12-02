"""
MA-NAFNet v1 -> Real-ESRGAN x2 inference helper.

Input:
  outputs/metadata_adaptive_pipeline_v1/inference_v1/<scene_id>/
      ma_nafnet_linear_rgb_v1.npy

Output (kept separate from the original MA-NAFNet predictions):
  outputs/metadata_adaptive_pipeline_v1/sr_x2_v1/<scene_id>/
      input_display_srgb.npy
      realesrgan_x2_srgb.npy
      realesrgan_x2.png
      sr_report.json

Important:
- MA-NAFNet output is linear camera-native RGB.
- Real-ESRGAN is a display-image super-resolution model. This script applies
  a fixed Reinhard tone map followed by sRGB encoding before SR.
- The SR output is therefore display-referred, NOT linear HDR radiance.
- Do not compare its raw pixel values directly with linear target_rgb.
  For a fair numerical comparison, transform the target with the same
  tone-map + sRGB function and compare at a common resolution.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np


PROJECT_ROOT = Path.cwd()
DEFAULT_INPUT_ROOT = (
    PROJECT_ROOT
    / "outputs"
    / "metadata_adaptive_pipeline_v1"
    / "inference_v1"
)
DEFAULT_OUTPUT_ROOT = (
    PROJECT_ROOT
    / "outputs"
    / "metadata_adaptive_pipeline_v1"
    / "sr_x2_v1"
)
PREDICTION_NAME = "ma_nafnet_linear_rgb_v1.npy"


def linear_to_srgb_display(linear_rgb: np.ndarray) -> np.ndarray:
    """Map non-negative linear RGB to display-like sRGB using fixed Reinhard."""
    x = np.asarray(linear_rgb, dtype=np.float32)
    x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
    x = np.maximum(x, 0.0)

    # Fixed, per-pixel Reinhard tone mapping. No per-image percentile scaling.
    mapped = x / (1.0 + x)

    # Standard sRGB transfer function.
    srgb = np.where(
        mapped <= 0.0031308,
        12.92 * mapped,
        1.055 * np.power(np.maximum(mapped, 0.0), 1.0 / 2.4) - 0.055,
    )
    return np.clip(srgb, 0.0, 1.0).astype(np.float32)


def load_realesrgan():
    try:
        import torch
        from basicsr.archs.rrdbnet_arch import RRDBNet
        from realesrgan import RealESRGANer
    except Exception as exc:
        raise RuntimeError(
            "Could not import Real-ESRGAN dependencies. Install and verify "
            "the compatible realesrgan/basicsr environment first. "
            f"Original import error: {exc}"
        ) from exc

    return torch, RRDBNet, RealESRGANer


def build_upsampler(weights: Path, tile: int, half: bool):
    torch, RRDBNet, RealESRGANer = load_realesrgan()

    if not weights.is_file():
        raise FileNotFoundError(
            f"Real-ESRGAN weights not found: {weights}\n"
            "Download the official RealESRGAN_x2plus.pth weights and pass "
            "their path with --weights."
        )

    model = RRDBNet(
        num_in_ch=3,
        num_out_ch=3,
        num_feat=64,
        num_block=23,
        num_grow_ch=32,
        scale=2,
    )

    use_cuda = torch.cuda.is_available()
    upsampler = RealESRGANer(
        scale=2,
        model_path=str(weights),
        model=model,
        tile=tile,
        tile_pad=10,
        pre_pad=0,
        half=bool(half and use_cuda),
        device=torch.device("cuda" if use_cuda else "cpu"),
    )
    return upsampler, torch


def process_scene(
    scene_id: str,
    input_root: Path,
    output_root: Path,
    upsampler,
) -> dict:
    source = input_root / scene_id / PREDICTION_NAME
    if not source.is_file():
        raise FileNotFoundError(f"Missing MA-NAFNet prediction: {source}")

    linear = np.load(source).astype(np.float32)
    if linear.ndim != 3 or linear.shape[-1] != 3:
        raise ValueError(
            f"{scene_id}: expected HWC RGB array, got shape {linear.shape}"
        )
    if not np.isfinite(linear).all():
        raise ValueError(f"{scene_id}: prediction contains NaN or Inf")

    display = linear_to_srgb_display(linear)

    # RealESRGANer expects uint8 BGR input and returns uint8 BGR output.
    input_bgr = np.round(display[..., ::-1] * 255.0).astype(np.uint8)

    start = time.perf_counter()
    output_bgr, _ = upsampler.enhance(input_bgr, outscale=2)
    elapsed = time.perf_counter() - start

    output_rgb = output_bgr[..., ::-1].astype(np.float32) / 255.0
    output_rgb = np.clip(output_rgb, 0.0, 1.0)

    scene_out = output_root / scene_id
    scene_out.mkdir(parents=True, exist_ok=True)

    np.save(scene_out / "input_display_srgb.npy", display.astype(np.float32))
    np.save(scene_out / "realesrgan_x2_srgb.npy", output_rgb.astype(np.float32))

    # Save PNG for easy visual inspection.
    try:
        import cv2
        cv2.imwrite(
            str(scene_out / "realesrgan_x2.png"),
            np.round(output_rgb[..., ::-1] * 255.0).astype(np.uint8),
        )
    except Exception as exc:
        raise RuntimeError(f"Could not save SR PNG for {scene_id}: {exc}") from exc

    report = {
        "scene_id": scene_id,
        "method": "Real-ESRGAN x2plus",
        "input_file": str(source),
        "input_shape_hwc": list(linear.shape),
        "output_shape_hwc": list(output_rgb.shape),
        "scale_factor": 2,
        "input_representation": "linear camera-native RGB",
        "sr_input_representation": "Reinhard-tone-mapped sRGB display image",
        "output_representation": "display-referred sRGB",
        "processing_seconds": round(elapsed, 4),
        "warning": (
            "SR output is display-referred and must not be compared directly "
            "against linear HDR target_rgb. Apply the same display transform "
            "to the reference and compare at a common resolution."
        ),
    }
    (scene_out / "sr_report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    return report


def main():
    parser = argparse.ArgumentParser(
        description="Apply Real-ESRGAN x2 to selected MA-NAFNet v1 predictions."
    )
    parser.add_argument(
        "--scenes",
        nargs="+",
        required=True,
        help="Scene IDs, e.g. scene_0001 scene_0002",
    )
    parser.add_argument("--input-root", type=Path, default=DEFAULT_INPUT_ROOT)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument(
        "--weights",
        type=Path,
        required=True,
        help="Path to official RealESRGAN_x2plus.pth weights",
    )
    parser.add_argument(
        "--tile",
        type=int,
        default=256,
        help="Tile size to limit VRAM use; use 128 or 64 if CUDA OOM occurs.",
    )
    parser.add_argument(
        "--no-half",
        action="store_true",
        help="Disable FP16 inference.",
    )
    args = parser.parse_args()

    upsampler, torch = build_upsampler(
        args.weights,
        tile=args.tile,
        half=not args.no_half,
    )

    print(f"Device: {'CUDA' if torch.cuda.is_available() else 'CPU'}")
    print(f"Input root:  {args.input_root}")
    print(f"Output root: {args.output_root}")
    print(f"Scenes: {args.scenes}")

    reports = []
    failures = []
    for scene_id in args.scenes:
        print(f"\n========== {scene_id} ==========")
        try:
            report = process_scene(
                scene_id,
                args.input_root,
                args.output_root,
                upsampler,
            )
            reports.append(report)
            print(
                f"SUCCESS: {report['input_shape_hwc']} -> "
                f"{report['output_shape_hwc']} | "
                f"{report['processing_seconds']} sec"
            )
        except Exception as exc:
            failures.append({"scene_id": scene_id, "error": str(exc)})
            print(f"FAILED: {scene_id}: {exc}", file=sys.stderr)

    args.output_root.mkdir(parents=True, exist_ok=True)
    summary = {
        "method": "Real-ESRGAN x2plus",
        "successful_scenes": len(reports),
        "failed_scenes": failures,
        "reports": reports,
    }
    (args.output_root / "sr_batch_report.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )

    print("\n========== BATCH SUMMARY ==========")
    print(f"Successful: {len(reports)} / {len(args.scenes)}")
    print(f"Failed: {len(failures)}")
    print(f"Reports saved under: {args.output_root}")


if __name__ == "__main__":
    main()
