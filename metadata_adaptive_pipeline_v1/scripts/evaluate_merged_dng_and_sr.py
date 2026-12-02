r"""
One-shot IVP evaluation: MA-NAFNet vs original Google HDR+ merged.dng,
then Real-ESRGAN x2 and a second, resolution-matched comparison.

Run from the IVP project root:
    python .\evaluate_merged_dng_and_sr.py --dataset-root "C:\Users\Naman\Documents\hdrplus_curated_subset"

Expected MA-NAFNet outputs:
outputs/metadata_adaptive_pipeline_v1/inference_v1/<scene_id>/
    ma_nafnet_linear_rgb_v1.npy

The script recursively finds each scene's merged.dng below --dataset-root.
It writes CSV + JSON reports and SR images under:
outputs/metadata_adaptive_pipeline_v1/merged_dng_evaluation_v1/

Dependencies:
    pip install numpy rawpy opencv-python scikit-image torch torchvision basicsr realesrgan

The Real-ESRGAN x2plus checkpoint is downloaded automatically if absent.

Evaluation notes:
- DNG is decoded with rawpy into linear camera-native RGB (no auto brightness,
  no gamma, no auto white balance; camera WB is disabled).
- MA-NAFNet and DNG RGB are compared after center-cropping to common dimensions
  if their dimensions differ. No geometric resizing is used for baseline.
- SR is display-referred: a fixed Reinhard tone map + sRGB transfer is applied
  before Real-ESRGAN. It is NOT linear HDR radiance.
- For post-SR metrics, the DNG-derived display reference is bicubic-upscaled
  to the SR output size. This is a resolution-matched proxy, NOT native
  high-resolution ground truth. Interpret SR metrics accordingly.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np

SCENES = [
    "0006_20160727_185921_651",
    "0039_20141009_180342_102",
    "0043_20160917_113940_016",
    "0272_20160521_145117_858",
]

WEIGHTS_URL = (
    "https://github.com/xinntao/Real-ESRGAN/releases/download/"
    "v0.2.1/RealESRGAN_x2plus.pth"
)
WEIGHTS_NAME = "RealESRGAN_x2plus.pth"
PREDICTION_NAME = "ma_nafnet_linear_rgb_v1.npy"
DATA_RANGE = 1.0


def require_imports():
    try:
        import cv2
        import rawpy
        from skimage.metrics import structural_similarity
    except Exception as exc:
        raise RuntimeError(
            "A required package is missing. Run:\n"
            "pip install numpy rawpy opencv-python scikit-image\n"
            f"Import error: {exc}"
        ) from exc
    return cv2, rawpy, structural_similarity


def find_scene_dng(dataset_root: Path, scene_id: str) -> Path:
    # First search scene-specific folders; then fall back to any matching
    # merged.dng below the dataset root.
    matches = list(dataset_root.rglob(f"{scene_id}/merged.dng"))
    if not matches:
        matches = [
            p for p in dataset_root.rglob("merged.dng")
            if scene_id in str(p)
        ]
    if not matches:
        raise FileNotFoundError(
            f"Could not find merged.dng for scene {scene_id} under {dataset_root}"
        )
    if len(matches) > 1:
        # Prefer the shortest path, normally the canonical scene folder.
        matches.sort(key=lambda p: len(str(p)))
        if len(matches) > 1 and len(str(matches[0])) == len(str(matches[1])):
            raise RuntimeError(
                f"Multiple equally plausible merged.dng files for {scene_id}: "
                + "; ".join(map(str, matches[:5]))
            )
    return matches[0]


def decode_merged_dng(path: Path, rawpy):
    with rawpy.imread(str(path)) as raw:
        rgb16 = raw.postprocess(
            demosaic_algorithm=rawpy.DemosaicAlgorithm.AHD,
            half_size=False,
            four_color_rgb=False,
            dcb_iterations=0,
            dcb_enhance=False,
            median_filter_passes=0,
            use_camera_wb=False,
            use_auto_wb=False,
            user_wb=[1.0, 1.0, 1.0, 1.0],
            output_color=rawpy.ColorSpace.raw,
            output_bps=16,
            no_auto_bright=True,
            bright=1.0,
            gamma=(1.0, 1.0),
            exp_shift=0.0,
            exp_preserve_highlights=1.0,
        )
    return rgb16.astype(np.float32) / 65535.0


def center_match(a: np.ndarray, b: np.ndarray):
    h = min(a.shape[0], b.shape[0])
    w = min(a.shape[1], b.shape[1])
    if h < 16 or w < 16:
        raise ValueError(f"Invalid common image size: {h}x{w}")
    def crop(x):
        y0 = (x.shape[0] - h) // 2
        x0 = (x.shape[1] - w) // 2
        return x[y0:y0+h, x0:x0+w, ...]
    return crop(a), crop(b), (h, w)


def metrics(pred: np.ndarray, ref: np.ndarray, structural_similarity):
    if pred.shape != ref.shape:
        raise ValueError(f"Metric arrays differ: {pred.shape} vs {ref.shape}")
    pred = np.nan_to_num(pred.astype(np.float32), nan=0, posinf=0, neginf=0)
    ref = np.nan_to_num(ref.astype(np.float32), nan=0, posinf=0, neginf=0)
    diff = pred.astype(np.float64) - ref.astype(np.float64)
    mae = float(np.mean(np.abs(diff)))
    mse = float(np.mean(diff * diff))
    rmse = float(np.sqrt(mse))
    psnr = float(20 * np.log10(DATA_RANGE / max(rmse, 1e-12)))
    ssim = float(structural_similarity(
        ref, pred, channel_axis=-1, data_range=DATA_RANGE,
        gaussian_weights=True, sigma=1.5, use_sample_covariance=False
    ))
    return {"mae": mae, "mse": mse, "rmse": rmse, "psnr_db": psnr, "ssim": ssim}


def linear_to_display_srgb(linear):
    x = np.maximum(np.nan_to_num(linear.astype(np.float32)), 0.0)
    mapped = x / (1.0 + x)  # fixed Reinhard tone map
    srgb = np.where(
        mapped <= 0.0031308,
        12.92 * mapped,
        1.055 * np.power(np.maximum(mapped, 0), 1.0 / 2.4) - 0.055
    )
    return np.clip(srgb, 0, 1).astype(np.float32)


def get_realesrgan(weights_path: Path, tile: int, no_half: bool):
    try:
        import sys
        import torch
        import torchvision.transforms.functional as tv_functional

        # Compatibility shim:
        # Older BasicSR imports rgb_to_grayscale from the removed
        # torchvision.transforms.functional_tensor module. In current
        # torchvision, that function lives in transforms.functional.
        # Register the current module under the legacy import path before
        # importing BasicSR.
        sys.modules.setdefault(
            "torchvision.transforms.functional_tensor",
            tv_functional,
        )

        from basicsr.archs.rrdbnet_arch import RRDBNet
        from realesrgan import RealESRGANer
    except Exception as exc:
        raise RuntimeError(
            "Real-ESRGAN packages could not be imported. Install compatible "
            "packages with:\n"
            "pip install torch torchvision basicsr realesrgan\n"
            f"Import error: {exc}"
        ) from exc

    if not weights_path.exists():
        weights_path.parent.mkdir(parents=True, exist_ok=True)
        print(f"Downloading Real-ESRGAN weights to {weights_path}")
        try:
            urllib.request.urlretrieve(WEIGHTS_URL, weights_path)
        except Exception:
            if weights_path.exists():
                weights_path.unlink()
            raise

    model = RRDBNet(
        num_in_ch=3, num_out_ch=3, num_feat=64,
        num_block=23, num_grow_ch=32, scale=2
    )
    cuda = torch.cuda.is_available()
    upsampler = RealESRGANer(
        scale=2, model_path=str(weights_path), model=model,
        tile=tile, tile_pad=10, pre_pad=0,
        half=(cuda and not no_half),
        device=torch.device("cuda" if cuda else "cpu")
    )
    return upsampler, torch


def apply_sr(display_rgb, upsampler, cv2):
    # RealESRGANer expects uint8 BGR.
    bgr = np.round(display_rgb[..., ::-1] * 255).astype(np.uint8)
    sr_bgr, _ = upsampler.enhance(bgr, outscale=2)
    sr_rgb = sr_bgr[..., ::-1].astype(np.float32) / 255.0
    return np.clip(sr_rgb, 0, 1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset-root", type=Path, required=True,
        help="Root directory containing the HDR+ scene folders and merged.dng files"
    )
    parser.add_argument(
        "--project-root", type=Path, default=Path.cwd(),
        help="IVP project root (default: current directory)"
    )
    parser.add_argument("--tile", type=int, default=128)
    parser.add_argument("--no-half", action="store_true")
    parser.add_argument(
        "--skip-sr", action="store_true",
        help="Only calculate baseline metrics; skip Real-ESRGAN"
    )
    parser.add_argument(
        "--weights", type=Path, default=None,
        help="Optional path for RealESRGAN_x2plus.pth"
    )
    args = parser.parse_args()

    cv2, rawpy, structural_similarity = require_imports()
    project = args.project_root.resolve()
    dataset = args.dataset_root.resolve()
    pred_root = (
        project / "outputs/metadata_adaptive_pipeline_v1/inference_v1"
    )
    out_root = (
        project / "outputs/metadata_adaptive_pipeline_v1/"
        "merged_dng_evaluation_v1"
    )
    out_root.mkdir(parents=True, exist_ok=True)

    weights = args.weights or (out_root / WEIGHTS_NAME)
    upsampler = None
    if not args.skip_sr:
        upsampler, torch = get_realesrgan(weights, args.tile, args.no_half)
        print("SR device:", "CUDA" if torch.cuda.is_available() else "CPU")

    baseline_rows = []
    sr_rows = []
    all_records = []

    for scene in SCENES:
        print(f"\n========== {scene} ==========")
        pred_path = pred_root / scene / PREDICTION_NAME
        if not pred_path.is_file():
            raise FileNotFoundError(f"Missing prediction: {pred_path}")
        dng_path = find_scene_dng(dataset, scene)

        print("Prediction:", pred_path)
        print("Reference:", dng_path)
        prediction = np.load(pred_path).astype(np.float32)
        if prediction.ndim != 3 or prediction.shape[-1] != 3:
            raise ValueError(
                f"{scene}: expected HWC RGB prediction, got {prediction.shape}"
            )

        print("Decoding merged.dng...")
        reference = decode_merged_dng(dng_path, rawpy)
        prediction_m, reference_m, common_hw = center_match(prediction, reference)
        base = metrics(prediction_m, reference_m, structural_similarity)
        base_row = {"scene_id": scene, "reference_dng": str(dng_path),
                    "common_height": common_hw[0], "common_width": common_hw[1],
                    **base}
        baseline_rows.append(base_row)
        print("Baseline (MA-NAFNet vs merged.dng):")
        for key, value in base.items():
            print(f"  {key}: {value:.8f}" if key != "psnr_db" else f"  {key}: {value:.4f}")

        record = {"scene_id": scene, "baseline": base_row}

        if upsampler is not None:
            print("Applying x2 Real-ESRGAN...")
            # Use matched prediction/reference arrays so both represent same crop.
            pred_display = linear_to_display_srgb(prediction_m)
            ref_display = linear_to_display_srgb(reference_m)

            t0 = time.perf_counter()
            sr_display = apply_sr(pred_display, upsampler, cv2)
            elapsed = time.perf_counter() - t0

            # For a fair same-size comparison, bicubic-upscale the DNG-derived
            # display reference to SR output dimensions.
            target_h, target_w = sr_display.shape[:2]
            ref_up = cv2.resize(
                ref_display, (target_w, target_h), interpolation=cv2.INTER_CUBIC
            )
            ref_up = np.clip(ref_up, 0, 1)
            sr_metric = metrics(sr_display, ref_up, structural_similarity)

            scene_out = out_root / scene
            scene_out.mkdir(parents=True, exist_ok=True)
            np.save(scene_out / "realesrgan_x2_display_srgb.npy", sr_display)
            cv2.imwrite(
                str(scene_out / "realesrgan_x2_display_srgb.png"),
                np.round(sr_display[..., ::-1] * 255).astype(np.uint8)
            )
            cv2.imwrite(
                str(scene_out / "merged_dng_reference_bicubic_x2.png"),
                np.round(ref_up[..., ::-1] * 255).astype(np.uint8)
            )
            sr_row = {
                "scene_id": scene,
                "reference": "tone-mapped merged.dng, bicubic-upscaled x2",
                "height": target_h, "width": target_w,
                "sr_seconds": elapsed,
                **sr_metric
            }
            sr_rows.append(sr_row)
            record["sr"] = sr_row
            print("Post-SR (SR output vs bicubic x2 DNG reference):")
            for key, value in sr_metric.items():
                print(f"  {key}: {value:.8f}" if key != "psnr_db" else f"  {key}: {value:.4f}")
            print(f"  SR time: {elapsed:.2f} sec")

        all_records.append(record)

    def write_csv(path, rows):
        if not rows:
            return
        with path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

    def macro(rows):
        names = ["mae", "mse", "rmse", "psnr_db", "ssim"]
        return {k: float(np.mean([r[k] for r in rows])) for k in names}

    report = {
        "scenes": SCENES,
        "checkpoint_epoch": 47,
        "baseline_reference": "original dataset merged.dng decoded by rawpy",
        "baseline_decode": (
            "AHD demosaic; linear gamma; no auto brightness; no camera/auto WB; "
            "raw camera color space"
        ),
        "baseline_alignment": "center crop to common H/W; no resizing",
        "baseline_metrics_macro_average": macro(baseline_rows),
        "baseline_per_scene": baseline_rows,
        "sr_method": None if args.skip_sr else "Real-ESRGAN x2plus",
        "sr_reference_note": (
            "For post-SR metrics, the tone-mapped DNG reference is bicubic "
            "upscaled x2 to match SR output dimensions. This is a proxy, not "
            "native high-resolution ground truth."
        ),
        "sr_metrics_macro_average": None if not sr_rows else macro(sr_rows),
        "sr_per_scene": sr_rows,
        "records": all_records,
    }
    (out_root / "merged_dng_and_sr_metrics.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    write_csv(out_root / "baseline_vs_merged_dng.csv", baseline_rows)
    write_csv(out_root / "sr_vs_bicubic_merged_dng_x2.csv", sr_rows)

    print("\n========== FOUR-SCENE BASELINE MACRO AVERAGE ==========")
    for k, v in macro(baseline_rows).items():
        print(f"{k}: {v:.8f}" if k != "psnr_db" else f"{k}: {v:.4f} dB")
    if sr_rows:
        print("\n========== FOUR-SCENE POST-SR MACRO AVERAGE ==========")
        for k, v in macro(sr_rows).items():
            print(f"{k}: {v:.8f}" if k != "psnr_db" else f"{k}: {v:.4f} dB")

    print("\nReports saved to:", out_root)
    print("NOTE: Baseline and SR metrics use different representations/resolutions;")
    print("do not interpret their raw numerical difference as a pure SR gain.")


if __name__ == "__main__":
    main()
