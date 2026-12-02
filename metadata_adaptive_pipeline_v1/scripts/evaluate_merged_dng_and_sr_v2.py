#!/usr/bin/env python3
r"""Evaluate four MA-NAFNet outputs against their original HDR+ 2017 merged.dng.

This script follows the project's own DNG supervision path:
  1. Resolve the exact results_20171023/<scene>/merged.dng from the scene manifest.
  2. Decode Bayer RAW with the project's align_burst_v1 decoder.
  3. Register merged.dng from the official reference frame into the metadata-
     selected reference coordinates using the same dense inverse-flow method as
     prepare_supervision_targets_batch_v1.py.
  4. Apply the same approximate exposure_time_s * ISO reference scaling used by
     apply_supervision_reference_exposure_scale_v1.py. If metadata is absent and
     the two references differ, retain scale 1.0 but flag that scene as
     radiometrically unresolved.
  5. Reconstruct the Bayer mosaic using the row-major green-plane convention in
     convert_hdrplus_merged_dng_to_linear_rgb_v1.py, then OpenCV Bayer-demosaic.
  6. Calculate masked linear-RGB metrics against MA-NAFNet output.
  7. Apply the same Reinhard + sRGB display transform used by the project's
     Real-ESRGAN helper; run Real-ESRGAN x2; compare the x2 result after reducing
     it back to native resolution against the same DNG-derived display reference.

The post-SR native-resolution metrics measure reference consistency after SR
and downsampling. They are NOT a measurement of true high-resolution accuracy,
because the dataset merged.dng reference is only available at native resolution.

Run from the IVP project root, or pass --project-root explicitly:
  python .\metadata_adaptive_pipeline_v1\scripts\evaluate_merged_dng_and_sr_v2.py \
    --dataset-root "C:\Users\Naman\Documents\hdrplus_curated_subset" --tile 64
"""
from __future__ import annotations

import argparse
import csv
import importlib
import json
import math
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
from skimage.metrics import structural_similarity

SCENES = [
    "0006_20160727_185921_651",
    "0039_20141009_180342_102",
    "0043_20160917_113940_016",
    "0272_20160521_145117_858",
]
PREDICTION_NAME = "ma_nafnet_linear_rgb_v1.npy"
CHANNEL_ORDER = ["R", "G_on_R_row", "G_on_B_row", "B"]
DATA_RANGE = 1.0
WEIGHTS_URL = (
    "https://github.com/xinntao/Real-ESRGAN/releases/download/"
    "v0.2.1/RealESRGAN_x2plus.pth"
)
WEIGHTS_NAME = "RealESRGAN_x2plus.pth"


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--project-root", type=Path, default=Path.cwd())
    p.add_argument("--dataset-root", type=Path, required=True)
    p.add_argument(
        "--manifest", type=Path,
        default=Path("outputs/metadata_adaptive_pipeline_v1/evaluation/scene_split_manifest_v1.csv"),
    )
    p.add_argument(
        "--canonical-metadata", type=Path,
        default=Path("outputs/metadata_adaptive_pipeline_v1/metadata/canonical_v1/canonical_frame_metadata_v1.csv"),
    )
    p.add_argument(
        "--fusion-root", type=Path,
        default=Path("outputs/metadata_adaptive_pipeline_v1/fusion_confidence_weighted_v1"),
    )
    p.add_argument(
        "--prediction-root", type=Path,
        default=Path("outputs/metadata_adaptive_pipeline_v1/inference_v1"),
    )
    p.add_argument(
        "--output-root", type=Path,
        default=Path("outputs/metadata_adaptive_pipeline_v1/merged_dng_evaluation_v2"),
    )
    p.add_argument("--flow-scale", type=float, default=0.5)
    p.add_argument("--fb-threshold", type=float, default=1.5)
    p.add_argument("--tile", type=int, default=64)
    p.add_argument("--no-half", action="store_true")
    p.add_argument("--skip-sr", action="store_true", help="Run baseline only")
    p.add_argument("--weights", type=Path, default=None)
    return p.parse_args()


def resolve(root: Path, value: Path) -> Path:
    return value if value.is_absolute() else root / value


def read_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(path)
    return json.loads(path.read_text(encoding="utf-8"))


def load_aligner():
    # The target builder imports align_burst_v1 from this same scripts folder.
    script_dir = Path(__file__).resolve().parent
    if str(script_dir) not in sys.path:
        sys.path.insert(0, str(script_dir))
    try:
        return importlib.import_module("align_burst_v1")
    except Exception as exc:
        raise RuntimeError(
            "Could not import the project's align_burst_v1.py from the same scripts folder."
        ) from exc


def decode_and_register_target(
    scene: str,
    scene_row: pd.Series,
    dataset_root: Path,
    fusion_root: Path,
    canonical: pd.DataFrame,
    align,
    flow_scale: float,
    fb_threshold: float,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Create linear camera-native RGB reference directly from manifest's merged.dng."""
    # Manifest path is authoritative. This explicitly selects results_20171023 and
    # never recursively searches across releases.
    rel_dng = Path(str(scene_row["merged_dng_path"]))
    if rel_dng.is_absolute():
        merged_path = rel_dng
    else:
        merged_path = dataset_root / rel_dng
    if "results_20171023" not in str(merged_path).replace("\\", "/"):
        raise ValueError(f"Manifest does not point to results_20171023 for {scene}: {merged_path}")
    if not merged_path.is_file():
        raise FileNotFoundError(f"Manifest-selected original merged.dng not found: {merged_path}")

    fusion_npz = fusion_root / "metadata" / scene / "fused_raw_v1.npz"
    fusion_report_path = fusion_root / "metadata" / scene / "fusion_report_v1.json"
    if not fusion_npz.is_file():
        raise FileNotFoundError(fusion_npz)
    if not fusion_report_path.is_file():
        raise FileNotFoundError(fusion_report_path)
    fusion_report = read_json(fusion_report_path)
    if fusion_report.get("scene_id") != scene or fusion_report.get("policy") != "metadata":
        raise ValueError(f"Fusion report is not metadata-policy output for {scene}")

    with np.load(fusion_npz, allow_pickle=False) as z:
        required = {"fused_raw", "selected_reference_index", "official_reference_index"}
        missing = required.difference(z.files)
        if missing:
            raise KeyError(f"{fusion_npz} missing keys {sorted(missing)}")
        fused = z["fused_raw"]
        selected_idx = int(np.asarray(z["selected_reference_index"]).reshape(-1)[0])
        official_idx = int(np.asarray(z["official_reference_index"]).reshape(-1)[0])
    if fused.ndim != 3 or fused.shape[-1] != 4:
        raise ValueError(f"Unexpected fused RAW shape for {scene}: {fused.shape}")
    if selected_idx != int(fusion_report.get("selected_reference_index", -1)):
        raise ValueError(f"Selected reference index mismatch in fusion files for {scene}")
    if official_idx != int(fusion_report.get("official_reference_index", -1)):
        raise ValueError(f"Official reference index mismatch in fusion files for {scene}")

    manifest_official = int(scene_row["reference_index_20171023"])
    if official_idx != manifest_official:
        raise ValueError(
            f"Official reference mismatch for {scene}: fusion={official_idx}, "
            f"manifest={manifest_official}"
        )
    ref_txt = merged_path.parent / "reference_frame.txt"
    if not ref_txt.is_file():
        raise FileNotFoundError(ref_txt)
    ref_txt_idx = int(ref_txt.read_text(encoding="utf-8").strip())
    if ref_txt_idx != official_idx:
        raise ValueError(
            f"reference_frame.txt mismatch for {scene}: file={ref_txt_idx}, fusion={official_idx}"
        )

    burst_dir = dataset_root / "bursts" / scene
    metadata_ref_path = burst_dir / f"payload_N{selected_idx:03d}.dng"
    official_ref_path = burst_dir / f"payload_N{official_idx:03d}.dng"
    for path in (metadata_ref_path, official_ref_path):
        if not path.is_file():
            raise FileNotFoundError(path)

    metadata_raw, metadata_valid_ch, metadata_info = align.decode_pack_dng(metadata_ref_path)
    official_raw, official_valid_ch, official_info = align.decode_pack_dng(official_ref_path)
    target_raw, target_valid_ch, target_info = align.decode_pack_dng(merged_path)

    for label, info in (("official", official_info), ("target", target_info)):
        if info.get("cfa_tile_labels_row_major") != metadata_info.get("cfa_tile_labels_row_major"):
            raise ValueError(
                f"CFA layout mismatch for {scene}: metadata vs {label}: "
                f"{metadata_info.get('cfa_tile_labels_row_major')} vs "
                f"{info.get('cfa_tile_labels_row_major')}"
            )
    if not (metadata_raw.shape == official_raw.shape == target_raw.shape):
        raise ValueError(
            f"Packed RAW geometry mismatch for {scene}: metadata={metadata_raw.shape}, "
            f"official={official_raw.shape}, merged={target_raw.shape}"
        )
    if tuple(metadata_raw.shape[:2]) != tuple(fused.shape[:2]):
        raise ValueError(
            f"Fused input/reference size mismatch for {scene}: {fused.shape[:2]} vs {metadata_raw.shape[:2]}"
        )

    metadata_valid = np.asarray(metadata_valid_ch, dtype=bool).all(axis=-1)
    official_valid = np.asarray(official_valid_ch, dtype=bool).all(axis=-1)
    target_valid = np.asarray(target_valid_ch, dtype=bool).all(axis=-1)

    if selected_idx == official_idx:
        h, w = metadata_raw.shape[:2]
        map_y, map_x = np.mgrid[0:h, 0:w].astype(np.float32)
        flow_valid = np.ones((h, w), dtype=bool)
        flow_info = {"method": "identity_same_reference", "flow_scale": flow_scale,
                     "fb_consistent_fraction": 1.0, "fb_error_median": 0.0}
        registration_method = "identity_same_reference"
    else:
        fixed_luma = align.green_luma(metadata_raw)
        moving_luma = align.green_luma(official_raw)
        map_x, map_y, flow_valid, confidence, flow_info = align.dense_inverse_map(
            fixed_luma, moving_luma, flow_scale, fb_threshold
        )
        registration_method = "dense_farneback_forward_backward"

    warped_target = np.stack([
        cv2.remap(target_raw[..., c], map_x, map_y,
                  interpolation=cv2.INTER_LINEAR,
                  borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        for c in range(4)
    ], axis=-1).astype(np.float32)
    warped_valid = cv2.remap(
        target_valid.astype(np.uint8), map_x, map_y,
        interpolation=cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT, borderValue=0,
    ).astype(bool)
    combined_mask = flow_valid & warped_valid & metadata_valid
    if not combined_mask.any():
        raise ValueError(f"No valid registered merged.dng pixels for {scene}")

    # Exposure/gain normalization exactly follows the project's scaling script.
    scene_meta = canonical.loc[canonical["scene_id"].astype(str).eq(scene)].copy()
    scene_meta["frame_index"] = pd.to_numeric(scene_meta["frame_index"], errors="raise").astype(int)
    def get_product(idx: int) -> float | None:
        rows = scene_meta.loc[scene_meta["frame_index"].eq(idx)]
        if len(rows) != 1:
            raise ValueError(f"Expected one canonical metadata row for {scene}, frame {idx}; found {len(rows)}")
        row = rows.iloc[0]
        try:
            exp = float(row["exposure_time_s"])
            iso = float(row["iso_speed"])
        except (TypeError, ValueError):
            return None
        if not (math.isfinite(exp) and exp > 0 and math.isfinite(iso) and iso > 0):
            return None
        return exp * iso

    selected_product = get_product(selected_idx)
    official_product = get_product(official_idx)
    if selected_idx == official_idx:
        scale = 1.0
        scale_status = "IDENTITY_SAME_REFERENCE"
    elif selected_product is not None and official_product is not None:
        scale = selected_product / official_product
        scale_status = "SCALED_APPROX_EXPOSURE_X_ISO"
    else:
        scale = 1.0
        scale_status = "NEEDS_REVIEW_MISSING_REFERENCE_EXPOSURE_OR_ISO"

    # Match apply_supervision_reference_exposure_scale_v1.py: scale without clipping.
    warped_target *= np.float32(scale)
    warped_target[~combined_mask] = 0.0

    # Match the uploaded merged-DNG converter's row-major green-plane packing.
    # The aligner packs greens in row-major sensor position order.
    labels_flat = target_info["cfa_tile_labels_row_major"]
    if len(labels_flat) != 4:
        raise ValueError(f"Unexpected CFA label list for {scene}: {labels_flat}")
    cfa_labels = [labels_flat[:2], labels_flat[2:]]
    mosaic = np.empty((2 * warped_target.shape[0], 2 * warped_target.shape[1]), dtype=np.float32)
    green_positions = [(yy, xx) for yy in range(2) for xx in range(2) if cfa_labels[yy][xx] == "G"]
    if len(green_positions) != 2:
        raise ValueError(f"Expected two green CFA positions for {scene}: {cfa_labels}")
    for y in range(2):
        for x in range(2):
            label = cfa_labels[y][x]
            if label == "R":
                plane = 0
            elif label == "B":
                plane = 3
            elif label == "G":
                plane = 1 if (y, x) == green_positions[0] else 2
            else:
                raise ValueError(f"Unknown CFA label {label!r} for {scene}")
            mosaic[y::2, x::2] = warped_target[..., plane]

    top = cfa_labels[0]
    key = "".join("R" if v == "R" else "B" if v == "B" else "G" for v in top)
    if key not in {"BG", "GB", "RG", "GR"}:
        raise ValueError(f"Unsupported Bayer top-row key {key} for {scene}")
    lo, hi = float(mosaic.min()), float(mosaic.max())
    if not (math.isfinite(lo) and math.isfinite(hi) and hi > lo):
        raise ValueError(f"Degenerate reference mosaic range for {scene}: [{lo}, {hi}]")
    bridge_scale = 65535.0 / (hi - lo)
    encoded = np.rint(np.clip((mosaic - lo) * bridge_scale, 0, 65535)).astype(np.uint16)
    bayer_code = getattr(cv2, f"COLOR_Bayer{key}2BGR")
    reference_rgb = cv2.cvtColor(encoded, bayer_code).astype(np.float32) / bridge_scale + lo
    reference_rgb = np.ascontiguousarray(reference_rgb, dtype=np.float32)

    # Same conservative mask policy as MA-NAFNet training-data preparation.
    eroded = cv2.erode(
        combined_mask.astype(np.uint8), np.ones((3, 3), np.uint8), iterations=1,
        borderType=cv2.BORDER_CONSTANT, borderValue=0,
    )
    full_mask = np.repeat(np.repeat(eroded, 2, axis=0), 2, axis=1).astype(bool)

    registration_report_path = (
        resolve(Path.cwd(), Path("outputs/metadata_adaptive_pipeline_v1/supervision_targets_v1"))
        / "metadata" / scene / "target_registration_report_v1.json"
    )
    info = {
        "scene_id": scene,
        "merged_dng": str(merged_path),
        "reference_release": "results_20171023 (manifest-selected)",
        "metadata_reference_index": selected_idx,
        "official_reference_index": official_idx,
        "registration_method": registration_method,
        "flow_statistics": flow_info,
        "valid_fraction_packed": float(combined_mask.mean()),
        "valid_pixels_fullres": int(full_mask.sum()),
        "valid_fraction_fullres": float(full_mask.mean()),
        "metadata_reference_valid_fraction": float(metadata_valid.mean()),
        "official_reference_valid_fraction_diagnostic": float(official_valid.mean()),
        "target_valid_fraction_after_warp": float(warped_valid.mean()),
        "exposure_scale_factor": float(scale),
        "exposure_scale_status": scale_status,
        "selected_reference_exposure_iso_product": selected_product,
        "official_reference_exposure_iso_product": official_product,
        "cfa_tile_labels_row_major": cfa_labels,
        "opencv_bayer_code": f"COLOR_Bayer{key}2BGR",
        "reference_rgb_shape": list(reference_rgb.shape),
        "registration_report_exists": registration_report_path.is_file(),
    }
    return reference_rgb, full_mask, info


def linear_to_srgb_u8(linear: np.ndarray) -> np.ndarray:
    x = np.maximum(np.nan_to_num(linear.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0), 0.0)
    mapped = x / (1.0 + x)  # exact fixed Reinhard transform from uploaded SR helper
    srgb = np.where(
        mapped <= 0.0031308,
        12.92 * mapped,
        1.055 * np.power(np.maximum(mapped, 0.0), 1.0 / 2.4) - 0.055,
    )
    return np.round(np.clip(srgb, 0.0, 1.0) * 255.0).astype(np.uint8)


def ssim_masked_tiled(reference: np.ndarray, prediction: np.ndarray, mask: np.ndarray) -> tuple[float, int]:
    """SSIM averaged over valid centers, using small tiles to limit peak RAM."""
    h, w = mask.shape
    # Gaussian SSIM with sigma=1.5 uses an 11x11 neighborhood (radius 5).
    radius = 6
    ssim_mask = cv2.erode(
        mask.astype(np.uint8), np.ones((11, 11), np.uint8), iterations=1,
        borderType=cv2.BORDER_CONSTANT, borderValue=0,
    ).astype(bool)
    if not ssim_mask.any():
        ssim_mask = mask.astype(bool)
    tile = 512
    total = 0.0
    count = 0
    for y0 in range(0, h, tile):
        y1 = min(h, y0 + tile)
        ey0, ey1 = max(0, y0 - radius), min(h, y1 + radius)
        for x0 in range(0, w, tile):
            x1 = min(w, x0 + tile)
            ex0, ex1 = max(0, x0 - radius), min(w, x1 + radius)
            ref_crop = reference[ey0:ey1, ex0:ex1]
            pred_crop = prediction[ey0:ey1, ex0:ex1]
            _, ssim_map = structural_similarity(
                ref_crop, pred_crop, channel_axis=-1, data_range=DATA_RANGE,
                gaussian_weights=True, sigma=1.5, use_sample_covariance=False,
                full=True,
            )
            if ssim_map.ndim == 3:
                ssim_map = np.mean(ssim_map, axis=-1)
            cy0, cy1 = y0 - ey0, y1 - ey0
            cx0, cx1 = x0 - ex0, x1 - ex0
            core_map = ssim_map[cy0:cy1, cx0:cx1]
            core_mask = ssim_mask[y0:y1, x0:x1]
            vals = core_map[core_mask]
            if vals.size:
                total += float(np.sum(vals, dtype=np.float64))
                count += int(vals.size)
    if count == 0:
        return float("nan"), 0
    return total / count, count


def calculate_metrics(prediction: np.ndarray, reference: np.ndarray, mask: np.ndarray) -> dict[str, float | int]:
    if prediction.shape != reference.shape:
        raise ValueError(f"Prediction/reference shape mismatch: {prediction.shape} vs {reference.shape}")
    if prediction.ndim != 3 or prediction.shape[-1] != 3:
        raise ValueError(f"Expected HWC RGB arrays, got {prediction.shape}")
    finite = np.isfinite(prediction).all(axis=-1) & np.isfinite(reference).all(axis=-1)
    valid = mask.astype(bool) & finite
    if not valid.any():
        raise ValueError("No finite pixels remain inside the valid mask")
    diff = prediction[valid].astype(np.float64) - reference[valid].astype(np.float64)
    mae = float(np.mean(np.abs(diff)))
    mse = float(np.mean(diff * diff))
    rmse = float(math.sqrt(mse))
    psnr = float(20.0 * math.log10(DATA_RANGE / max(rmse, 1e-12)))
    ssim, ssim_centers = ssim_masked_tiled(reference.astype(np.float32), prediction.astype(np.float32), valid)
    return {
        "mae": mae, "mse": mse, "rmse": rmse, "psnr_db": psnr,
        "ssim": float(ssim), "valid_pixels": int(valid.sum()),
        "ssim_valid_centers": int(ssim_centers),
    }


def load_realesrgan(weights_path: Path, tile: int, no_half: bool):
    try:
        import torch
        import torchvision.transforms.functional as tv_functional
        # Compatibility alias required by BasicSR releases that import the
        # torchvision module removed by newer torchvision versions.
        sys.modules.setdefault("torchvision.transforms.functional_tensor", tv_functional)
        from basicsr.archs.rrdbnet_arch import RRDBNet
        from realesrgan import RealESRGANer
    except Exception as exc:
        raise RuntimeError(
            "Real-ESRGAN/BasicSR import failed. The baseline metrics have already "
            "been saved. Original error: " + repr(exc)
        ) from exc

    if not weights_path.is_file():
        weights_path.parent.mkdir(parents=True, exist_ok=True)
        print(f"Downloading Real-ESRGAN x2plus weights to: {weights_path}", flush=True)
        urllib.request.urlretrieve(WEIGHTS_URL, weights_path)
    model = RRDBNet(
        num_in_ch=3, num_out_ch=3, num_feat=64,
        num_block=23, num_grow_ch=32, scale=2,
    )
    use_cuda = torch.cuda.is_available()
    upsampler = RealESRGANer(
        scale=2, model_path=str(weights_path), model=model,
        tile=tile, tile_pad=10, pre_pad=0,
        half=bool(use_cuda and not no_half),
        device=torch.device("cuda" if use_cuda else "cpu"),
    )
    return upsampler, torch


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def macro_average(rows: list[dict[str, Any]], keys: list[str]) -> dict[str, float]:
    result = {}
    for key in keys:
        vals = [float(row[key]) for row in rows if row.get(key) is not None and np.isfinite(float(row[key]))]
        result[key] = float(np.mean(vals)) if vals else float("nan")
    return result


def main() -> int:
    args = parse_args()
    cv2.setNumThreads(2)
    if not (0.1 <= args.flow_scale <= 1.0):
        raise ValueError("--flow-scale must be between 0.1 and 1.0")
    root = args.project_root.resolve()
    dataset_root = args.dataset_root.resolve()
    manifest_path = resolve(root, args.manifest)
    metadata_path = resolve(root, args.canonical_metadata)
    fusion_root = resolve(root, args.fusion_root)
    prediction_root = resolve(root, args.prediction_root)
    output_root = resolve(root, args.output_root)
    output_root.mkdir(parents=True, exist_ok=True)

    for path in (manifest_path, metadata_path, dataset_root / "bursts", dataset_root / "results_20171023"):
        if not path.exists():
            raise FileNotFoundError(path)
    manifest = pd.read_csv(manifest_path, dtype={"scene": str, "split": str})
    metadata = pd.read_csv(metadata_path, dtype={"scene_id": str})
    for col in ("scene", "split", "merged_dng_path", "reference_index_20171023",
                "paired_spatial_loss_ready", "crop_mismatch_requires_geometry_review"):
        if col not in manifest.columns:
            raise ValueError(f"Scene manifest missing required column: {col}")
    for col in ("scene_id", "frame_index", "exposure_time_s", "iso_speed"):
        if col not in metadata.columns:
            raise ValueError(f"Canonical metadata missing required column: {col}")

    align = load_aligner()
    baseline_rows: list[dict[str, Any]] = []
    scene_cache: dict[str, dict[str, Any]] = {}

    print("========== BASELINE: MA-NAFNet vs original results_20171023 merged.dng ==========")
    for scene in SCENES:
        print(f"\n--- {scene} ---", flush=True)
        rows = manifest.loc[manifest["scene"].astype(str).eq(scene)]
        if len(rows) != 1:
            raise ValueError(f"Expected exactly one manifest row for {scene}; found {len(rows)}")
        scene_row = rows.iloc[0]
        if str(scene_row["split"]).strip().lower() != "validation":
            raise ValueError(f"{scene} is not a validation scene")
        if str(scene_row["paired_spatial_loss_ready"]).strip().lower() not in {"true", "1", "yes"}:
            raise ValueError(f"{scene} is not marked paired_spatial_loss_ready")
        if str(scene_row["crop_mismatch_requires_geometry_review"]).strip().lower() in {"true", "1", "yes"}:
            raise ValueError(f"{scene} is flagged for crop/geometry review")

        pred_dir = prediction_root / scene
        pred_path = pred_dir / PREDICTION_NAME
        inference_report_path = pred_dir / "inference_report_v1.json"
        if not pred_path.is_file():
            raise FileNotFoundError(pred_path)
        if not inference_report_path.is_file():
            raise FileNotFoundError(inference_report_path)
        inference_report = read_json(inference_report_path)
        if inference_report.get("scene_id") != scene:
            raise ValueError(f"Inference report scene mismatch for {scene}")
        if inference_report.get("output", {}).get("representation") != "linear_camera_native_RGB":
            raise ValueError(f"Unexpected prediction representation in inference report for {scene}")

        prediction = np.load(pred_path, mmap_mode="r").astype(np.float32, copy=False)
        if prediction.ndim != 3 or prediction.shape[-1] != 3:
            raise ValueError(f"Prediction must be HWC RGB for {scene}, got {prediction.shape}")
        if not np.isfinite(prediction).all():
            raise ValueError(f"Prediction contains NaN/Inf for {scene}")

        reference, mask, ref_info = decode_and_register_target(
            scene, scene_row, dataset_root, fusion_root, metadata,
            align, args.flow_scale, args.fb_threshold,
        )
        if prediction.shape != reference.shape:
            raise ValueError(
                f"No implicit cropping/resizing allowed. {scene} prediction shape "
                f"{prediction.shape} != registered DNG RGB {reference.shape}"
            )
        if mask.shape != prediction.shape[:2]:
            raise ValueError(f"Mask shape mismatch for {scene}: {mask.shape} vs {prediction.shape[:2]}")

        linear_metrics = calculate_metrics(prediction, reference, mask)
        pred_display_u8 = linear_to_srgb_u8(prediction)
        ref_display_u8 = linear_to_srgb_u8(reference)
        pred_display = pred_display_u8.astype(np.float32) / 255.0
        ref_display = ref_display_u8.astype(np.float32) / 255.0
        display_metrics = calculate_metrics(pred_display, ref_display, mask)

        scene_out = output_root / scene
        scene_out.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(scene_out / "ma_nafnet_display_srgb.png"), pred_display_u8[..., ::-1])
        cv2.imwrite(str(scene_out / "merged_dng_registered_display_srgb.png"), ref_display_u8[..., ::-1])

        row = {
            "scene_id": scene,
            "merged_dng_path": ref_info["merged_dng"],
            "reference_release": ref_info["reference_release"],
            "checkpoint_epoch": inference_report.get("checkpoint_epoch"),
            "height": int(prediction.shape[0]),
            "width": int(prediction.shape[1]),
            "registration_method": ref_info["registration_method"],
            "metadata_reference_index": ref_info["metadata_reference_index"],
            "official_reference_index": ref_info["official_reference_index"],
            "exposure_scale_factor": ref_info["exposure_scale_factor"],
            "exposure_scale_status": ref_info["exposure_scale_status"],
            "valid_fraction": ref_info["valid_fraction_fullres"],
            "linear_mae": linear_metrics["mae"],
            "linear_mse": linear_metrics["mse"],
            "linear_rmse": linear_metrics["rmse"],
            "linear_psnr_db": linear_metrics["psnr_db"],
            "linear_ssim": linear_metrics["ssim"],
            "display_mae": display_metrics["mae"],
            "display_mse": display_metrics["mse"],
            "display_rmse": display_metrics["rmse"],
            "display_psnr_db": display_metrics["psnr_db"],
            "display_ssim": display_metrics["ssim"],
        }
        baseline_rows.append(row)
        scene_cache[scene] = {
            "pred_path": pred_path,
            "ref_display_path": scene_out / "merged_dng_registered_display_srgb.png",
            "mask": mask,
            "baseline_display_metrics": display_metrics,
            "ref_info": ref_info,
        }
        (scene_out / "baseline_report.json").write_text(
            json.dumps({"baseline": row, "reference_processing": ref_info,
                        "linear_metrics": linear_metrics,
                        "display_metrics": display_metrics}, indent=2, allow_nan=False),
            encoding="utf-8",
        )
        print(
            f"Linear: MAE={linear_metrics['mae']:.7f} RMSE={linear_metrics['rmse']:.7f} "
            f"PSNR={linear_metrics['psnr_db']:.3f} dB SSIM={linear_metrics['ssim']:.6f}"
        )
        print(f"DNG scale: {ref_info['exposure_scale_factor']:.6g} ({ref_info['exposure_scale_status']})")
        print(f"Valid fraction: {ref_info['valid_fraction_fullres']:.4f}")
        # Persist baseline table before starting SR so baseline survives SR package/GPU failures.
        write_csv(output_root / "baseline_vs_original_merged_dng.csv", baseline_rows)

    metric_keys_linear = ["linear_mae", "linear_mse", "linear_rmse", "linear_psnr_db", "linear_ssim"]
    metric_keys_display = ["display_mae", "display_mse", "display_rmse", "display_psnr_db", "display_ssim"]
    resolved_baseline = [r for r in baseline_rows if r["exposure_scale_status"] != "NEEDS_REVIEW_MISSING_REFERENCE_EXPOSURE_OR_ISO"]
    baseline_summary = {
        "all_four_scene_macro_average_linear": macro_average(baseline_rows, metric_keys_linear),
        "radiometrically_resolved_scene_macro_average_linear": macro_average(resolved_baseline, metric_keys_linear),
        "all_four_scene_macro_average_display": macro_average(baseline_rows, metric_keys_display),
        "scene_count": len(baseline_rows),
        "radiometrically_resolved_scene_count": len(resolved_baseline),
    }
    (output_root / "baseline_summary.json").write_text(json.dumps(baseline_summary, indent=2), encoding="utf-8")
    print("\nBaseline metrics saved. Preparing Real-ESRGAN x2...", flush=True)

    if args.skip_sr:
        print("SR skipped by --skip-sr. Baseline evaluation is complete.")
        return 0

    weights = args.weights if args.weights is not None else output_root / WEIGHTS_NAME
    if not weights.is_absolute():
        weights = resolve(root, weights)
    upsampler, torch = load_realesrgan(weights, args.tile, args.no_half)
    print("Real-ESRGAN device:", "CUDA" if torch.cuda.is_available() else "CPU", flush=True)

    sr_rows: list[dict[str, Any]] = []
    print("\n========== POST-SR NATIVE-RESOLUTION CONSISTENCY ==========")
    for scene in SCENES:
        print(f"\n--- {scene} ---", flush=True)
        cache = scene_cache[scene]
        pred = np.load(cache["pred_path"], mmap_mode="r").astype(np.float32, copy=False)
        pred_display_u8 = linear_to_srgb_u8(pred)
        ref_bgr_u8 = cv2.imread(str(cache["ref_display_path"]), cv2.IMREAD_COLOR)
        if ref_bgr_u8 is None:
            raise RuntimeError(f"Could not read cached DNG display reference: {cache['ref_display_path']}")
        h, w = pred.shape[:2]
        if ref_bgr_u8.shape[:2] != (h, w):
            raise ValueError(f"Cached display reference size mismatch for {scene}")

        t0 = time.perf_counter()
        sr_bgr_u8, _ = upsampler.enhance(pred_display_u8[..., ::-1], outscale=2)
        sr_seconds = time.perf_counter() - t0
        if sr_bgr_u8.shape[:2] != (2 * h, 2 * w):
            raise ValueError(f"Real-ESRGAN did not return exact x2 dimensions for {scene}: {sr_bgr_u8.shape}")

        # Save full x2 result. Evaluate after downsampling to native resolution,
        # where it can be compared to the original DNG-derived native reference.
        scene_out = output_root / scene
        sr_png = scene_out / "realesrgan_x2_display_srgb.png"
        cv2.imwrite(str(sr_png), sr_bgr_u8)
        sr_native_bgr_u8 = cv2.resize(sr_bgr_u8, (w, h), interpolation=cv2.INTER_AREA)

        sr_native_rgb = sr_native_bgr_u8[..., ::-1].astype(np.float32) / 255.0
        ref_native_rgb = ref_bgr_u8[..., ::-1].astype(np.float32) / 255.0
        sr_native_metrics = calculate_metrics(sr_native_rgb, ref_native_rgb, cache["mask"])

        # Baseline display metrics were computed from the same 8-bit display
        # transforms; the post-SR native metrics are directly comparable to them.
        sr_row = {
            "scene_id": scene,
            "sr_method": "Real-ESRGAN x2plus",
            "sr_width": 2 * w,
            "sr_height": 2 * h,
            "sr_processing_seconds": round(sr_seconds, 4),
            "comparison_resolution": f"{w}x{h} (SR output downsampled with INTER_AREA)",
            "reference": "original results_20171023 merged.dng, registered/exposure-mapped to metadata reference, tone-mapped to sRGB",
            "exposure_scale_status": cache["ref_info"]["exposure_scale_status"],
            "native_mae": sr_native_metrics["mae"],
            "native_mse": sr_native_metrics["mse"],
            "native_rmse": sr_native_metrics["rmse"],
            "native_psnr_db": sr_native_metrics["psnr_db"],
            "native_ssim": sr_native_metrics["ssim"],
            "valid_pixels": sr_native_metrics["valid_pixels"],
        }
        sr_rows.append(sr_row)
        (scene_out / "sr_report.json").write_text(
            json.dumps({"post_sr_native_resolution_metrics": sr_row,
                        "interpretation": "Metrics compare the SR image after downsampling back to native resolution; they do not establish true high-resolution reconstruction accuracy."}, indent=2),
            encoding="utf-8",
        )
        print(
            f"SR x2: {2*w}x{2*h}, {sr_seconds:.2f}s | native MAE={sr_row['native_mae']:.7f} "
            f"RMSE={sr_row['native_rmse']:.7f} PSNR={sr_row['native_psnr_db']:.3f} dB "
            f"SSIM={sr_row['native_ssim']:.6f}"
        )
        write_csv(output_root / "sr_downsampled_vs_original_merged_dng.csv", sr_rows)

    resolved_sr = [r for r in sr_rows if r["exposure_scale_status"] != "NEEDS_REVIEW_MISSING_REFERENCE_EXPOSURE_OR_ISO"]
    sr_metric_keys = ["native_mae", "native_mse", "native_rmse", "native_psnr_db", "native_ssim"]
    summary = {
        "baseline": baseline_summary,
        "post_sr_native_resolution_macro_average_all_four": macro_average(sr_rows, sr_metric_keys),
        "post_sr_native_resolution_macro_average_radiometrically_resolved": macro_average(resolved_sr, sr_metric_keys),
        "post_sr_scene_count": len(sr_rows),
        "post_sr_radiometrically_resolved_scene_count": len(resolved_sr),
        "interpretation": (
            "Linear baseline metrics compare MA-NAFNet linear camera-native RGB with the original "
            "HDR+ 2017 merged.dng after the project's coordinate-registration and exposure-domain "
            "mapping steps. Display baseline and post-SR native metrics use the same fixed Reinhard+sRGB "
            "transform. Post-SR metrics are measured after downsampling the x2 output back to native "
            "resolution; no native 2x ground truth exists, so they do not quantify true super-resolution accuracy."
        ),
        "important_radiometry_note": (
            "Scenes marked NEEDS_REVIEW_MISSING_REFERENCE_EXPOSURE_OR_ISO use scale 1.0 because the "
            "selected/official reference exposure product could not be calculated. Their values are "
            "reported but must be treated as provisional and are excluded from the resolved-only macro average."
        ),
        "scene_baseline_rows": baseline_rows,
        "scene_post_sr_rows": sr_rows,
    }
    (output_root / "merged_dng_and_sr_metrics_v2.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8"
    )
    write_csv(output_root / "baseline_vs_original_merged_dng.csv", baseline_rows)
    write_csv(output_root / "sr_downsampled_vs_original_merged_dng.csv", sr_rows)

    print("\n========== FINAL MACRO AVERAGES ==========")
    print("Baseline linear (all four):", baseline_summary["all_four_scene_macro_average_linear"])
    print("Baseline display (all four):", baseline_summary["all_four_scene_macro_average_display"])
    print("Post-SR display at native resolution (all four):", macro_average(sr_rows, sr_metric_keys))
    print("Reports:", output_root)
    print("Radiometry status by scene:")
    for r in baseline_rows:
        print(f"  {r['scene_id']}: {r['exposure_scale_status']} (scale={r['exposure_scale_factor']:.6g})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
