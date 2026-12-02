#!/usr/bin/env python3
"""Run the trained MA-NAFNet v1 on one metadata-policy fused RAW scene.

The script reuses the exact train-only metadata preprocessing artifact and the
model configuration stored in checkpoint_best.pt. Inference is tiled to fit
consumer GPUs. The prediction is saved as float32 linear camera-native RGB;
no clipping, white balance, colour matrix, tone mapping, gamma, or JPEG step is
applied.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from tqdm import tqdm

CHANNEL_ORDER = ["R", "G_on_R_row", "G_on_B_row", "B"]
DEFAULT_SCENE = "0047_20160609_133132_746"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--project-root", type=Path, default=Path("."))
    p.add_argument("--scene", default=DEFAULT_SCENE)
    p.add_argument("--fusion-root", type=Path,
                   default=Path("outputs/metadata_adaptive_pipeline_v1/fusion_confidence_weighted_v1"))
    p.add_argument("--manifest", type=Path,
                   default=Path("outputs/metadata_adaptive_pipeline_v1/evaluation/scene_split_manifest_v1.csv"))
    p.add_argument("--metadata-features", type=Path,
                   default=Path("outputs/metadata_adaptive_pipeline_v1/metadata/run_002/metadata_vector_candidates.csv"))
    p.add_argument("--canonical-metadata", type=Path,
                   default=Path("outputs/metadata_adaptive_pipeline_v1/metadata/canonical_v1/canonical_frame_metadata_v1.csv"))
    p.add_argument("--preprocessing", type=Path,
                   default=Path("outputs/metadata_adaptive_pipeline_v1/training_data_v1/metadata_preprocessing_train_only_v1.json"))
    p.add_argument("--checkpoint", type=Path,
                   default=Path("outputs/metadata_adaptive_pipeline_v1/training_runs/ma_nafnet_full_v1/checkpoint_best.pt"))
    p.add_argument("--model-file", type=Path,
                   default=Path("metadata_adaptive_pipeline_v1/scripts/ma_nafnet_v1.py"))
    p.add_argument("--output-root", type=Path,
                   default=Path("outputs/metadata_adaptive_pipeline_v1/inference_v1"))
    p.add_argument("--stride", type=int, default=32,
                   help="Sliding-window stride in packed-RAW pixels; default 32 for 50%% overlap")
    p.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    p.add_argument("--no-amp", action="store_true", help="Disable CUDA FP16 autocast")
    p.add_argument("--allow-non-test-scene", action="store_true",
                   help="Permit train/validation scenes for an inference smoke test only")
    return p.parse_args()


def resolve(root: Path, path: Path) -> Path:
    return path if path.is_absolute() else root / path


def load_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Required JSON file not found: {path}")
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def load_model_module(path: Path):
    if not path.is_file():
        raise FileNotFoundError(f"Model source not found: {path}")
    spec = importlib.util.spec_from_file_location("ma_nafnet_v1_inference", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not import model source: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    for name in ("MANAFNetConfig", "MA_NAFNet"):
        if not hasattr(module, name):
            raise AttributeError(f"Model source lacks {name}")
    return module


def one_manifest_row(manifest: pd.DataFrame, scene: str) -> pd.Series:
    rows = manifest.loc[manifest["scene"].astype(str) == scene]
    if len(rows) != 1:
        raise ValueError(f"Manifest must contain exactly one row for {scene}; found {len(rows)}")
    return rows.iloc[0]


def one_metadata_row(df: pd.DataFrame, scene: str, frame_index: int, label: str) -> pd.Series:
    if "scene_id" not in df.columns or "frame_index" not in df.columns:
        raise ValueError(f"{label} must contain scene_id and frame_index columns")
    frame_values = pd.to_numeric(df["frame_index"], errors="coerce")
    rows = df.loc[(df["scene_id"].astype(str) == scene) & (frame_values == frame_index)]
    if len(rows) != 1:
        raise ValueError(
            f"{label} must contain exactly one row for scene={scene}, frame_index={frame_index}; found {len(rows)}"
        )
    return rows.iloc[0]


def build_metadata_vector(
    scene: str,
    selected_index: int,
    cfa_pattern: str,
    features_path: Path,
    canonical_path: Path,
    preprocessing: dict[str, Any],
) -> tuple[np.ndarray, int, int, dict[str, Any]]:
    features = pd.read_csv(features_path, dtype={"scene_id": str})
    canonical = pd.read_csv(canonical_path, dtype={"scene_id": str})
    fr = one_metadata_row(features, scene, selected_index, "metadata feature CSV")
    cr = one_metadata_row(canonical, scene, selected_index, "canonical metadata CSV")

    feature_order = preprocessing.get("feature_order_raw")
    active_missing = preprocessing.get("active_missingness_features")
    if not isinstance(feature_order, list) or not isinstance(active_missing, list):
        raise ValueError("Preprocessing JSON has no valid feature_order_raw/active_missingness_features")

    medians = preprocessing.get("medians_train_only", {})
    means = preprocessing.get("means_train_only", {})
    stds = preprocessing.get("stds_train_only", {})
    numeric: list[float] = []
    for col in feature_order:
        if col not in features.columns:
            raise KeyError(f"Feature CSV is missing required training feature: {col}")
        value = pd.to_numeric(pd.Series([fr[col]]), errors="coerce").iloc[0]
        if not np.isfinite(value):
            if col not in medians:
                raise KeyError(f"No train-fitted median exists for missing feature {col}")
            value = float(medians[col])
        if col not in means or col not in stds:
            raise KeyError(f"No train-fitted mean/std exists for feature {col}")
        std = float(stds[col])
        if not np.isfinite(std) or std <= 0:
            raise ValueError(f"Invalid train-fitted standard deviation for {col}: {std}")
        numeric.append((float(value) - float(means[col])) / std)

    for col in active_missing:
        if col not in features.columns:
            raise KeyError(f"Feature CSV is missing active missingness feature: {col}")
        value = pd.to_numeric(pd.Series([fr[col]]), errors="coerce").iloc[0]
        if not np.isfinite(value):
            value = 1.0
        numeric.append(float(value))

    camera_model = str(cr.get("camera_model", "unknown"))
    camera_vocab = preprocessing.get("camera_vocab_train_only", {})
    cfa_vocab = preprocessing.get("cfa_vocab_train_only", {})
    unknown_id = int(preprocessing.get("unknown_category_id", 0))
    camera_id = int(camera_vocab.get(camera_model, unknown_id))
    cfa_id = int(cfa_vocab.get(str(cfa_pattern), unknown_id))

    expected_order = list(feature_order) + list(active_missing)
    saved_order = preprocessing.get("numeric_feature_order", [])
    if saved_order != expected_order:
        raise ValueError("Preprocessing feature order is internally inconsistent")
    expected_dim = len(saved_order)
    numeric_array = np.asarray(numeric, dtype=np.float32)
    if numeric_array.shape != (expected_dim,):
        raise ValueError(f"Built metadata vector has shape {numeric_array.shape}; expected ({expected_dim},)")
    if not np.isfinite(numeric_array).all():
        raise FloatingPointError("Built metadata vector contains NaN/Inf")

    info = {
        "selected_reference_index": int(selected_index),
        "selected_frame_id": str(fr.get("frame_id", "")),
        "camera_model": camera_model,
        "camera_id": camera_id,
        "cfa_pattern": cfa_pattern,
        "cfa_id": cfa_id,
        "metadata_numeric_dim": int(numeric_array.size),
        "metadata_feature_order": preprocessing["numeric_feature_order"],
    }
    return numeric_array, camera_id, cfa_id, info


def load_fused_input(fusion_root: Path, scene: str) -> tuple[np.ndarray, int, int, dict[str, Any]]:
    scene_dir = fusion_root / "metadata" / scene
    npz_path = scene_dir / "fused_raw_v1.npz"
    report_path = scene_dir / "fusion_report_v1.json"
    if not npz_path.is_file():
        raise FileNotFoundError(f"Fused RAW NPZ not found: {npz_path}")
    if not report_path.is_file():
        raise FileNotFoundError(f"Fusion report not found: {report_path}")
    report = load_json(report_path)
    if report.get("scene_id") != scene or report.get("policy") != "metadata":
        raise ValueError("Fusion report scene/policy does not match requested metadata-policy scene")
    if report.get("channel_order") != CHANNEL_ORDER:
        raise ValueError(f"Unexpected fusion channel order: {report.get('channel_order')}")

    with np.load(npz_path, allow_pickle=False) as z:
        required = {"fused_raw", "selected_reference_index", "official_reference_index"}
        missing = required.difference(z.files)
        if missing:
            raise ValueError(f"Fusion NPZ is missing keys: {sorted(missing)}")
        fused = z["fused_raw"].astype(np.float32)
        selected = int(np.asarray(z["selected_reference_index"]).reshape(-1)[0])
        official = int(np.asarray(z["official_reference_index"]).reshape(-1)[0])

    if fused.ndim != 3 or fused.shape[-1] != 4:
        raise ValueError(f"Expected fused_raw [H,W,4], got {fused.shape}")
    if not np.isfinite(fused).all():
        raise FloatingPointError("Fused RAW contains NaN/Inf")
    if selected != int(report.get("selected_reference_index", -1)):
        raise ValueError("Selected reference index differs between fusion NPZ and report")
    if official != int(report.get("official_reference_index", -1)):
        raise ValueError("Official reference index differs between fusion NPZ and report")
    if list(report.get("output_shape", [])) != list(fused.shape):
        raise ValueError("Fusion report output_shape does not match fused_raw array")
    # Training archives stored the fused input as float16 and cast it back to
    # float32 in the Dataset. Repeat that quantization for exact input parity.
    fused_for_model = fused.astype(np.float16).astype(np.float32)
    return fused_for_model, selected, official, {
        "fusion_npz": str(npz_path),
        "fusion_report": str(report_path),
        "fusion_policy": report.get("policy"),
        "fusion_method": report.get("fusion_method"),
        "fusion_support_fraction": report.get("statistics", {}).get("support_fraction"),
        "input_shape_packed": list(fused.shape),
        "input_dtype_source": str(fused.dtype),
        "input_dtype_model": "float32 after float16 storage parity quantization",
    }


def choose_device(value: str) -> torch.device:
    if value == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but torch.cuda.is_available() is False")
        return torch.device("cuda")
    if value == "cpu":
        return torch.device("cpu")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _window_1d(length: int) -> np.ndarray:
    """Raised-cosine blending window with a nonzero edge floor."""
    if length < 2:
        return np.ones((length,), dtype=np.float32)
    w = np.hanning(length).astype(np.float32)
    return np.maximum(w, 0.05)


def _tile_starts(length: int, patch: int, stride: int) -> list[int]:
    if length < patch:
        raise ValueError(f"Padded dimension {length} is smaller than model patch {patch}")
    starts = list(range(0, length - patch + 1, stride))
    last = length - patch
    # Padded dimensions and patch size are multiples of four, so this keeps
    # origins aligned with both stride-2 encoder stages.
    last -= last % 4
    if not starts or starts[-1] != last:
        starts.append(last)
    return sorted(set(starts))


def run_tiled_inference(
    model: torch.nn.Module,
    raw_hwc: np.ndarray,
    metadata_numeric: np.ndarray,
    camera_id: int,
    cfa_id: int,
    device: torch.device,
    patch_size: int,
    stride: int,
    use_amp: bool,
) -> np.ndarray:
    """Sliding-window inference using the same patch size as training.

    The network contains global channel pooling (SCA), so using large halo tiles
    would change the pooling context relative to 64x64 training patches. This
    implementation therefore keeps every model input at the training patch
    size and overlap-adds the predictions with a smooth window.
    """
    if patch_size <= 0 or patch_size % 4:
        raise ValueError("Training patch size must be a positive multiple of 4")
    if stride <= 0 or stride % 4 or stride > patch_size:
        raise ValueError("stride must be a positive multiple of 4 no larger than patch size")

    height, width, channels = raw_hwc.shape
    if channels != 4:
        raise ValueError(f"Expected 4 packed RAW channels, got {channels}")
    if not np.isfinite(raw_hwc).all():
        raise FloatingPointError("Input RAW contains NaN/Inf")

    # Symmetric context padding moves true image borders away from patch edges.
    # Any extra bottom/right padding makes the padded scene divisible by four.
    border = patch_size // 2
    pad_bottom_extra = (-(height + 2 * border)) % 4
    pad_right_extra = (-(width + 2 * border)) % 4
    raw_pad = np.pad(
        raw_hwc,
        ((border, border + pad_bottom_extra), (border, border + pad_right_extra), (0, 0)),
        mode="reflect",
    ).astype(np.float32, copy=False)
    padded_h, padded_w = raw_pad.shape[:2]

    ys = _tile_starts(padded_h, patch_size, stride)
    xs = _tile_starts(padded_w, patch_size, stride)
    out_h, out_w = padded_h * 2, padded_w * 2
    accum = np.zeros((out_h, out_w, 3), dtype=np.float32)
    weight_sum = np.zeros((out_h, out_w, 1), dtype=np.float32)

    win = np.outer(_window_1d(patch_size * 2), _window_1d(patch_size * 2)).astype(np.float32)
    win3 = win[..., None]
    md = torch.from_numpy(metadata_numeric[None, :]).to(device=device, dtype=torch.float32)
    cam = torch.tensor([camera_id], device=device, dtype=torch.long)
    cfa = torch.tensor([cfa_id], device=device, dtype=torch.long)

    model.eval()
    with torch.inference_mode():
        progress = tqdm(total=len(ys) * len(xs), desc="MA-NAFNet inference", unit="patch")
        for y0 in ys:
            for x0 in xs:
                patch_hwc = np.ascontiguousarray(raw_pad[y0:y0 + patch_size, x0:x0 + patch_size, :])
                # Training stored fused_raw as float16 and the Dataset converted
                # it to float32. Match that exact quantization at inference.
                patch_hwc = patch_hwc.astype(np.float16).astype(np.float32)
                patch_chw = np.ascontiguousarray(patch_hwc.transpose(2, 0, 1))
                patch = torch.from_numpy(patch_chw).unsqueeze(0).to(device=device, dtype=torch.float32)
                with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                    pred = model(patch, md, cam, cfa)
                pred_hwc = pred.float()[0].permute(1, 2, 0).contiguous().cpu().numpy()
                if pred_hwc.shape != (patch_size * 2, patch_size * 2, 3):
                    raise RuntimeError(f"Unexpected patch output shape: {pred_hwc.shape}")

                oy, ox = y0 * 2, x0 * 2
                accum[oy:oy + patch_size * 2, ox:ox + patch_size * 2] += pred_hwc * win3
                weight_sum[oy:oy + patch_size * 2, ox:ox + patch_size * 2] += win3
                progress.update(1)
        progress.close()

    if np.any(weight_sum <= 0):
        raise RuntimeError("Overlap-add left uncovered output pixels")
    blended = accum / weight_sum
    crop_y, crop_x = border * 2, border * 2
    output = blended[
        crop_y:crop_y + height * 2,
        crop_x:crop_x + width * 2,
        :,
    ].copy()
    if output.shape != (height * 2, width * 2, 3):
        raise RuntimeError(f"Unexpected assembled output shape: {output.shape}")
    if not np.isfinite(output).all():
        raise FloatingPointError("Model output contains NaN/Inf")
    return output


def main() -> None:
    args = parse_args()
    root = args.project_root.resolve()
    fusion_root = resolve(root, args.fusion_root)
    manifest_path = resolve(root, args.manifest)
    features_path = resolve(root, args.metadata_features)
    canonical_path = resolve(root, args.canonical_metadata)
    preprocessing_path = resolve(root, args.preprocessing)
    checkpoint_path = resolve(root, args.checkpoint)
    model_path = resolve(root, args.model_file)
    output_root = resolve(root, args.output_root)

    for path in (manifest_path, features_path, canonical_path, preprocessing_path, checkpoint_path, model_path):
        if not path.is_file():
            raise FileNotFoundError(f"Required input file not found: {path}")

    manifest = pd.read_csv(manifest_path, dtype={"scene": str})
    mr = one_manifest_row(manifest, args.scene)
    split = str(mr["split"]).strip().lower()
    if split != "test" and not args.allow_non_test_scene:
        raise RuntimeError(
            f"Scene {args.scene} is assigned to split={split!r}, not test. "
            "Use --allow-non-test-scene only for a smoke test; do not report metrics from it as held-out results."
        )
    if str(mr.get("paired_spatial_loss_ready", "")).strip().lower() not in {"true", "1", "yes"}:
        raise RuntimeError(f"Scene {args.scene} is not marked paired_spatial_loss_ready in the manifest")
    if str(mr.get("crop_mismatch_requires_geometry_review", "")).strip().lower() in {"true", "1", "yes"}:
        raise RuntimeError(f"Scene {args.scene} is flagged for geometry review in the manifest")
    cfa_pattern = str(mr["cfa_pattern"])

    preprocessing = load_json(preprocessing_path)
    if preprocessing.get("fit_scope") != "selected-reference metadata rows from train scenes only":
        raise ValueError("Metadata preprocessing artifact does not certify train-only fit scope")
    raw, selected, official, fusion_info = load_fused_input(fusion_root, args.scene)
    numeric, camera_id, cfa_id, metadata_info = build_metadata_vector(
        args.scene, selected, cfa_pattern, features_path, canonical_path, preprocessing
    )

    device = choose_device(args.device)
    use_amp = (device.type == "cuda") and (not args.no_amp)

    try:
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    except TypeError:
        checkpoint = torch.load(checkpoint_path, map_location="cpu")
    if "model_state_dict" not in checkpoint or "model_config" not in checkpoint:
        raise ValueError("Checkpoint does not contain model_state_dict and model_config")
    config_dict = dict(checkpoint["model_config"])
    for key in ("encoder_blocks", "decoder_blocks"):
        if key in config_dict:
            config_dict[key] = tuple(config_dict[key])
    model_module = load_model_module(model_path)
    config = model_module.MANAFNetConfig(**config_dict)
    if config.metadata_numeric_dim != numeric.size:
        raise ValueError(
            f"Checkpoint expects {config.metadata_numeric_dim} metadata features, but preprocessing built {numeric.size}"
        )
    if config.camera_vocab_size != len(preprocessing.get("camera_vocab_train_only", {})) + 1:
        raise ValueError("Camera vocabulary size differs from checkpoint configuration")
    if config.cfa_vocab_size != len(preprocessing.get("cfa_vocab_train_only", {})) + 1:
        raise ValueError("CFA vocabulary size differs from checkpoint configuration")
    training_patch_size = int(checkpoint.get("run_config", {}).get("args", {}).get("patch_size", 0))
    if training_patch_size <= 0:
        raise ValueError("Could not recover training patch_size from checkpoint run_config")

    model = model_module.MA_NAFNet(config).to(device)
    missing, unexpected = model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    if missing or unexpected:
        raise RuntimeError(f"Checkpoint key mismatch; missing={missing}, unexpected={unexpected}")
    model.eval()

    prediction = run_tiled_inference(
        model, raw, numeric, camera_id, cfa_id, device,
        training_patch_size, args.stride, use_amp,
    )

    scene_out = output_root / args.scene
    scene_out.mkdir(parents=True, exist_ok=True)
    prediction_path = scene_out / "ma_nafnet_linear_rgb_v1.npy"
    report_path = scene_out / "inference_report_v1.json"
    np.save(prediction_path, prediction.astype(np.float32, copy=False))

    report = {
        "pipeline": "metadata_adaptive_pipeline_v1",
        "stage": "ma_nafnet_linear_rgb_inference",
        "scene_id": args.scene,
        "manifest_split": split,
        "is_held_out_test_scene": split == "test",
        "checkpoint": str(checkpoint_path),
        "checkpoint_epoch": int(checkpoint.get("epoch", -1)),
        "checkpoint_validation_metrics": checkpoint.get("validation_metrics", {}),
        "model_source": str(model_path),
        "model_config": config_dict,
        "device": str(device),
        "amp_enabled": bool(use_amp),
        "tiling": {"model_patch_packed_pixels": training_patch_size, "stride_packed_pixels": args.stride,
                   "overlap_fraction": 1.0 - (args.stride / training_patch_size),
                   "blend": "raised-cosine overlap-add with 0.05 edge floor",
                   "border_padding": f"reflect padding of {training_patch_size // 2} packed pixels on each side, plus bottom/right divisibility padding; cropped after blending",
                   "reason": "Keeps patch size equal to training because the model contains global adaptive-average channel pooling."},
        "input": fusion_info,
        "metadata": metadata_info,
        "output": {
            "path": str(prediction_path),
            "shape_hwc": list(prediction.shape),
            "dtype": str(prediction.dtype),
            "representation": "linear_camera_native_RGB",
            "value_min": float(prediction.min()),
            "value_max": float(prediction.max()),
            "fraction_below_zero": float(np.mean(prediction < 0)),
            "fraction_above_one": float(np.mean(prediction > 1)),
            "clipped": False,
        },
        "postprocessing": {
            "white_balance": False,
            "color_matrix": False,
            "tone_mapping": False,
            "gamma_encoding": False,
            "jpeg_encoding": False,
            "clipping": False,
        },
        "notes": [
            "Fused RAW was quantized through float16 before float32 inference to match training archive storage.",
            "Metadata numeric normalization and categorical IDs reuse train-only preprocessing statistics/vocabularies.",
            "A non-test scene is permitted only when --allow-non-test-scene is explicitly supplied; such output is not held-out evaluation.",
            "The .npy is linear RGB data, not a DNG file.",
        ],
    }
    with report_path.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(json.dumps({
        "status": "success",
        "scene": args.scene,
        "split": split,
        "checkpoint_epoch": report["checkpoint_epoch"],
        "output": str(prediction_path),
        "shape": prediction.shape,
        "dtype": str(prediction.dtype),
        "value_range": [float(prediction.min()), float(prediction.max())],
        "report": str(report_path),
    }, indent=2))


if __name__ == "__main__":
    main()
