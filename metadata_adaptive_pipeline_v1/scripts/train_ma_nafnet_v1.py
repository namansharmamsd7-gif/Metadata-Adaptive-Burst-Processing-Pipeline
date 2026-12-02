#!/usr/bin/env python3
"""Train MA-NAFNet v1 on the prepared metadata-policy RAW dataset.

Data contract:
  fused_raw : [H, W, 4] packed Bayer [R, G_on_R_row, G_on_B_row, B]
  target_rgb: [2H, 2W, 3] linear camera-native RGB
  valid_mask: [2H, 2W]
  metadata_numeric: [39] (or configured feature dimension)

Only training and validation folders are read. The test split is never opened.
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import math
import random
import sys
import zipfile
from collections import OrderedDict
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

CHANNEL_ORDER = ["R", "G_on_R_row", "G_on_B_row", "B"]
TARGET_REPRESENTATION = "bilinear_demosaiced_linear_camera_rgb"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--project-root", default=".")
    p.add_argument("--data-root", default="outputs/metadata_adaptive_pipeline_v1/training_data_v1")
    p.add_argument("--model-file", default="metadata_adaptive_pipeline_v1/scripts/ma_nafnet_v1.py")
    p.add_argument("--output-root", default="outputs/metadata_adaptive_pipeline_v1/training_runs")
    p.add_argument("--run-name", default="ma_nafnet_full_v1")
    p.add_argument("--ablation", choices=["full", "nafnet_baseline", "mag_only", "mag_fixed_fusion"], default="full")
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--patch-size", type=int, default=64, help="Packed-RAW patch side; must be divisible by 4")
    p.add_argument("--patches-per-scene", type=int, default=4)
    p.add_argument("--val-patches-per-scene", type=int, default=4)
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--grad-accum", type=int, default=4)
    p.add_argument("--width", type=int, default=16)
    p.add_argument("--metadata-hidden-dim", type=int, default=128)
    p.add_argument("--learning-rate", type=float, default=2e-4)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--expected-train-scenes", type=int, default=104)
    p.add_argument("--expected-validation-scenes", type=int, default=23)
    p.add_argument("--cache-scenes", type=int, default=1)
    p.add_argument("--no-amp", action="store_true")
    p.add_argument("--resume", action="store_true", help="Resume from checkpoint_last.pt in the selected run directory")
    p.add_argument("--smoke-test", action="store_true", help="Run one epoch with one patch per scene and one validation patch per scene")
    p.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    return p.parse_args()


def resolve(root: Path, value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else root / path


def load_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Required file not found: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def load_model_module(path: Path):
    if not path.is_file():
        raise FileNotFoundError(
            f"Model file not found: {path}\n"
            "Place ma_nafnet_v1.py in metadata_adaptive_pipeline_v1/scripts/ or pass --model-file."
        )
    spec = importlib.util.spec_from_file_location("ma_nafnet_v1_runtime", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not import model module from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # required for dataclass type resolution
    spec.loader.exec_module(module)
    for name in ("MANAFNetConfig", "MA_NAFNet", "masked_charbonnier_loss"):
        if not hasattr(module, name):
            raise AttributeError(f"Model module is missing required API: {name}")
    return module


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class SceneArchiveCache:
    """Small LRU cache. Scene patches are kept adjacent in the epoch schedule."""
    def __init__(self, max_scenes: int = 1):
        self.max_scenes = max(1, int(max_scenes))
        self.items: OrderedDict[str, dict[str, Any]] = OrderedDict()

    def get(self, path: Path) -> dict[str, Any]:
        key = str(path)
        if key in self.items:
            self.items.move_to_end(key)
            return self.items[key]
        with np.load(path, allow_pickle=False) as z:
            required = {
                "fused_raw", "target_rgb", "valid_mask", "metadata_numeric",
                "camera_id", "cfa_id", "channel_order", "scene_id", "target_representation",
            }
            missing = required.difference(z.files)
            if missing:
                raise ValueError(f"{path.name}: missing NPZ fields: {sorted(missing)}")
            data = {
                "fused_raw": z["fused_raw"],
                "target_rgb": z["target_rgb"],
                "valid_mask": z["valid_mask"],
                "metadata_numeric": z["metadata_numeric"].astype(np.float32, copy=True),
                "camera_id": int(z["camera_id"].item()),
                "cfa_id": int(z["cfa_id"].item()),
                "channel_order": z["channel_order"].tolist(),
                "scene_id": str(z["scene_id"].item()),
                "target_representation": str(z["target_representation"].item()),
            }
        raw = data["fused_raw"]
        target = data["target_rgb"]
        mask = data["valid_mask"]
        if raw.ndim != 3 or raw.shape[2] != 4:
            raise ValueError(f"{data['scene_id']}: fused_raw expected [H,W,4], got {raw.shape}")
        h, w = raw.shape[:2]
        if target.shape != (2*h, 2*w, 3) or mask.shape != (2*h, 2*w):
            raise ValueError(f"{data['scene_id']}: target/mask dimensions do not match 2x packed RAW dimensions")
        if data["channel_order"] != CHANNEL_ORDER:
            raise ValueError(f"{data['scene_id']}: unexpected channel_order={data['channel_order']}")
        if data["target_representation"] != TARGET_REPRESENTATION:
            raise ValueError(f"{data['scene_id']}: unexpected target representation")
        if not np.isfinite(raw).all() or not np.isfinite(target).all():
            raise ValueError(f"{data['scene_id']}: fused_raw or target_rgb contains NaN/Inf")
        if not np.isfinite(data["metadata_numeric"]).all():
            raise ValueError(f"{data['scene_id']}: metadata_numeric contains NaN/Inf")
        self.items[key] = data
        self.items.move_to_end(key)
        while len(self.items) > self.max_scenes:
            self.items.popitem(last=False)
        return data


def read_npz_array_shape(path: Path, key: str) -> tuple[int, ...]:
    """Read an array's NPY header inside an NPZ without decompressing image data."""
    member = f"{key}.npy"
    with zipfile.ZipFile(path, "r") as archive:
        try:
            with archive.open(member, "r") as stream:
                version = np.lib.format.read_magic(stream)
                if version == (1, 0):
                    shape, _fortran, _dtype = np.lib.format.read_array_header_1_0(stream)
                else:
                    shape, _fortran, _dtype = np.lib.format.read_array_header_2_0(stream)
                return tuple(int(v) for v in shape)
        except KeyError as exc:
            raise ValueError(f"{path.name}: archive member {member} is missing") from exc


class ScenePatchDataset(Dataset):
    def __init__(self, files: list[Path], patch_size: int, patches_per_scene: int,
                 training: bool, seed: int, cache_scenes: int = 1,
                 metadata_dim: int = 39, camera_vocab_size: int = 1, cfa_vocab_size: int = 1):
        self.files = files
        self.patch_size = int(patch_size)
        self.patches_per_scene = int(patches_per_scene)
        self.training = bool(training)
        self.seed = int(seed)
        self.epoch = 0
        self.cache = SceneArchiveCache(cache_scenes)
        self.metadata_dim = int(metadata_dim)
        self.camera_vocab_size = int(camera_vocab_size)
        self.cfa_vocab_size = int(cfa_vocab_size)
        if self.patch_size <= 0 or self.patch_size % 4:
            raise ValueError("patch-size must be a positive multiple of 4 because the model downsamples twice")
        if self.patches_per_scene < 1:
            raise ValueError("patches-per-scene must be >= 1")
        self.specs = []
        split_label = "training" if self.training else "validation"
        for path in tqdm(self.files, desc=f"Indexing {split_label} scenes", unit="scene", dynamic_ncols=True):
            with np.load(path, allow_pickle=False) as z:
                if "metadata_numeric" not in z.files or "camera_id" not in z.files or "cfa_id" not in z.files:
                    raise ValueError(f"{path.name}: required metadata fields are missing")
                md = z["metadata_numeric"]
                camera_id = int(z["camera_id"].item())
                cfa_id = int(z["cfa_id"].item())
                scene_id = str(z["scene_id"].item()) if "scene_id" in z.files else path.stem
            if md.shape != (self.metadata_dim,):
                raise ValueError(f"{path.name}: metadata_numeric shape {md.shape}, expected ({self.metadata_dim},)")
            if not np.isfinite(md).all():
                raise ValueError(f"{path.name}: metadata_numeric contains NaN/Inf")
            if not (0 <= camera_id < self.camera_vocab_size):
                raise ValueError(f"{path.name}: camera_id={camera_id} outside train-fitted embedding range [0,{self.camera_vocab_size-1}]")
            if not (0 <= cfa_id < self.cfa_vocab_size):
                raise ValueError(f"{path.name}: cfa_id={cfa_id} outside train-fitted embedding range [0,{self.cfa_vocab_size-1}]")
            raw_shape = read_npz_array_shape(path, "fused_raw")
            if len(raw_shape) != 3 or raw_shape[2] != 4:
                raise ValueError(f"{path.name}: fused_raw header shape is invalid: {raw_shape}")
            self.specs.append({"path": path, "scene_id": scene_id, "packed_shape": raw_shape[:2]})
        self.samples: list[tuple[int, int, int]] = []
        self.set_epoch(0)

    def __len__(self) -> int:
        return len(self.samples)

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)
        rng = np.random.default_rng(self.seed + self.epoch * 1009)
        scene_indices = np.arange(len(self.specs))
        if self.training:
            rng.shuffle(scene_indices)
        samples: list[tuple[int, int, int]] = []
        p = self.patch_size
        for scene_idx in scene_indices:
            h, w = self.specs[int(scene_idx)]["packed_shape"]
            if h < p or w < p:
                raise ValueError(f"{self.specs[int(scene_idx)]['scene_id']}: packed image {(h,w)} smaller than patch {(p,p)}")
            if self.training:
                for _ in range(self.patches_per_scene):
                    y = int(rng.integers(0, h - p + 1))
                    x = int(rng.integers(0, w - p + 1))
                    samples.append((int(scene_idx), y, x))
            else:
                # Deterministic coverage: corners first, then centre if more crops requested.
                coords = [(0, 0), (0, w - p), (h - p, 0), (h - p, w - p)]
                if self.patches_per_scene > 4:
                    coords.append(((h - p) // 2, (w - p) // 2))
                while len(coords) < self.patches_per_scene:
                    k = len(coords)
                    yy = int(round((h - p) * ((k * 0.61803398875) % 1.0)))
                    xx = int(round((w - p) * ((k * 0.75487766625) % 1.0)))
                    coords.append((yy, xx))
                for y, x in coords[:self.patches_per_scene]:
                    samples.append((int(scene_idx), y, x))
        self.samples = samples

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        scene_idx, y, x = self.samples[index]
        spec = self.specs[scene_idx]
        data = self.cache.get(spec["path"])
        raw = data["fused_raw"]
        target = data["target_rgb"]
        mask = data["valid_mask"]
        h, w = raw.shape[:2]
        p = self.patch_size
        # The target-registration mask can contain large invalid regions in a few
        # scenes (notably scenes with low metadata-reference fusion support).
        # A uniformly random crop can therefore land entirely outside supervision.
        # Resample candidate packed-RAW coordinates and choose the crop with the
        # greatest valid target coverage. This preserves the scene and its data;
        # it does not silently discard samples or modify the validity mask.
        rng = np.random.default_rng(self.seed + self.epoch * 1000003 + index * 9176)
        candidates = [(int(y), int(x))]
        for _ in range(127):
            candidates.append((int(rng.integers(0, h - p + 1)),
                               int(rng.integers(0, w - p + 1))))

        # Integral image gives O(1) valid-pixel counts per candidate crop.
        mask2d = np.asarray(mask, dtype=np.uint8)
        integral = np.pad(mask2d.astype(np.int64), ((1, 0), (1, 0))).cumsum(0).cumsum(1)
        ys = np.fromiter((q[0] * 2 for q in candidates), dtype=np.int64)
        xs = np.fromiter((q[1] * 2 for q in candidates), dtype=np.int64)
        side = 2 * p
        sums = (integral[ys + side, xs + side] - integral[ys, xs + side]
                - integral[ys + side, xs] + integral[ys, xs])
        best = int(np.argmax(sums))

        # If random candidates all miss a small valid island, scan a coarse grid
        # over the scene and select the highest-coverage crop deterministically.
        if sums[best] <= 0:
            stride = max(1, p // 8)
            gy = np.arange(0, h - p + 1, stride, dtype=np.int64)
            gx = np.arange(0, w - p + 1, stride, dtype=np.int64)
            if gy[-1] != h - p:
                gy = np.append(gy, h - p)
            if gx[-1] != w - p:
                gx = np.append(gx, w - p)
            grid_y, grid_x = np.meshgrid(gy * 2, gx * 2, indexing="ij")
            grid_sums = (integral[grid_y + side, grid_x + side]
                         - integral[grid_y, grid_x + side]
                         - integral[grid_y + side, grid_x]
                         + integral[grid_y, grid_x])
            flat = int(np.argmax(grid_sums))
            if int(grid_sums.flat[flat]) <= 0:
                raise ValueError(f"{spec['scene_id']}: entire scene validity mask is empty")
            iy, ix = np.unravel_index(flat, grid_sums.shape)
            y, x = int(gy[iy]), int(gx[ix])
        else:
            y, x = candidates[best]

        y2, x2 = 2 * y, 2 * x
        raw_crop = np.asarray(raw[y:y+p, x:x+p, :], dtype=np.float32).transpose(2, 0, 1).copy()
        target_crop = np.asarray(target[y2:y2+2*p, x2:x2+2*p, :], dtype=np.float32).transpose(2, 0, 1).copy()
        mask_crop = np.asarray(mask[y2:y2+2*p, x2:x2+2*p], dtype=np.float32)[None, ...].copy()
        if mask_crop.max() <= 0:
            raise RuntimeError(f"{spec['scene_id']}: valid-patch selection failed unexpectedly")
        return {
            "raw": torch.from_numpy(raw_crop),
            "target": torch.from_numpy(target_crop),
            "mask": torch.from_numpy(mask_crop),
            "metadata_numeric": torch.from_numpy(data["metadata_numeric"].copy()),
            "camera_id": torch.tensor(data["camera_id"], dtype=torch.long),
            "cfa_id": torch.tensor(data["cfa_id"], dtype=torch.long),
        }


def inspect_dataset(data_root: Path, expected_train: int, expected_val: int):
    train_dir = data_root / "train"
    val_dir = data_root / "validation"
    if not train_dir.is_dir() or not val_dir.is_dir():
        raise FileNotFoundError(f"Expected train/ and validation/ folders under {data_root}")
    train_files = sorted(train_dir.glob("*.npz"))
    val_files = sorted(val_dir.glob("*.npz"))
    if len(train_files) != expected_train or len(val_files) != expected_val:
        raise ValueError(
            f"Scene count mismatch. Found train={len(train_files)} (expected {expected_train}), "
            f"validation={len(val_files)} (expected {expected_val})."
        )
    summary = load_json(data_root / "training_data_preparation_summary_v1.json")
    if summary.get("success") != expected_train + expected_val or summary.get("failed") != 0:
        raise ValueError("Training-data preparation summary does not report all expected scenes successful with zero failures")
    if summary.get("test_scene_image_npz_files_accessed") != 0:
        raise ValueError("Preparation summary does not confirm zero test-scene NPZ access")
    prep = load_json(data_root / "metadata_preprocessing_train_only_v1.json")
    if prep.get("fit_scope") != "selected-reference metadata rows from train scenes only":
        raise ValueError("Metadata preprocessing file does not confirm train-only fit scope")
    numeric_dim = len(prep.get("numeric_feature_order", []))
    camera_vocab_size = len(prep.get("camera_vocab_train_only", {})) + 1
    cfa_vocab_size = len(prep.get("cfa_vocab_train_only", {})) + 1
    if numeric_dim <= 0:
        raise ValueError("Could not determine numeric metadata dimension from preprocessing JSON")
    return train_files, val_files, numeric_dim, camera_vocab_size, cfa_vocab_size, prep


def model_config_for_ablation(model_module, args, metadata_dim: int, camera_vocab_size: int, cfa_vocab_size: int):
    modes = {
        "full": (True, True, True),
        "nafnet_baseline": (False, False, False),
        "mag_only": (True, False, False),
        "mag_fixed_fusion": (True, True, False),
    }
    enable_mag, enable_spatial, enable_router = modes[args.ablation]
    return model_module.MANAFNetConfig(
        in_channels=4, out_channels=3, width=args.width,
        middle_blocks=2, encoder_blocks=(1, 1), decoder_blocks=(1, 1),
        metadata_numeric_dim=metadata_dim,
        camera_vocab_size=camera_vocab_size,
        cfa_vocab_size=cfa_vocab_size,
        metadata_hidden_dim=args.metadata_hidden_dim,
        enable_mag=enable_mag,
        enable_spatial_attention=enable_spatial,
        enable_adaptive_router=enable_router,
        dropout=0.0,
    )


def autocast_context(device: torch.device, enabled: bool):
    return torch.autocast(device_type=device.type, dtype=torch.float16, enabled=enabled)


def validate(model, loader, loss_fn, device, amp_enabled, epoch: int | None = None):
    model.eval()
    loss_sum = 0.0
    abs_sum = 0.0
    square_sum = 0.0
    valid_values = 0.0
    gate_devs = []
    ffn_gate_devs = []
    routers = []
    val_desc = f"Validation {epoch}" if epoch is not None else "Validation"
    with torch.no_grad():
        for batch in tqdm(loader, desc=val_desc, unit="batch", leave=False, dynamic_ncols=True):
            raw = batch["raw"].to(device, non_blocking=True)
            target = batch["target"].to(device, non_blocking=True)
            mask = batch["mask"].to(device, non_blocking=True)
            numeric = batch["metadata_numeric"].to(device, non_blocking=True)
            camera_id = batch["camera_id"].to(device, non_blocking=True)
            cfa_id = batch["cfa_id"].to(device, non_blocking=True)
            with autocast_context(device, amp_enabled):
                pred, aux = model(raw, numeric, camera_id, cfa_id, return_aux=True)
            pred32 = pred.float()
            target32 = target.float()
            mask32 = mask.float()
            loss = loss_fn(pred32, target32, mask32)
            diff = (pred32 - target32) * mask32
            loss_sum += float(loss.item())
            abs_sum += float(diff.abs().sum().item())
            square_sum += float(diff.square().sum().item())
            valid_values += float(mask32.sum().item() * pred32.shape[1])
            gate_devs.append(float(aux["gate_modulation_abs_mean"].float().item()))
            ffn_gate_devs.append(float(aux["ffn_gate_modulation_abs_mean"].float().item()))
            routers.append(aux["router_weights_mean"].float().cpu().numpy())
    denom = max(valid_values, 1.0)
    return {
        "val_charbonnier": loss_sum / max(len(loader), 1),
        "val_mae": abs_sum / denom,
        "val_rmse": math.sqrt(square_sum / denom),
        "mag_abs_deviation_from_one": float(np.mean(gate_devs)) if gate_devs else 0.0,
        "ffn_mag_abs_deviation_from_one": float(np.mean(ffn_gate_devs)) if ffn_gate_devs else 0.0,
        "router_channel_mean": float(np.mean([x[0] for x in routers])) if routers else 0.0,
        "router_spatial_mean": float(np.mean([x[1] for x in routers])) if routers else 0.0,
    }


def metadata_sensitivity_check(model, dataset, device, amp_enabled, output_path: Path):
    """Compare one fixed RAW patch under two scenes' metadata, without changing pixels."""
    if len(dataset) < 2:
        return {"status": "skipped", "reason": "Need at least two validation patches"}
    first_index = 0
    last_index = len(dataset) - 1
    a = dataset[first_index]
    b = dataset[last_index]
    raw = a["raw"].unsqueeze(0).to(device)
    numeric_a = a["metadata_numeric"].unsqueeze(0).to(device)
    numeric_b = b["metadata_numeric"].unsqueeze(0).to(device)
    camera_a = a["camera_id"].reshape(1).to(device)
    cfa_a = a["cfa_id"].reshape(1).to(device)
    camera_b = b["camera_id"].reshape(1).to(device)
    cfa_b = b["cfa_id"].reshape(1).to(device)
    model.eval()
    with torch.no_grad():
        with autocast_context(device, amp_enabled):
            pred_a = model(raw, numeric_a, camera_a, cfa_a).float()
            pred_numeric = model(raw, numeric_b, camera_a, cfa_a).float()
            pred_categories = model(raw, numeric_a, camera_b, cfa_b).float()
            pred_all = model(raw, numeric_b, camera_b, cfa_b).float()
    def delta(x):
        d = (pred_a - x).abs()
        return {"mean_abs_change": float(d.mean().item()), "max_abs_change": float(d.max().item())}
    result = {
        "status": "completed",
        "same_raw_patch_different_numeric_metadata": delta(pred_numeric),
        "same_raw_patch_different_camera_cfa_ids": delta(pred_categories),
        "same_raw_patch_different_all_metadata": delta(pred_all),
        "note": "Sensitivity is a diagnostic, not proof of improved reconstruction quality. Compare across ablations and against shuffled-metadata validation." 
    }
    output_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def main() -> None:
    args = parse_args()
    if args.epochs < 1 or args.batch_size < 1 or args.grad_accum < 1:
        raise ValueError("epochs, batch-size, and grad-accum must be positive")
    if args.patch_size % 4:
        raise ValueError("patch-size must be divisible by 4 (model downsamples twice)")
    if args.smoke_test:
        args.epochs = 1
        args.patches_per_scene = 1
        args.val_patches_per_scene = 1

    root = Path(args.project_root).resolve()
    data_root = resolve(root, args.data_root)
    model_path = resolve(root, args.model_file)
    output_root = resolve(root, args.output_root) / args.run_name
    output_root.mkdir(parents=True, exist_ok=True)

    seed_everything(args.seed)
    if args.device == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("--device cuda was requested but CUDA is unavailable")
        device = torch.device("cuda")
    elif args.device == "cpu":
        device = torch.device("cpu")
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_enabled = (device.type == "cuda") and (not args.no_amp)

    train_files, val_files, metadata_dim, camera_vocab_size, cfa_vocab_size, prep = inspect_dataset(
        data_root, args.expected_train_scenes, args.expected_validation_scenes
    )
    model_module = load_model_module(model_path)
    config = model_config_for_ablation(model_module, args, metadata_dim, camera_vocab_size, cfa_vocab_size)

    train_ds = ScenePatchDataset(
        train_files, args.patch_size, args.patches_per_scene, True, args.seed,
        args.cache_scenes, metadata_dim, camera_vocab_size, cfa_vocab_size,
    )
    val_ds = ScenePatchDataset(
        val_files, args.patch_size, args.val_patches_per_scene, False, args.seed,
        args.cache_scenes, metadata_dim, camera_vocab_size, cfa_vocab_size,
    )
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=False,
                              num_workers=0, pin_memory=(device.type == "cuda"), drop_last=False)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                            num_workers=0, pin_memory=(device.type == "cuda"), drop_last=False)

    model = model_module.MA_NAFNet(config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate,
                                  weight_decay=args.weight_decay, betas=(0.9, 0.999))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=args.learning_rate * 0.05
    )
    try:
        scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)
    except (AttributeError, TypeError):  # compatibility with older PyTorch releases
        scaler = torch.cuda.amp.GradScaler(enabled=amp_enabled)
    loss_fn = model_module.masked_charbonnier_loss

    run_config = {
        "args": vars(args), "device": str(device), "amp_enabled": amp_enabled,
        "metadata_numeric_dim": metadata_dim,
        "camera_vocab_size_train_only": camera_vocab_size,
        "cfa_vocab_size_train_only": cfa_vocab_size,
        "metadata_preprocessing_fit_scope": prep.get("fit_scope"),
        "model_config": asdict(config),
        "train_scene_count": len(train_files), "validation_scene_count": len(val_files),
        "test_scene_files_opened": 0,
        "patch_mapping": "packed RAW [y:y+P,x:x+P] maps to RGB/mask [2y:2(y+P),2x:2(x+P)]",
        "augmentation": "none; CFA sub-plane semantics are preserved",
    }
    run_config_path = output_root / "run_config.json"
    checkpoint_last_path = output_root / "checkpoint_last.pt"
    checkpoint_best_path = output_root / "checkpoint_best.pt"
    if args.resume:
        if not checkpoint_last_path.is_file():
            raise FileNotFoundError(f"Cannot resume: checkpoint not found: {checkpoint_last_path}")
        previous_config_path = run_config_path
        if previous_config_path.is_file():
            previous_config = load_json(previous_config_path)
            previous_model_config = previous_config.get("model_config", {})
            expected_model_config = json.loads(json.dumps(asdict(config)))  # normalize tuples to JSON lists
            if previous_model_config != expected_model_config:
                raise ValueError("Resume model configuration differs from the saved run. Use the original width/metadata/ablation settings.")
    else:
        if checkpoint_last_path.exists() or checkpoint_best_path.exists():
            raise FileExistsError(
                f"Run directory already contains checkpoints: {output_root}. "
                "Choose a new --run-name or use --resume to continue the existing run."
            )
    run_config_path.write_text(json.dumps(run_config, indent=2), encoding="utf-8")
    print(json.dumps({"device": str(device), "amp": amp_enabled,
                      "train_scenes": len(train_files), "validation_scenes": len(val_files),
                      "metadata_dim": metadata_dim, "camera_vocab_size": camera_vocab_size,
                      "cfa_vocab_size": cfa_vocab_size, "ablation": args.ablation,
                      "train_patches_per_epoch": len(train_ds), "validation_patches": len(val_ds)}, indent=2))

    history_path = output_root / "training_history.csv"
    best_val_mae = float("inf")
    global_step = 0
    start_epoch = 0
    if args.resume:
        checkpoint = torch.load(checkpoint_last_path, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        if "scaler_state_dict" in checkpoint:
            scaler.load_state_dict(checkpoint["scaler_state_dict"])
        start_epoch = int(checkpoint["epoch"])
        global_step = int(checkpoint.get("global_step", 0))
        if checkpoint_best_path.is_file():
            best_checkpoint = torch.load(checkpoint_best_path, map_location="cpu", weights_only=False)
            best_val_mae = float(best_checkpoint.get("validation_metrics", {}).get("val_mae", float("inf")))
        print(f"Resuming at epoch {start_epoch + 1}/{args.epochs}; previous global steps={global_step}")

    file_mode = "a" if args.resume and history_path.is_file() else "w"
    with history_path.open(file_mode, newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=[
            "epoch", "train_charbonnier", "val_charbonnier", "val_mae", "val_rmse",
            "mag_abs_deviation_from_one", "ffn_mag_abs_deviation_from_one",
            "router_channel_mean", "router_spatial_mean", "learning_rate",
        ])
        if file_mode == "w":
            writer.writeheader()
        for epoch in range(start_epoch, args.epochs):
            train_ds.set_epoch(epoch)
            model.train()
            optimizer.zero_grad(set_to_none=True)
            epoch_loss = 0.0
            total_steps = len(train_loader)
            progress = tqdm(enumerate(train_loader), total=total_steps,
                            desc=f"Epoch {epoch+1}/{args.epochs}", dynamic_ncols=True)
            for step, batch in progress:
                raw = batch["raw"].to(device, non_blocking=True)
                target = batch["target"].to(device, non_blocking=True)
                mask = batch["mask"].to(device, non_blocking=True)
                numeric = batch["metadata_numeric"].to(device, non_blocking=True)
                camera_id = batch["camera_id"].to(device, non_blocking=True)
                cfa_id = batch["cfa_id"].to(device, non_blocking=True)
                group_start = (step // args.grad_accum) * args.grad_accum
                group_size = min(args.grad_accum, total_steps - group_start)
                with autocast_context(device, amp_enabled):
                    pred = model(raw, numeric, camera_id, cfa_id)
                # Force FP32 reduction: summing a large masked loss in FP16 can overflow.
                loss = loss_fn(pred.float(), target.float(), mask.float())
                if not torch.isfinite(loss):
                    raise FloatingPointError(
                        f"Non-finite training loss at epoch {epoch + 1}, batch {step + 1}. "
                        "The latest completed epoch remains saved in checkpoint_last.pt."
                    )
                scaler.scale(loss / group_size).backward()
                epoch_loss += float(loss.detach().item())
                should_step = ((step + 1) % args.grad_accum == 0) or (step + 1 == total_steps)
                if should_step:
                    if args.grad_clip > 0:
                        scaler.unscale_(optimizer)
                        torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                    scaler.step(optimizer)
                    scaler.update()
                    optimizer.zero_grad(set_to_none=True)
                global_step += 1
                postfix = {"loss": f"{loss.item():.5f}", "lr": f"{optimizer.param_groups[0]['lr']:.2e}"}
                if device.type == "cuda":
                    allocated = torch.cuda.memory_allocated(device) / (1024 ** 3)
                    postfix["VRAM"] = f"{allocated:.2f}G"
                progress.set_postfix(postfix)

            train_charb = epoch_loss / max(total_steps, 1)
            val_metrics = validate(model, val_loader, loss_fn, device, amp_enabled, epoch + 1)
            current_lr = float(optimizer.param_groups[0]["lr"])
            row = {
                "epoch": epoch + 1, "train_charbonnier": train_charb,
                **val_metrics, "learning_rate": current_lr,
            }
            writer.writerow(row)
            f.flush()
            scheduler.step()

            checkpoint = {
                "epoch": epoch + 1, "global_step": global_step,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "scaler_state_dict": scaler.state_dict(),
                "model_config": asdict(config), "run_config": run_config,
                "validation_metrics": val_metrics,
            }
            torch.save(checkpoint, checkpoint_last_path)
            if val_metrics["val_mae"] < best_val_mae:
                best_val_mae = val_metrics["val_mae"]
                torch.save(checkpoint, checkpoint_best_path)
            print(json.dumps(row, indent=2))

    if start_epoch >= args.epochs:
        print("Checkpoint already reached the requested epoch count; no additional training was necessary.")
    # Run the post-training sensitivity diagnostic on the BEST validation checkpoint,
    # not merely the last epoch checkpoint.
    if checkpoint_best_path.is_file():
        best_checkpoint_for_sensitivity = torch.load(
            checkpoint_best_path, map_location=device, weights_only=False
        )
        model.load_state_dict(best_checkpoint_for_sensitivity["model_state_dict"])
        print(
            "Loaded best checkpoint for metadata sensitivity: "
            f"epoch {best_checkpoint_for_sensitivity.get('epoch', 'unknown')}"
        )

    sensitivity = metadata_sensitivity_check(
        model, val_ds, device, amp_enabled, output_root / "metadata_sensitivity_report.json"
    )
    final_summary = {
        "status": "completed", "epochs_completed": args.epochs, "global_steps": global_step,
        "best_validation_mae": best_val_mae, "ablation": args.ablation,
        "checkpoint_best": str(output_root / "checkpoint_best.pt"),
        "checkpoint_last": str(output_root / "checkpoint_last.pt"),
        "metadata_sensitivity": sensitivity,
        "test_scene_files_opened": 0,
    }
    (output_root / "training_summary.json").write_text(json.dumps(final_summary, indent=2), encoding="utf-8")
    print(json.dumps(final_summary, indent=2))


if __name__ == "__main__":
    main()
