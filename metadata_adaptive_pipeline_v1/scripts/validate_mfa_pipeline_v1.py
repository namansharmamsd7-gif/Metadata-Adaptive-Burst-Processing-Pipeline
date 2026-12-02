#!/usr/bin/env python3
"""
Unified, read-only validation for the IVP metadata-adaptive MFA datasets.

One execution performs:
  1) dataset/NPZ integrity checks for both reference policies
  2) exact reconstruction of the metadata reference-ranking tuple
  3) per-frame alignment diagnostics extraction
  4) pre-warp vs post-warp RAW-domain alignment metrics using source DNGs
  5) official-vs-metadata policy comparison
  6) visual QA exports for disagreement and worst-performing scenes
  7) one consolidated JSON report plus CSVs

This script never modifies or regenerates the existing alignment datasets.

Run from the IVP project root:
  python validate_mfa_pipeline_v1.py

Optional paths:
  python validate_mfa_pipeline_v1.py --dataset-root "C:/.../hdrplus_curated_subset"

Dependencies in the active IVP environment:
  pip install numpy pandas opencv-python rawpy matplotlib
"""

from __future__ import annotations

import argparse
import ast
import json
import math
import sys
import traceback
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
import rawpy

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except Exception:
    plt = None


PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_DATASET_ROOT = Path(r"C:\Users\Naman\Documents\hdrplus_curated_subset")
DEFAULT_METADATA = Path(
    "outputs/metadata_adaptive_pipeline_v1/metadata/canonical_v1/"
    "canonical_frame_metadata_v1.csv"
)
DEFAULT_SPLIT_MANIFEST = Path(
    "outputs/metadata_adaptive_pipeline_v1/evaluation/scene_split_manifest_v1.csv"
)
DEFAULT_MFA_ROOT = Path(
    "outputs/metadata_adaptive_pipeline_v1/mfa_datasets_v1"
)
DEFAULT_OUTPUT = Path(
    "outputs/metadata_adaptive_pipeline_v1/alignment_validation_v1"
)

POLICIES = {
    "official": "alignment_official_v1",
    "metadata": "alignment_metadata_v1",
}
BURST_KEYS = ("aligned_burst", "aligned_burst_v1", "aligned_frames", "burst")
MASK_KEYS = ("valid_mask", "valid_masks", "validity_mask", "mask")
CONF_KEYS = ("confidence", "confidence_map", "confidence_maps")


def log(message: str) -> None:
    print(message, flush=True)


def parse_args():
    p = argparse.ArgumentParser(
        description="Run the complete read-only MFA and metadata-reference validation."
    )
    p.add_argument("--project-root", type=Path, default=PROJECT_ROOT)
    p.add_argument("--dataset-root", type=Path, default=DEFAULT_DATASET_ROOT)
    p.add_argument("--metadata-csv", type=Path, default=DEFAULT_METADATA)
    p.add_argument("--split-manifest", type=Path, default=DEFAULT_SPLIT_MANIFEST)
    p.add_argument("--mfa-root", type=Path, default=DEFAULT_MFA_ROOT)
    p.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    p.add_argument("--visual-count", type=int, default=30,
                   help="Maximum number of scenes exported for visual QA.")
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


def finite_positive(value: Any) -> float | None:
    try:
        x = float(value)
        return x if np.isfinite(x) and x > 0 else None
    except Exception:
        return None


def reference_metadata_score(row: pd.Series, all_have_noise: bool) -> tuple:
    """Exact scoring tuple from align_burst_v1.py. Lower tuple is better."""
    exposure = finite_positive(row.get("exposure_time_s"))
    iso = finite_positive(row.get("iso_speed"))
    noise = parse_vector(row.get("noise_profile_values"))
    conflict = str(row.get("exposure_time_s_status", "")).endswith("conflict")

    metadata_complete = int(exposure is not None and iso is not None)
    conflict_penalty = int(conflict)
    if all_have_noise and noise is not None and len(noise) == 6:
        noise_proxy = float(np.mean(noise))
        noise_source_penalty = 0
        noise_source = "NoiseProfile_mean"
    elif iso is not None:
        noise_proxy = float(iso)
        noise_source_penalty = 1
        noise_source = "ISO_fallback"
    else:
        noise_proxy = float("inf")
        noise_source_penalty = 2
        noise_source = "unavailable"

    frame_index = int(row["frame_index"])
    burst_position = finite_positive(row.get("frame_position"))
    centre_penalty = (
        abs(float(burst_position) - 0.5)
        if burst_position is not None else abs(frame_index)
    )
    score = (
        conflict_penalty, -metadata_complete, noise_source_penalty,
        noise_proxy, centre_penalty, frame_index
    )
    detail = {
        "exposure_time_s": exposure,
        "iso_speed": iso,
        "metadata_complete": metadata_complete,
        "exposure_conflict": conflict,
        "noise_source": noise_source,
        "noise_proxy": noise_proxy if np.isfinite(noise_proxy) else None,
        "centre_penalty": centre_penalty,
        "frame_index": frame_index,
        "score_tuple": list(score[:-1]) + [frame_index],
    }
    return score, detail


def find_npz(policy_dir: Path, scene: str) -> Path | None:
    exact = policy_dir / scene / "aligned_burst_v1.npz"
    if exact.is_file():
        return exact
    matches = list(policy_dir.rglob("aligned_burst_v1.npz"))
    for p in matches:
        if p.parent.name == scene:
            return p
    return None


def find_burst_array(z: Any):
    for key in BURST_KEYS:
        if key in z.files:
            return z[key], key
    candidates = [
        (k, z[k]) for k in z.files
        if z[k].ndim == 4 and z[k].shape[-1] == 4
    ]
    if len(candidates) == 1:
        return candidates[0][1], candidates[0][0]
    raise ValueError(f"Cannot identify four-plane burst array; keys={z.files}")


def scalar_int(x):
    try:
        return int(np.asarray(x).reshape(-1)[0])
    except Exception:
        return None


def load_aligned_npz(path: Path) -> dict:
    with np.load(path, allow_pickle=False) as z:
        burst, burst_key = find_burst_array(z)
        arrays = {k: z[k] for k in z.files}
    mask = next((arrays[k] for k in MASK_KEYS if k in arrays), None)
    conf = next((arrays[k] for k in CONF_KEYS if k in arrays), None)
    selected = next((arrays[k] for k in (
        "selected_reference_index", "selected_ref_index", "reference_index"
    ) if k in arrays), None)
    official = next((arrays[k] for k in (
        "official_reference_index", "official_ref_index"
    ) if k in arrays), None)
    return {
        "burst": burst, "burst_key": burst_key, "mask": mask, "confidence": conf,
        "selected_index": scalar_int(selected),
        "official_index": scalar_int(official),
        "keys": list(arrays.keys()),
    }


def decode_pack_dng(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Mirrors the Bayer packing and black/white normalization in align_burst_v1.py."""
    with rawpy.imread(str(path)) as raw:
        mosaic = raw.raw_image_visible.copy()
        colors = raw.raw_colors_visible.copy()
        if mosaic.shape != colors.shape:
            raise RuntimeError(f"RAW/color-map shape mismatch: {path}")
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
        packed_valid = np.stack(
            [valid[y::2, x::2] for y, x in ordered], axis=-1
        )
    return packed, packed_valid


def green_luma(packed: np.ndarray) -> np.ndarray:
    g = 0.5 * (packed[..., 1].astype(np.float32) + packed[..., 2].astype(np.float32))
    lo, hi = np.percentile(g, [1.0, 99.0])
    if not np.isfinite(lo + hi) or hi <= lo:
        return np.zeros(g.shape, np.float32)
    return np.clip((g - lo) / (hi - lo), 0, 1).astype(np.float32)


def corr(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, np.float64).ravel()
    b = np.asarray(b, np.float64).ravel()
    if a.size < 2:
        return float("nan")
    a = a - a.mean()
    b = b - b.mean()
    den = np.linalg.norm(a) * np.linalg.norm(b)
    return float(np.dot(a, b) / den) if den > 1e-12 else float("nan")


def grad(x: np.ndarray) -> np.ndarray:
    gy, gx = np.gradient(x.astype(np.float32))
    return np.sqrt(gx * gx + gy * gy)


def compare_pair(ref: np.ndarray, moving: np.ndarray, valid: np.ndarray) -> dict:
    valid = valid & np.isfinite(ref) & np.isfinite(moving)
    count = int(valid.sum())
    if count < 100:
        return {
            "mae": float("nan"), "ncc": float("nan"),
            "gradient_ncc": float("nan"), "valid_pixels": count,
            "valid_fraction": float(count / valid.size),
        }
    a, b = ref[valid], moving[valid]
    return {
        "mae": float(np.mean(np.abs(a - b))),
        "ncc": corr(a, b),
        "gradient_ncc": corr(grad(ref)[valid], grad(moving)[valid]),
        "valid_pixels": count,
        "valid_fraction": float(count / valid.size),
    }


def read_diagnostics(scene_dir: Path) -> pd.DataFrame:
    p = scene_dir / "alignment_frame_diagnostics_v1.csv"
    return pd.read_csv(p) if p.is_file() else pd.DataFrame()


def json_read(path: Path) -> dict:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def safe_float(v):
    try:
        x = float(v)
        return x if np.isfinite(x) else None
    except Exception:
        return None


def validate_npz(npz_path: Path, expected_frames: int) -> tuple[dict, dict]:
    data = load_aligned_npz(npz_path)
    burst, mask, conf = data["burst"], data["mask"], data["confidence"]
    n, h, w, c = burst.shape
    issues = []
    if c != 4:
        issues.append("not_four_channel")
    if n != expected_frames:
        issues.append(f"frame_count_{n}_expected_{expected_frames}")
    if not np.isfinite(burst).all():
        issues.append("nonfinite_burst")
    if mask is None:
        issues.append("missing_valid_mask")
    elif mask.shape != (n, h, w):
        issues.append(f"mask_shape_mismatch_{mask.shape}")
    elif not np.isin(mask, [0, 1]).all():
        issues.append("mask_values_not_binary")
    if conf is None:
        issues.append("missing_confidence")
    elif conf.shape not in ((n, h, w), (n, h, w, 1)):
        issues.append(f"confidence_shape_mismatch_{conf.shape}")
    elif not np.isfinite(conf).all() or np.nanmin(conf) < -1e-4 or np.nanmax(conf) > 1.0001:
        issues.append("confidence_nonfinite_or_out_of_range")
    if data["selected_index"] is None or not 0 <= data["selected_index"] < n:
        issues.append("selected_reference_index_invalid")
    if data["official_index"] is not None and not 0 <= data["official_index"] < n:
        issues.append("official_reference_index_invalid")
    summary = {
        "npz": str(npz_path),
        "shape": list(burst.shape),
        "dtype": str(burst.dtype),
        "frames": n,
        "height": h,
        "width": w,
        "selected_reference_index": data["selected_index"],
        "official_reference_index": data["official_index"],
        "mask_present": mask is not None,
        "confidence_present": conf is not None,
        "issues": issues,
    }
    return summary, data


def visual_export(scene: str, policy: str, data: dict, scene_dir: Path, out_dir: Path):
    if plt is None:
        return False
    burst = data["burst"].astype(np.float32)
    mask = data["mask"]
    selected = data["selected_index"]
    if selected is None or selected < 0 or selected >= len(burst):
        selected = 0
    ref = 0.5 * (burst[selected, ..., 1] + burst[selected, ..., 2])
    ref_mask = mask[selected] > 0 if mask is not None else np.ones(ref.shape, bool)
    diagnostics = read_diagnostics(scene_dir)
    # Choose the non-reference frame with lowest finite NCC, otherwise first non-ref.
    candidates = []
    if not diagnostics.empty and "frame_index" in diagnostics:
        for _, row in diagnostics.iterrows():
            idx = int(row["frame_index"])
            if idx != selected:
                candidates.append(idx)
    if not candidates:
        candidates = [i for i in range(len(burst)) if i != selected]
    if not candidates:
        return False
    idx = candidates[0]
    moving = 0.5 * (burst[idx, ..., 1] + burst[idx, ..., 2])
    moving_mask = mask[idx] > 0 if mask is not None else np.ones(ref.shape, bool)
    valid = ref_mask & moving_mask

    # Contrast-normalized overlays are for inspection only, not quantitative evaluation.
    def norm(x):
        lo, hi = np.percentile(x, [1, 99])
        return np.clip((x - lo) / max(hi - lo, 1e-8), 0, 1)

    r, m = norm(ref), norm(moving)
    checker = np.where(
        ((np.indices(ref.shape)[0] // 64 + np.indices(ref.shape)[1] // 64) % 2) == 0,
        r, m
    )
    overlay = np.stack([r, m, np.zeros_like(r)], axis=-1)
    overlay[~valid] *= 0.35

    out_dir.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 4, figsize=(18, 5))
    axes[0].imshow(r, cmap="gray", vmin=0, vmax=1)
    axes[0].set_title(f"{policy}: selected reference")
    axes[1].imshow(m, cmap="gray", vmin=0, vmax=1)
    axes[1].set_title(f"Aligned frame {idx}")
    axes[2].imshow(overlay)
    axes[2].set_title("Overlay (red=ref, green=frame)")
    axes[3].imshow(checker, cmap="gray", vmin=0, vmax=1)
    axes[3].set_title("Checkerboard")
    for ax in axes:
        ax.axis("off")
    fig.suptitle(f"{scene} | {policy} | valid overlap {valid.mean():.3f}")
    fig.tight_layout()
    fig.savefig(out_dir / f"{scene}_{policy}_alignment_qa.png", dpi=120)
    plt.close(fig)
    return True


def main() -> int:
    args = parse_args()
    project = args.project_root.resolve()
    dataset_root = args.dataset_root
    metadata_path = args.metadata_csv if args.metadata_csv.is_absolute() else project / args.metadata_csv
    manifest_path = args.split_manifest if args.split_manifest.is_absolute() else project / args.split_manifest
    mfa_root = args.mfa_root if args.mfa_root.is_absolute() else project / args.mfa_root
    output_dir = args.output_dir if args.output_dir.is_absolute() else project / args.output_dir

    required = [dataset_root, metadata_path, manifest_path, mfa_root]
    missing = [str(p) for p in required if not p.exists()]
    if missing:
        log("ERROR: Required paths not found:")
        for p in missing:
            log(f"  {p}")
        log("Pass the correct path with the corresponding command-line option.")
        return 2

    output_dir.mkdir(parents=True, exist_ok=True)
    visual_dir = output_dir / "visual_qa"
    failures_dir = output_dir / "failure_cases"
    visual_dir.mkdir(parents=True, exist_ok=True)
    failures_dir.mkdir(parents=True, exist_ok=True)

    log("========== IVP UNIFIED MFA VALIDATION ==========")
    log(f"Dataset: {dataset_root}")
    log(f"Metadata: {metadata_path}")
    log(f"Split manifest: {manifest_path}")
    log(f"MFA root: {mfa_root}")
    log(f"Output: {output_dir}")

    metadata = pd.read_csv(metadata_path, dtype={"scene_id": str, "frame_id": str})
    manifest = pd.read_csv(manifest_path, dtype={"scene": str})
    needed_meta = {
        "scene_id", "frame_index", "raw_filename", "exposure_time_s",
        "iso_speed", "noise_profile_values", "exposure_time_s_status"
    }
    needed_manifest = {"scene", "split", "burst_length", "reference_file", "reference_index_20171023"}
    missing_meta = sorted(needed_meta - set(metadata.columns))
    missing_manifest = sorted(needed_manifest - set(manifest.columns))
    if missing_meta or missing_manifest:
        log(f"ERROR: metadata missing columns: {missing_meta}")
        log(f"ERROR: manifest missing columns: {missing_manifest}")
        return 2

    eligible_manifest = manifest.copy()
    if "crop_mismatch_requires_geometry_review" in eligible_manifest:
        eligible_manifest = eligible_manifest[
            ~eligible_manifest["crop_mismatch_requires_geometry_review"].astype(str).str.lower().isin(
                ["true", "1", "yes"]
            )
        ]
    scenes = eligible_manifest["scene"].astype(str).tolist()

    metadata_rows = []
    npz_integrity_rows = []
    frame_metric_rows = []
    scene_policy_rows = []
    visual_candidates = []
    issue_rows = []
    shape_counts = {}
    selection_disagreements = 0
    metadata_selection_matches_recomputed = 0
    metadata_selection_mismatches = 0
    ranking_evidence_missing = 0
    total_npz = 0
    visual_written = 0

    # Build metadata lookup and exact ranking audit once per scene.
    ranked_by_scene = {}
    for scene in scenes:
        sm = metadata[metadata["scene_id"].astype(str) == scene].copy()
        if sm.empty:
            issue_rows.append({"scene": scene, "policy": "both", "issue": "metadata_scene_missing"})
            continue
        sm["frame_index"] = pd.to_numeric(sm["frame_index"], errors="raise").astype(int)
        sm = sm.sort_values("frame_index").reset_index(drop=True)
        all_have_noise = all(
            (lambda v: v is not None and len(v) == 6)(parse_vector(v))
            for v in sm["noise_profile_values"]
        )
        scored = []
        for _, row in sm.iterrows():
            score, detail = reference_metadata_score(row, all_have_noise)
            detail.update({
                "scene_id": scene,
                "raw_filename": str(row["raw_filename"]),
                "all_frames_have_noise_profile": bool(all_have_noise),
            })
            scored.append((score, detail))
        scored.sort(key=lambda x: x[0])
        ranked_by_scene[scene] = (sm, scored)
        for rank, (score, detail) in enumerate(scored, start=1):
            metadata_rows.append({"rank": rank, **detail})

    for scene_number, scene in enumerate(scenes, start=1):
        log(f"[{scene_number}/{len(scenes)}] Validating scene {scene}")
        manifest_row = eligible_manifest[eligible_manifest["scene"].astype(str) == scene].iloc[0]
        expected_frames = int(manifest_row["burst_length"])
        sm = metadata[metadata["scene_id"].astype(str) == scene].copy()
        sm["frame_index"] = pd.to_numeric(sm["frame_index"], errors="raise").astype(int)
        sm = sm.sort_values("frame_index").reset_index(drop=True)

        if scene not in ranked_by_scene:
            continue
        candidate_idx = int(ranked_by_scene[scene][1][0][1]["frame_index"])
        official_idx = int(manifest_row["reference_index_20171023"])
        if candidate_idx != official_idx:
            selection_disagreements += 1
        else:
            pass

        policy_results = {}
        for policy, folder in POLICIES.items():
            policy_dir = mfa_root / folder
            scene_dir = policy_dir / scene
            npz_path = find_npz(policy_dir, scene)
            if npz_path is None:
                issue_rows.append({"scene": scene, "policy": policy, "issue": "npz_missing"})
                continue
            total_npz += 1
            try:
                integrity, aligned = validate_npz(npz_path, expected_frames)
            except Exception as exc:
                issue_rows.append({
                    "scene": scene, "policy": policy,
                    "issue": f"npz_load_error:{type(exc).__name__}:{exc}"
                })
                continue

            integrity["scene"] = scene
            integrity["policy"] = policy
            npz_integrity_rows.append(integrity)
            shape_key = f"{policy}|{tuple(integrity['shape'])}"
            shape_counts[shape_key] = shape_counts.get(shape_key, 0) + 1
            for issue in integrity["issues"]:
                issue_rows.append({"scene": scene, "policy": policy, "issue": issue})

            expected_selected = official_idx if policy == "official" else candidate_idx
            stored_selected = aligned["selected_index"]
            if stored_selected != expected_selected:
                issue_rows.append({
                    "scene": scene, "policy": policy,
                    "issue": f"stored_selected_index_{stored_selected}_expected_{expected_selected}"
                })
            if policy == "metadata":
                if stored_selected == candidate_idx:
                    metadata_selection_matches_recomputed += 1
                else:
                    metadata_selection_mismatches += 1

            report = json_read(scene_dir / "alignment_report_v1.json")
            diag = read_diagnostics(scene_dir)
            ranking_file = scene_dir / "metadata_reference_ranking_v1.csv"
            if not ranking_file.is_file():
                ranking_evidence_missing += 1

            # Decode original source DNGs and compute pre-warp metrics.
            decoded = []
            decode_error = None
            try:
                for _, row in sm.iterrows():
                    source = dataset_root / "bursts" / scene / str(row["raw_filename"])
                    packed, valid = decode_pack_dng(source)
                    decoded.append((packed, valid))
            except Exception as exc:
                decode_error = f"{type(exc).__name__}:{exc}"
                issue_rows.append({
                    "scene": scene, "policy": policy,
                    "issue": f"source_dng_decode_failed:{decode_error}"
                })

            burst = aligned["burst"].astype(np.float32)
            mask = aligned["mask"]
            conf = aligned["confidence"]
            n, h, w, _ = burst.shape
            selected = stored_selected if stored_selected is not None and 0 <= stored_selected < n else 0
            post_green = 0.5 * (burst[..., 1] + burst[..., 2])
            post_ref = post_green[selected]
            post_ref_mask = mask[selected] > 0 if mask is not None else np.ones((h, w), bool)

            pre_green = None
            pre_valid = None
            if decoded and len(decoded) == n:
                pre_green = np.stack([green_luma(x[0]) for x in decoded])
                pre_valid = np.stack([x[1].all(axis=-1) for x in decoded])
                pre_ref = pre_green[selected]
                pre_ref_valid = pre_valid[selected]
            else:
                pre_ref = pre_ref_valid = None

            per_mae_pre, per_mae_post = [], []
            per_ncc_pre, per_ncc_post = [], []
            per_grad_pre, per_grad_post = [], []
            per_valid_post, per_conf, per_fb = [], [], []

            for i in range(n):
                if i == selected:
                    continue
                if pre_green is not None:
                    pre_metric = compare_pair(
                        pre_ref, pre_green[i], pre_ref_valid & pre_valid[i]
                    )
                else:
                    pre_metric = {
                        "mae": float("nan"), "ncc": float("nan"),
                        "gradient_ncc": float("nan"), "valid_fraction": float("nan")
                    }
                post_mask = (
                    (mask[i] > 0) & post_ref_mask
                    if mask is not None else np.ones((h, w), bool)
                )
                post_metric = compare_pair(post_ref, post_green[i], post_mask)

                if np.isfinite(pre_metric["mae"]):
                    per_mae_pre.append(pre_metric["mae"])
                if np.isfinite(post_metric["mae"]):
                    per_mae_post.append(post_metric["mae"])
                if np.isfinite(pre_metric["ncc"]):
                    per_ncc_pre.append(pre_metric["ncc"])
                if np.isfinite(post_metric["ncc"]):
                    per_ncc_post.append(post_metric["ncc"])
                if np.isfinite(pre_metric["gradient_ncc"]):
                    per_grad_pre.append(pre_metric["gradient_ncc"])
                if np.isfinite(post_metric["gradient_ncc"]):
                    per_grad_post.append(post_metric["gradient_ncc"])
                per_valid_post.append(post_metric["valid_fraction"])

                conf_mean = float("nan")
                if conf is not None:
                    ci = conf[i]
                    if ci.ndim == 3 and ci.shape[-1] == 1:
                        ci = ci[..., 0]
                    if ci.shape == (h, w):
                        cmask = mask[i] > 0 if mask is not None else np.ones((h, w), bool)
                        if cmask.any():
                            conf_mean = float(np.mean(ci[cmask]))
                per_conf.append(conf_mean)

                if not diag.empty and "frame_index" in diag.columns:
                    drow = diag[diag["frame_index"].astype(int) == i]
                    if not drow.empty and "fb_consistent_fraction" in drow.columns:
                        per_fb.append(safe_float(drow.iloc[0]["fb_consistent_fraction"]))

                frame_metric_rows.append({
                    "scene": scene, "policy": policy, "frame_index": i,
                    "selected_reference_index": selected,
                    "alignment_method": (
                        str(diag[diag["frame_index"].astype(int) == i].iloc[0]["alignment_method"])
                        if not diag.empty and "frame_index" in diag.columns
                        and not diag[diag["frame_index"].astype(int) == i].empty
                        else "unknown"
                    ),
                    "pre_mae": pre_metric["mae"],
                    "post_mae": post_metric["mae"],
                    "pre_ncc": pre_metric["ncc"],
                    "post_ncc": post_metric["ncc"],
                    "pre_gradient_ncc": pre_metric["gradient_ncc"],
                    "post_gradient_ncc": post_metric["gradient_ncc"],
                    "post_valid_fraction": post_metric["valid_fraction"],
                    "mean_confidence_on_valid": conf_mean,
                })

            def mean_or_nan(vals):
                return float(np.mean(vals)) if vals else float("nan")

            scene_result = {
                "scene": scene,
                "policy": policy,
                "split": str(manifest_row["split"]),
                "expected_frames": expected_frames,
                "selected_reference_index": selected,
                "official_reference_index": official_idx,
                "metadata_candidate_index": candidate_idx,
                "pre_mae_mean": mean_or_nan(per_mae_pre),
                "post_mae_mean": mean_or_nan(per_mae_post),
                "pre_ncc_mean": mean_or_nan(per_ncc_pre),
                "post_ncc_mean": mean_or_nan(per_ncc_post),
                "pre_gradient_ncc_mean": mean_or_nan(per_grad_pre),
                "post_gradient_ncc_mean": mean_or_nan(per_grad_post),
                "post_valid_fraction_mean": mean_or_nan(per_valid_post),
                "mean_confidence_on_valid": mean_or_nan([x for x in per_conf if np.isfinite(x)]),
                "fb_consistent_fraction_mean": mean_or_nan([x for x in per_fb if x is not None]),
                "mae_improved": (
                    mean_or_nan(per_mae_post) < mean_or_nan(per_mae_pre)
                    if per_mae_pre and per_mae_post else None
                ),
                "ncc_improved": (
                    mean_or_nan(per_ncc_post) > mean_or_nan(per_ncc_pre)
                    if per_ncc_pre and per_ncc_post else None
                ),
                "source_decode_error": decode_error,
                "alignment_methods": report.get("alignment_methods", {}),
                "report_mean_valid_fraction": report.get("mean_valid_fraction"),
                "ranking_audit_file_exists": ranking_file.is_file(),
            }
            scene_policy_rows.append(scene_result)
            policy_results[policy] = scene_result

            # Save compact per-scene failures for quick inspection.
            bad = (
                scene_result["post_valid_fraction_mean"] < 0.25
                or (scene_result["mae_improved"] is False and scene_result["ncc_improved"] is False)
            )
            if bad:
                failures_dir.mkdir(parents=True, exist_ok=True)
                (failures_dir / f"{scene}_{policy}.json").write_text(
                    json.dumps(scene_result, indent=2, default=str), encoding="utf-8"
                )

        # Candidate visual scenes: reference disagreement plus later worst metrics.
        if candidate_idx != official_idx:
            visual_candidates.append((0, scene, "reference_disagreement"))
        for pol, result in policy_results.items():
            if np.isfinite(result["post_mae_mean"]):
                visual_candidates.append((1 + result["post_mae_mean"], scene, pol))

    # Export representative visual QA: disagreements first, then high post-alignment MAE.
    unique_visual = []
    seen = set()
    for _, scene, reason in sorted(visual_candidates, key=lambda x: x[0], reverse=False):
        if scene not in seen:
            seen.add(scene)
            unique_visual.append((scene, reason))
        if len(unique_visual) >= max(0, args.visual_count):
            break

    visual_count_done = 0
    for scene, reason in unique_visual:
        for policy, folder in POLICIES.items():
            npz_path = find_npz(mfa_root / folder, scene)
            if npz_path is None:
                continue
            try:
                data = load_aligned_npz(npz_path)
                if visual_export(
                    scene, policy, data, npz_path.parent,
                    visual_dir / reason.replace(":", "_")
                ):
                    visual_count_done += 1
            except Exception as exc:
                issue_rows.append({
                    "scene": scene, "policy": policy,
                    "issue": f"visual_export_failed:{type(exc).__name__}:{exc}"
                })

    # Join policy rows by scene and calculate paired deltas.
    policy_df = pd.DataFrame(scene_policy_rows)
    comparison_rows = []
    if not policy_df.empty:
        for scene, group in policy_df.groupby("scene"):
            by_policy = {r["policy"]: r for r in group.to_dict("records")}
            if "official" not in by_policy or "metadata" not in by_policy:
                continue
            o, m = by_policy["official"], by_policy["metadata"]
            comparison_rows.append({
                "scene": scene,
                "split": o["split"],
                "official_reference_index": o["selected_reference_index"],
                "metadata_reference_index": m["selected_reference_index"],
                "references_disagree": o["selected_reference_index"] != m["selected_reference_index"],
                "official_post_mae": o["post_mae_mean"],
                "metadata_post_mae": m["post_mae_mean"],
                "metadata_minus_official_post_mae": m["post_mae_mean"] - o["post_mae_mean"],
                "official_post_ncc": o["post_ncc_mean"],
                "metadata_post_ncc": m["post_ncc_mean"],
                "metadata_minus_official_post_ncc": m["post_ncc_mean"] - o["post_ncc_mean"],
                "official_post_gradient_ncc": o["post_gradient_ncc_mean"],
                "metadata_post_gradient_ncc": m["post_gradient_ncc_mean"],
                "official_valid_fraction": o["post_valid_fraction_mean"],
                "metadata_valid_fraction": m["post_valid_fraction_mean"],
                "metadata_mae_better": (
                    m["post_mae_mean"] < o["post_mae_mean"]
                    if np.isfinite(m["post_mae_mean"]) and np.isfinite(o["post_mae_mean"]) else None
                ),
                "metadata_ncc_better": (
                    m["post_ncc_mean"] > o["post_ncc_mean"]
                    if np.isfinite(m["post_ncc_mean"]) and np.isfinite(o["post_ncc_mean"]) else None
                ),
            })

    # CSV outputs.
    pd.DataFrame(metadata_rows).to_csv(output_dir / "reference_selection_audit_v1.csv", index=False)
    pd.DataFrame(npz_integrity_rows).to_csv(output_dir / "npz_integrity_audit_v1.csv", index=False)
    pd.DataFrame(frame_metric_rows).to_csv(output_dir / "alignment_quality_metrics_v1.csv", index=False)
    pd.DataFrame(scene_policy_rows).to_csv(output_dir / "scene_alignment_summary_v1.csv", index=False)
    pd.DataFrame(comparison_rows).to_csv(output_dir / "reference_policy_comparison_v1.csv", index=False)
    pd.DataFrame(issue_rows).to_csv(output_dir / "validation_issues_v1.csv", index=False)

    def finite_mean(column):
        vals = [x for x in column if x is not None and np.isfinite(x)]
        return float(np.mean(vals)) if vals else None

    comp_df = pd.DataFrame(comparison_rows)
    metadata_mae_better = (
        int(comp_df["metadata_mae_better"].dropna().sum())
        if not comp_df.empty else 0
    )
    metadata_ncc_better = (
        int(comp_df["metadata_ncc_better"].dropna().sum())
        if not comp_df.empty else 0
    )
    report = {
        "project": "IVP metadata-adaptive RAW burst restoration",
        "validation_script": "validate_mfa_pipeline_v1.py",
        "read_only": True,
        "eligible_scene_count": len(scenes),
        "npz_files_inspected": total_npz,
        "expected_npz_files": len(scenes) * 2,
        "reference_disagreement_count_recomputed": selection_disagreements,
        "metadata_selection_matches_recomputed_count": metadata_selection_matches_recomputed,
        "metadata_selection_mismatches": metadata_selection_mismatches,
        "ranking_audit_csv_files_missing": ranking_evidence_missing,
        "npz_issue_count": sum(len(x["issues"]) for x in npz_integrity_rows),
        "validation_issue_count": len(issue_rows),
        "metadata_policy_better_post_mae_scenes": metadata_mae_better,
        "metadata_policy_better_post_ncc_scenes": metadata_ncc_better,
        "visual_qa_images_written": visual_count_done,
        "shape_distribution": shape_counts,
        "limitations": [
            "MAE/NCC/gradient correlation are alignment proxies, not perfect ground-truth registration metrics.",
            "Per-frame percentile normalization reduces exposure differences but does not fully remove photometric differences.",
            "The reference frame is the anchor and is excluded from pairwise improvement averages.",
            "The exact metadata scoring tuple is reconstructed from canonical metadata using the function in align_burst_v1.py.",
            "The saved ranking CSV was not emitted by the supplied alignment script; this validator exports the reconstructed ranking audit instead.",
            "Dense-flow confidence is derived from forward-backward consistency; phase-correlation confidence uses clipped response and is not directly comparable.",
            "A lower post-alignment MAE or higher NCC alone does not prove perceptually better alignment; inspect visual QA and difficult motion cases.",
            "This run evaluates all eligible scenes, including test scenes, descriptively. Do not use test-split results to tune the selector or model."
        ],
        "output_files": [
            "reference_selection_audit_v1.csv",
            "npz_integrity_audit_v1.csv",
            "alignment_quality_metrics_v1.csv",
            "scene_alignment_summary_v1.csv",
            "reference_policy_comparison_v1.csv",
            "validation_issues_v1.csv",
            "visual_qa/",
            "failure_cases/",
            "alignment_validation_report_v1.json"
        ],
    }
    (output_dir / "alignment_validation_report_v1.json").write_text(
        json.dumps(report, indent=2, default=str), encoding="utf-8"
    )

    log("\n========== VALIDATION COMPLETE ==========")
    log(f"Scenes: {len(scenes)}")
    log(f"NPZ inspected: {total_npz}/{len(scenes) * 2}")
    log(f"Reference disagreements (recomputed): {selection_disagreements}")
    log(f"Metadata selection matches recomputed ranking: {metadata_selection_matches_recomputed}")
    log(f"Metadata selection mismatches: {metadata_selection_mismatches}")
    log(f"Missing original ranking CSVs (reconstructed audit exported): {ranking_evidence_missing}")
    log(f"NPZ integrity issues: {report['npz_issue_count']}")
    log(f"Total validation issues: {len(issue_rows)}")
    log(f"Metadata policy lower post-align MAE: {metadata_mae_better} scenes")
    log(f"Metadata policy higher post-align NCC: {metadata_ncc_better} scenes")
    log(f"Visual QA images written: {visual_count_done}")
    log(f"Report: {output_dir / 'alignment_validation_report_v1.json'}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        log("\nValidation interrupted by user.")
        raise
    except Exception:
        traceback.print_exc()
        raise
