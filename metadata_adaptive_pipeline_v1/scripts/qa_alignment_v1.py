#!/usr/bin/env python3
"""Quantitative and visual QA for one metadata_adaptive_pipeline_v1 aligned burst."""

from __future__ import annotations
import argparse
import importlib.util
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd


def args():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset-root", type=Path, required=True)
    p.add_argument("--metadata-csv", type=Path, required=True)
    p.add_argument("--alignment-dir", type=Path, required=True,
                   help="Scene directory containing aligned_burst_v1.npz")
    p.add_argument("--scene", required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    return p.parse_args()


def load_alignment_module():
    script = Path(__file__).with_name("align_burst_v1.py")
    spec = importlib.util.spec_from_file_location("align_burst_v1", script)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import alignment decoder from {script}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def normalize_pair(a, b, mask):
    # Put both images on one shared robust scale, avoiding per-image rescaling
    # that could conceal exposure differences.
    vals = np.concatenate([a[mask], b[mask]])
    if vals.size < 100:
        return None, None
    lo, hi = np.percentile(vals, [1, 99])
    if not np.isfinite(lo + hi) or hi <= lo:
        return None, None
    return np.clip((a - lo) / (hi - lo), 0, 1), np.clip((b - lo) / (hi - lo), 0, 1)


def metrics(a, b, mask):
    mask = mask & np.isfinite(a) & np.isfinite(b)
    count = int(mask.sum())
    if count < 100:
        return {"valid_pixels": count, "mae": None, "ncc": None}
    aa, bb = normalize_pair(a, b, mask)
    if aa is None:
        return {"valid_pixels": count, "mae": None, "ncc": None}
    x, y = aa[mask].astype(np.float64), bb[mask].astype(np.float64)
    x0, y0 = x - x.mean(), y - y.mean()
    denom = np.sqrt(np.sum(x0*x0) * np.sum(y0*y0))
    ncc = float(np.sum(x0*y0) / denom) if denom > 0 else None
    return {
        "valid_pixels": count,
        "mae": float(np.mean(np.abs(x-y))),
        "ncc": ncc,
    }


def make_overlay(ref, mov, mask, path):
    # Red=reference, green=aligned moving. Matching structure appears yellow.
    r = np.clip(ref, 0, 1)
    g = np.clip(mov, 0, 1)
    rgb = np.stack([r, g, np.zeros_like(r)], axis=-1)
    rgb[~mask] = 0
    rgb = cv2.resize(rgb, (min(1400, rgb.shape[1]), 
                           int(rgb.shape[0] * min(1400, rgb.shape[1]) / rgb.shape[1])),
                     interpolation=cv2.INTER_AREA)
    bgr = (rgb[..., ::-1] * 255).astype(np.uint8)
    cv2.imwrite(str(path), bgr)


def main():
    a = args()
    mod = load_alignment_module()
    meta = pd.read_csv(a.metadata_csv, dtype={"scene_id": str})
    rows = meta[meta.scene_id == a.scene].sort_values("frame_index")
    if rows.empty:
        raise RuntimeError(f"Scene not found in metadata: {a.scene}")

    pack = np.load(a.alignment_dir / "aligned_burst_v1.npz")
    aligned = pack["aligned_burst"].astype(np.float32)
    valid = pack["valid_mask"].astype(bool)
    confidence = pack["confidence"].astype(np.float32)
    ref_idx = int(pack["selected_reference_index"])
    ref_aligned = aligned[ref_idx]
    ref_green = mod.green_luma(ref_aligned)

    a.output_dir.mkdir(parents=True, exist_ok=True)
    overlay_dir = a.output_dir / "overlays"
    overlay_dir.mkdir(parents=True, exist_ok=True)
    results = []

    for j, (_, row) in enumerate(rows.iterrows()):
        raw_path = a.dataset_root / "bursts" / a.scene / str(row.raw_filename)
        raw, raw_valid, info = mod.decode_pack_dng(raw_path)
        original_green = mod.green_luma(raw)
        aligned_green = mod.green_luma(aligned[j])
        ref_mask = valid[ref_idx]
        before_mask = raw_valid.all(axis=-1) & ref_mask
        after_mask = valid[j] & ref_mask

        before = metrics(ref_green, original_green, before_mask)
        after = metrics(ref_green, aligned_green, after_mask)

        # Residual phase shift on a common downsampled support.
        residual = {"dx": None, "dy": None, "response": None}
        if j != ref_idx and after_mask.mean() > 0.2:
            h, w = ref_green.shape
            scale = 0.25
            sw, sh = max(32, int(w*scale)), max(32, int(h*scale))
            mask_small = cv2.resize(after_mask.astype(np.uint8), (sw, sh),
                                     interpolation=cv2.INTER_NEAREST) > 0
            rr = cv2.resize(ref_green, (sw, sh), interpolation=cv2.INTER_AREA)
            mm = cv2.resize(aligned_green, (sw, sh), interpolation=cv2.INTER_AREA)
            # Exclude invalid pixels from the correlation window.
            window = mask_small.astype(np.float32)
            if window.sum() > 100:
                (dx, dy), response = cv2.phaseCorrelate(rr*window, mm*window)
                residual = {"dx": float(dx/scale), "dy": float(dy/scale),
                            "response": float(response)}

        overlay_path = overlay_dir / f"{a.scene}_N{j:03d}_overlay.png"
        if j != ref_idx:
            make_overlay(ref_green, aligned_green, after_mask, overlay_path)

        results.append({
            "scene_id": a.scene,
            "frame_index": j,
            "raw_filename": str(row.raw_filename),
            "is_reference": j == ref_idx,
            "before_valid_fraction": float(before_mask.mean()),
            "after_valid_fraction": float(after_mask.mean()),
            "before_green_mae": before["mae"],
            "after_green_mae": after["mae"],
            "before_green_ncc": before["ncc"],
            "after_green_ncc": after["ncc"],
            "residual_dx_packed_px": residual["dx"],
            "residual_dy_packed_px": residual["dy"],
            "residual_phase_response": residual["response"],
            "mean_confidence": float(confidence[j][after_mask].mean()) if after_mask.any() else 0.0,
            "invalid_raw_pixels": info["invalid_raw_pixel_count"],
            "mae_improved": (
                after["mae"] < before["mae"]
                if before["mae"] is not None and after["mae"] is not None else None
            ),
            "ncc_improved": (
                after["ncc"] > before["ncc"]
                if before["ncc"] is not None and after["ncc"] is not None else None
            ),
        })

    df = pd.DataFrame(results)
    csv_path = a.output_dir / "alignment_qa_metrics_v1.csv"
    df.to_csv(csv_path, index=False)
    summary = {
        "scene_id": a.scene,
        "reference_index": ref_idx,
        "non_reference_frames": int((~df.is_reference).sum()),
        "mae_improved_frames": int(df.loc[~df.is_reference, "mae_improved"].fillna(False).sum()),
        "ncc_improved_frames": int(df.loc[~df.is_reference, "ncc_improved"].fillna(False).sum()),
        "mean_before_mae": float(df.loc[~df.is_reference, "before_green_mae"].mean()),
        "mean_after_mae": float(df.loc[~df.is_reference, "after_green_mae"].mean()),
        "mean_before_ncc": float(df.loc[~df.is_reference, "before_green_ncc"].mean()),
        "mean_after_ncc": float(df.loc[~df.is_reference, "after_green_ncc"].mean()),
        "mean_abs_residual_translation_packed_px": float(
            np.nanmean(
                np.abs(
                    df.loc[
                        ~df.is_reference,
                        ["residual_dx_packed_px", "residual_dy_packed_px"],
                    ].to_numpy(dtype=float)
                )
            )
        ),
        "qa_csv": str(csv_path),
        "overlay_directory": str(overlay_dir),
        "interpretation": "Metrics are diagnostic, not a substitute for visual review; scene motion and occlusion can affect global scores."
    }
    (a.output_dir / "alignment_qa_summary_v1.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
