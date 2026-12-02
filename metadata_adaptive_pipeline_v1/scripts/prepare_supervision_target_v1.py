
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent.parent

sys.path.insert(0, str(SCRIPT_DIR))
import align_burst_v1 as align


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset-root", type=Path, required=True)
    p.add_argument("--scene", required=True)
    p.add_argument("--metadata-reference-index", type=int, required=True)
    p.add_argument("--output-root", type=Path, required=True)
    p.add_argument("--flow-scale", type=float, default=0.5)
    p.add_argument("--fb-threshold", type=float, default=1.5)
    return p.parse_args()


def decode(path: Path):
    packed, valid, metadata = align.decode_pack_dng(path)

    packed = np.asarray(packed, dtype=np.float32)
    valid = np.asarray(valid).astype(bool)

    if packed.ndim != 3 or packed.shape[-1] != 4:
        raise ValueError(
            f"Expected packed RAW [H,W,4], got {packed.shape}: {path}"
        )

    # Decoder returns validity per Bayer channel: [H,W,4].
    # Collapse to a spatial mask: [H,W].
    if valid.ndim == 3 and valid.shape == packed.shape:
        valid = np.all(valid, axis=-1)

    if valid.shape != packed.shape[:2]:
        raise ValueError(
            f"Validity shape {valid.shape} does not match "
            f"RAW spatial shape {packed.shape[:2]}"
        )

    return packed, valid, metadata


def main():
    args = parse_args()

    scene = args.scene
    burst_dir = args.dataset_root / "bursts" / scene
    result_dir = args.dataset_root / "results_20171023" / scene

    target_path = result_dir / "merged.dng"
    reference_file = result_dir / "reference_frame.txt"

    if not target_path.exists():
        raise FileNotFoundError(target_path)

    if not reference_file.exists():
        raise FileNotFoundError(reference_file)

    official_index = int(reference_file.read_text().strip())
    metadata_index = args.metadata_reference_index

    official_path = burst_dir / f"payload_N{official_index:03d}.dng"
    metadata_path = burst_dir / f"payload_N{metadata_index:03d}.dng"

    for path in (official_path, metadata_path):
        if not path.exists():
            raise FileNotFoundError(path)

    print(f"\nScene: {scene}")
    print(f"Official reference: N{official_index:03d}")
    print(f"Metadata reference: N{metadata_index:03d}")
    print("Decoding RAW files...")

    metadata_raw, metadata_valid, metadata_info = decode(metadata_path)
    official_raw, official_valid, official_info = decode(official_path)
    target_raw, target_valid, target_info = decode(target_path)

    if not (
        metadata_raw.shape == official_raw.shape == target_raw.shape
    ):
        raise ValueError(
            "RAW geometry mismatch:\n"
            f"metadata={metadata_raw.shape}\n"
            f"official={official_raw.shape}\n"
            f"target={target_raw.shape}"
        )

    print("Estimating metadata-reference -> official-reference map...")

    reference_luma = align.green_luma(metadata_raw)
    moving_luma = align.green_luma(official_raw)

    map_x, map_y, flow_valid, confidence, flow_stats = (
        align.dense_inverse_map(
            reference_luma,
            moving_luma,
            args.flow_scale,
            args.fb_threshold,
        )
    )

    print("Warping HDR+ target into metadata-reference coordinates...")

    warped_target = np.stack(
        [
            cv2.remap(
                target_raw[..., channel],
                map_x,
                map_y,
                interpolation=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=0,
            )
            for channel in range(4)
        ],
        axis=-1,
    ).astype(np.float32)

    warped_target_valid = cv2.remap(
        target_valid.astype(np.uint8),
        map_x,
        map_y,
        interpolation=cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    ).astype(bool)

    # Record individual mask coverage for diagnostics.
    mask_stats = {
        "flow_valid_fraction": float(flow_valid.mean()),
        "target_valid_fraction_after_warp": float(
            warped_target_valid.mean()
        ),
        "metadata_reference_valid_fraction": float(
            metadata_valid.mean()
        ),
        "official_reference_valid_fraction": float(
            official_valid.mean()
        ),
    }

    # The official reference is used to estimate the transformation.
    # It is not required to be valid for the metadata-policy training pair.
    combined_valid = (
        flow_valid
        & warped_target_valid
        & metadata_valid
    )

    warped_target[~combined_valid] = 0.0

    valid_fraction = float(combined_valid.mean())

    output_dir = args.output_root / "metadata" / scene
    output_dir.mkdir(parents=True, exist_ok=True)

    output_npz = output_dir / "target_raw_aligned_v1.npz"
    output_json = output_dir / "target_registration_report_v1.json"

    np.savez_compressed(
        output_npz,
        target_raw=warped_target,
        valid_mask=combined_valid.astype(np.uint8),
        flow_valid=flow_valid.astype(np.uint8),
        flow_confidence=confidence.astype(np.float16),
        metadata_reference_index=np.int32(metadata_index),
        official_reference_index=np.int32(official_index),
        channel_order=np.asarray(
            ["R", "G_on_R_row", "G_on_B_row", "B"]
        ),
    )

    report = {
        "scene_id": scene,
        "status": "prepared",
        "target_source": str(target_path),
        "metadata_reference": str(metadata_path),
        "official_reference": str(official_path),
        "metadata_reference_index": metadata_index,
        "official_reference_index": official_index,
        "raw_shape": list(warped_target.shape),
        "channel_order": [
            "R",
            "G_on_R_row",
            "G_on_B_row",
            "B",
        ],
        "valid_fraction": valid_fraction,
        "mask_statistics": mask_stats,
        "flow_statistics": flow_stats,
        "metadata_decoder_info": metadata_info,
        "official_decoder_info": official_info,
        "target_decoder_info": target_info,
        "warning": (
            "Prepared target only. Registration and radiometric "
            "compatibility still require visual and quantitative QA."
        ),
    }

    output_json.write_text(
        json.dumps(report, indent=2, default=str),
        encoding="utf-8",
    )

    print("\n========== RESULT ==========")
    print(f"Output: {output_npz}")
    print(f"Report: {output_json}")
    print(f"Target shape: {warped_target.shape}")
    print(f"Valid fraction: {valid_fraction:.4%}")
    print(f"Mask statistics: {mask_stats}")
    print(f"Flow statistics: {flow_stats}")
    print("============================")


if __name__ == "__main__":
    main()
