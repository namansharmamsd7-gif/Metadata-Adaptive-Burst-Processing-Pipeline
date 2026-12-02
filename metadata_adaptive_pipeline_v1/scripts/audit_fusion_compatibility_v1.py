
from pathlib import Path
import json
import csv
import numpy as np

ROOT = Path(
    "outputs/metadata_adaptive_pipeline_v1/"
    "mfa_datasets_v1/alignment_official_v1"
)

OUTPUT = Path(
    "outputs/metadata_adaptive_pipeline_v1/"
    "mfa_datasets_v1/fusion_compatibility_audit_v1"
)

OUTPUT.mkdir(parents=True, exist_ok=True)

EXPECTED_ORDER = [
    "R",
    "G_on_R_row",
    "G_on_B_row",
    "B"
]

rows = []
issues = []

npz_files = sorted(ROOT.rglob("aligned_burst_v1.npz"))

print("=" * 70)
print("DATASET-WIDE RAW FUSION COMPATIBILITY AUDIT")
print("=" * 70)
print("Scenes found:", len(npz_files))

for i, npz_path in enumerate(npz_files, 1):
    scene_id = npz_path.parent.name
    report_path = npz_path.parent / "alignment_report_v1.json"

    record = {
        "scene_id": scene_id,
        "status": "PASS",
        "issues": [],
    }

    try:
        if not report_path.exists():
            raise FileNotFoundError("Missing alignment report")

        report = json.loads(
            report_path.read_text(encoding="utf-8")
        )

        channel_order = report.get("canonical_channel_order")
        if channel_order != EXPECTED_ORDER:
            record["issues"].append(
                f"Unexpected channel order: {channel_order}"
            )

        decode_info = report.get("decode_info", [])
        if not decode_info:
            record["issues"].append("Missing decode_info")

        cfa_patterns = set()
        black_levels = set()
        white_levels = set()
        packed_shapes = set()

        for frame in decode_info:
            cfa_patterns.add(
                str(frame.get("cfa_pattern", "MISSING"))
            )

            black = frame.get("black_level_per_channel")
            white = frame.get("white_level")
            shape = frame.get("packed_shape")

            if black is not None:
                black_levels.add(tuple(black))

            if white is not None:
                white_levels.add(float(white))

            if shape is not None:
                packed_shapes.add(tuple(shape))

            positions = frame.get("canonical_positions")
            if positions is None:
                record["issues"].append(
                    "Missing canonical positions"
                )

        if len(packed_shapes) > 1:
            record["issues"].append(
                f"Inconsistent frame shapes: {packed_shapes}"
            )

        if len(black_levels) > 1:
            record["issues"].append(
                "Black levels vary within scene"
            )

        if len(white_levels) > 1:
            record["issues"].append(
                "White levels vary within scene"
            )

        if len(cfa_patterns) > 1:
            record["issues"].append(
                f"Mixed CFA patterns within scene: {cfa_patterns}"
            )

        with np.load(npz_path, allow_pickle=False) as data:
            required = {
                "aligned_burst",
                "valid_mask",
                "confidence",
                "selected_reference_index",
                "official_reference_index",
            }

            missing = required - set(data.files)

            if missing:
                record["issues"].append(
                    f"Missing NPZ keys: {missing}"
                )
            else:
                burst = data["aligned_burst"]
                mask = data["valid_mask"]
                confidence = data["confidence"]

                if burst.ndim != 4 or burst.shape[-1] != 4:
                    record["issues"].append(
                        f"Invalid burst shape: {burst.shape}"
                    )

                if mask.shape != burst.shape[:3]:
                    record["issues"].append(
                        "Validity mask shape mismatch"
                    )

                if confidence.shape != burst.shape[:3]:
                    record["issues"].append(
                        "Confidence shape mismatch"
                    )

                if not np.isfinite(burst).all():
                    record["issues"].append(
                        "Non-finite burst values"
                    )

                if not np.isfinite(confidence).all():
                    record["issues"].append(
                        "Non-finite confidence values"
                    )

                if not np.isin(mask, [0, 1]).all():
                    record["issues"].append(
                        "Unexpected validity mask values"
                    )

                if np.any(confidence < 0) or np.any(confidence > 1):
                    record["issues"].append(
                        "Confidence outside [0,1]"
                    )

                n = burst.shape[0]

                selected = int(data["selected_reference_index"])
                official = int(data["official_reference_index"])

                if not 0 <= selected < n:
                    record["issues"].append(
                        "Invalid selected reference index"
                    )

                if not 0 <= official < n:
                    record["issues"].append(
                        "Invalid official reference index"
                    )

                record.update({
                    "frame_count": n,
                    "burst_shape": str(burst.shape),
                    "dtype": str(burst.dtype),
                    "selected_reference": selected,
                    "official_reference": official,
                    "cfa_patterns": str(sorted(cfa_patterns)),
                    "black_levels": str(sorted(black_levels)),
                    "white_levels": str(sorted(white_levels)),
                    "packed_shapes": str(sorted(packed_shapes)),
                    "channel_order": str(channel_order),
                })

    except Exception as exc:
        record["issues"].append(str(exc))

    if record["issues"]:
        record["status"] = "FAIL"
        issues.append(record)

    rows.append(record)

    print(
        f"[{i}/{len(npz_files)}] "
        f"{scene_id}: {record['status']}"
    )

        # Keep the audit going even if one scene fails.

csv_path = OUTPUT / "fusion_compatibility_audit_v1.csv"

fieldnames = sorted({
    key for row in rows for key in row
})

with csv_path.open("w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(rows)

summary = {
    "scenes_found": len(npz_files),
    "scenes_passed": sum(r["status"] == "PASS" for r in rows),
    "scenes_failed": len(issues),
    "expected_channel_order": EXPECTED_ORDER,
    "issues": issues,
    "audit_csv": str(csv_path),
}

summary_path = OUTPUT / "fusion_compatibility_summary_v1.json"
summary_path.write_text(
    json.dumps(summary, indent=2),
    encoding="utf-8"
)

print("\n" + "=" * 70)
print("AUDIT SUMMARY")
print("=" * 70)
print(json.dumps(summary, indent=2))
