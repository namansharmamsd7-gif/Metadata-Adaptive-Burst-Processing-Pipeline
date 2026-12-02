
from pathlib import Path
import json
import csv
from collections import Counter

ROOT = Path(
    "outputs/metadata_adaptive_pipeline_v1/"
    "mfa_datasets_v1/alignment_official_v1"
)

OUTPUT = Path(
    "outputs/metadata_adaptive_pipeline_v1/"
    "mfa_datasets_v1/cfa_mapping_audit_v2"
)

OUTPUT.mkdir(parents=True, exist_ok=True)

EXPECTED_CHANNEL_ORDER = [
    "R",
    "G_on_R_row",
    "G_on_B_row",
    "B"
]


def expected_canonical_positions(labels):
    """
    labels are row-major CFA tile labels:
    [top-left, top-right, bottom-left, bottom-right]

    Reconstruct the same ordering used by align_burst_v1.py.
    """
    if len(labels) != 4:
        raise ValueError("CFA tile must contain exactly 4 labels")

    positions = {
        (y, x): labels[y * 2 + x]
        for y in range(2)
        for x in range(2)
    }

    red = [p for p, label in positions.items() if label == "R"]
    blue = [p for p, label in positions.items() if label == "B"]
    greens = [p for p, label in positions.items() if label == "G"]

    if len(red) != 1 or len(blue) != 1 or len(greens) != 2:
        raise ValueError(
            f"Unsupported Bayer arrangement: {labels}"
        )

    return [
        list(red[0]),
        list(sorted(greens)[0]),
        list(sorted(greens)[1]),
        list(blue[0])
    ]


npz_files = sorted(ROOT.rglob("aligned_burst_v1.npz"))

rows = []
issues = []
tile_counter = Counter()

print("=" * 70)
print("CFA CANONICAL MAPPING AUDIT V2")
print("=" * 70)
print("Scenes found:", len(npz_files))

for index, npz_path in enumerate(npz_files, 1):
    scene_id = npz_path.parent.name
    report_path = npz_path.parent / "alignment_report_v1.json"

    record = {
        "scene_id": scene_id,
        "status": "PASS",
        "frame_count": 0,
        "channel_order_valid": False,
        "cfa_frames_checked": 0,
        "cfa_patterns": "",
        "issues": []
    }

    try:
        if not report_path.exists():
            raise FileNotFoundError("Missing alignment report")

        report = json.loads(
            report_path.read_text(encoding="utf-8")
        )

        channel_order = report.get("canonical_channel_order")

        if channel_order != EXPECTED_CHANNEL_ORDER:
            record["issues"].append(
                f"Unexpected channel order: {channel_order}"
            )
        else:
            record["channel_order_valid"] = True

        decode_info = report.get("decode_info", [])

        if not decode_info:
            record["issues"].append("Missing decode_info")

        patterns = []

        for frame_index, frame in enumerate(decode_info):
            labels = frame.get("cfa_tile_labels_row_major")
            actual_positions = frame.get("canonical_positions")

            if labels is None:
                record["issues"].append(
                    f"Frame {frame_index}: missing CFA tile labels"
                )
                continue

            labels = [str(x).upper() for x in labels]
            tile_counter[tuple(labels)] += 1

            try:
                expected_positions = expected_canonical_positions(labels)
            except ValueError as exc:
                record["issues"].append(
                    f"Frame {frame_index}: {exc}"
                )
                continue

            if actual_positions is None:
                record["issues"].append(
                    f"Frame {frame_index}: missing canonical positions"
                )
                continue

            actual_positions = [
                list(map(int, p)) for p in actual_positions
            ]

            if actual_positions != expected_positions:
                record["issues"].append(
                    f"Frame {frame_index}: canonical mapping mismatch; "
                    f"expected {expected_positions}, "
                    f"found {actual_positions}"
                )
                continue

            patterns.append("".join(labels))
            record["cfa_frames_checked"] += 1

        if patterns:
            record["cfa_patterns"] = ";".join(sorted(set(patterns)))

        if record["cfa_frames_checked"] != len(decode_info):
            record["issues"].append(
                "Not all frames passed CFA mapping validation"
            )

        # Verify NPZ frame count against report frame count.
        import numpy as np

        with np.load(npz_path, allow_pickle=False) as data:
            if "aligned_burst" not in data:
                record["issues"].append(
                    "Missing aligned_burst array"
                )
            else:
                burst = data["aligned_burst"]
                record["frame_count"] = int(burst.shape[0])

                if record["frame_count"] != len(decode_info):
                    record["issues"].append(
                        "NPZ frame count does not match decode_info"
                    )

                if burst.ndim != 4 or burst.shape[-1] != 4:
                    record["issues"].append(
                        f"Unexpected packed burst shape: {burst.shape}"
                    )

    except Exception as exc:
        record["issues"].append(str(exc))

    if record["issues"]:
        record["status"] = "FAIL"
        issues.append(record)

    rows.append(record)

    print(
        f"[{index}/{len(npz_files)}] "
        f"{scene_id}: {record['status']}"
    )


csv_path = OUTPUT / "cfa_mapping_audit_v2.csv"

fieldnames = [
    "scene_id",
    "status",
    "frame_count",
    "channel_order_valid",
    "cfa_frames_checked",
    "cfa_patterns",
    "issues"
]

with csv_path.open("w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=fieldnames)
    writer.writeheader()

    for row in rows:
        row = row.copy()
        row["issues"] = " | ".join(row["issues"])
        writer.writerow(row)


summary = {
    "scenes_found": len(npz_files),
    "scenes_passed": sum(r["status"] == "PASS" for r in rows),
    "scenes_failed": len(issues),
    "frames_checked": sum(
        r["cfa_frames_checked"] for r in rows
    ),
    "channel_order_expected": EXPECTED_CHANNEL_ORDER,
    "cfa_tile_patterns_found": {
        "".join(k): v for k, v in sorted(tile_counter.items())
    },
    "issues": issues,
    "audit_csv": str(csv_path)
}

summary_path = OUTPUT / "cfa_mapping_summary_v2.json"

summary_path.write_text(
    json.dumps(summary, indent=2),
    encoding="utf-8"
)

print("\n" + "=" * 70)
print("CFA AUDIT SUMMARY")
print("=" * 70)
print(json.dumps(summary, indent=2))
