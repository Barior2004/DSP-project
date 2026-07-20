"""Audit the existing VSL dataset and robust shoulder-scale quality."""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from feeders.vsl_feeder import robust_clip_scale


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--output-dir", default="work_dir/vsl/audit")
    parser.add_argument("--short-list", type=int, default=100)
    args = parser.parse_args()
    root, output = Path(args.data_root), Path(args.output_dir); output.mkdir(parents=True, exist_ok=True)
    records, shapes, class_counts = [], Counter(), {}
    for split in ("train", "test"):
        split_root = root / "keypoints_splited" / split
        glosses = sorted(p.name for p in split_root.iterdir() if p.is_dir())
        class_counts[split] = len(glosses)
        for gloss in glosses:
            for path in sorted((split_root / gloss).glob("*.npy")):
                data = np.load(path, mmap_mode="r"); shapes[str(tuple(data.shape))] += 1
                scale, q = robust_clip_scale(data)
                if q.flagged or q.fallback:
                    records.append({"split": split, "gloss": gloss, "path": str(path),
                                    "clip_scale": q.clip_scale, "max_distance": q.max_distance,
                                    "ratio": q.ratio, "outlier_count": q.outlier_count,
                                    "fallback": q.fallback, "flagged": q.flagged})
    records.sort(key=lambda x: x["ratio"], reverse=True)
    fields = list(records[0]) if records else ["split", "gloss", "path", "clip_scale", "max_distance", "ratio", "outlier_count", "fallback", "flagged"]
    with (output / "shoulder_scale_quality.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields); writer.writeheader(); writer.writerows(records[:args.short_list])
    summary = {"class_counts": class_counts, "shape_counts": dict(shapes),
               "quality_flag_or_fallback_count": len(records), "short_list_size": min(len(records), args.short_list),
               "policy": "Reference only; no clips are excluded."}
    (output / "audit_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))

if __name__ == "__main__": main()
