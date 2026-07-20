"""Generate a Vietnamese Markdown report from real VSL artifacts."""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(); parser.add_argument("--metrics", required=True)
    parser.add_argument("--audit", required=True); parser.add_argument("--output", default="work_dir/vsl/report.md")
    args = parser.parse_args(); metrics = json.loads(Path(args.metrics).read_text(encoding="utf-8")); audit = json.loads(Path(args.audit).read_text(encoding="utf-8"))
    best_name, best = max(metrics.items(), key=lambda item: item[1]["macro_f1"])
    rows = "\n".join(f"| {name} | {m['top1']:.4f} | {m['top5']:.4f} | {m['macro_f1']:.4f} |" for name,m in metrics.items())
    text = f"""# Báo cáo thực nghiệm VSL ST-GCN

## Kết quả

| Run | Top-1 | Top-5 | Macro F1 |
|---|---:|---:|---:|
{rows}

Cấu hình tốt nhất theo Macro F1 là **{best_name}** ({best['macro_f1']:.4f}).

## Chuẩn hóa và giới hạn đã biết

- Mỗi frame được dời về midpoint vai 11/12; một robust median shoulder scale được dùng cho toàn clip trước resampling T=100.
- Có {audit.get('quality_flag_or_fallback_count', 'N/A')} clip bị flag/fallback trong audit; chúng không bị loại để tránh làm lệch phân phối lớp.
- Dữ liệu đã được tác giả tăng cường offline bằng xoay 3D và thay đổi tốc độ, không lật ngang, nhưng không công bố tham số; online augmentation vì vậy được tắt.
- Không có signer ID/liên kết original–augmented đầy đủ; kiểm tra videoid chỉ mang tính gợi ý.
- Mô hình là ST-GCN thuần 6 khối, không phải SL-GCN đầy đủ; không có Decoupled GCN, attention hay DropGraph.

## Hướng tiếp theo

RGB fusion, joint/bone motion, spatial partition, full SL-GCN và tích hợp LLM nằm ngoài phạm vi hiện tại.
"""
    output = Path(args.output); output.parent.mkdir(parents=True, exist_ok=True); output.write_text(text, encoding="utf-8")

if __name__ == "__main__": main()
