"""Evaluate VSL checkpoints and optionally late-fuse joint/bone probabilities."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader

from feeders.vsl_feeder import VSLFeeder
from model.bilstm_vsl import Model as BiLSTM
from model.stgcn_vsl import Model as STGCN


def summarize(probabilities, labels):
    pred = probabilities.argmax(1); order = np.argsort(probabilities, axis=1)
    return {"top1": float(accuracy_score(labels, pred)),
            "top5": float(np.mean([y in row[-5:] for y, row in zip(labels, order)])),
            "macro_f1": float(f1_score(labels, pred, average="macro", zero_division=0))}


def export_predictions(output, run_name, probabilities, labels, paths):
    predictions = probabilities.argmax(1)
    with (output / f"predictions_{run_name}.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle); writer.writerow(["path", "label", "prediction", "correct"])
        writer.writerows((path, int(label), int(pred), int(label == pred))
                         for path, label, pred in zip(paths, labels, predictions))
    rows = []
    for label in sorted(set(labels.tolist())):
        mask = labels == label; class_pred = predictions[mask]
        rows.append({"label": int(label), "support": int(mask.sum()),
                     "accuracy": float(np.mean(class_pred == label)),
                     "f1": float(f1_score(mask.astype(int), (predictions == label).astype(int), zero_division=0)),
                     "error_rate": float(np.mean(class_pred != label))})
    with (output / f"per_class_{run_name}.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys()); writer.writeheader(); writer.writerows(rows)


def evaluate_checkpoint(path, data_root, batch_size=64):
    checkpoint = torch.load(path, map_location="cpu", weights_only=False); cfg = checkpoint["config"]
    layout, model_type = cfg["node_layout"], cfg["model"]; nodes = 76 if layout == "full_76" else 62
    dataset = VSLFeeder(data_root, split="test", node_layout=layout, stream=cfg["stream"], model_type=model_type, target_frames=cfg["target_frames"])
    model = BiLSTM(num_class=472, num_point=nodes) if model_type == "bilstm" else STGCN(num_class=472, num_point=nodes, graph_args={"layout": layout})
    model.load_state_dict(checkpoint["model"]); device = torch.device("cuda" if torch.cuda.is_available() else "cpu"); model.to(device).eval()
    probs, labels, paths = [], [], []
    with torch.no_grad():
        for x, y, index in DataLoader(dataset, batch_size=batch_size, shuffle=False):
            probs.append(torch.softmax(model(x.to(device)), 1).cpu().numpy()); labels.append(y.numpy())
            paths.extend(dataset.samples[i]["path"] for i in index.tolist())
    return np.concatenate(probs), np.concatenate(labels), paths, cfg


def main():
    parser = argparse.ArgumentParser(); parser.add_argument("--checkpoint", action="append", required=True)
    parser.add_argument("--data-root", required=True); parser.add_argument("--output-dir", default="work_dir/vsl/evaluation")
    args = parser.parse_args(); output = Path(args.output_dir); output.mkdir(parents=True, exist_ok=True)
    results = [evaluate_checkpoint(path, args.data_root) for path in args.checkpoint]
    reference_labels, reference_paths = results[0][1], results[0][2]
    summaries = {}
    for path, (probs, labels, paths, cfg) in zip(args.checkpoint, results):
        if not np.array_equal(labels, reference_labels) or paths != reference_paths: raise ValueError("Evaluation sample order mismatch")
        run_name = Path(path).parent.name
        summaries[run_name] = summarize(probs, labels)
        export_predictions(output, run_name, probs, labels, paths)
    if len(results) == 2:
        fused = (results[0][0] + results[1][0]) / 2.0
        summaries["late_fusion"] = summarize(fused, reference_labels)
        export_predictions(output, "late_fusion", fused, reference_labels, reference_paths)
    (output / "metrics.json").write_text(json.dumps(summaries, indent=2), encoding="utf-8")
    print(json.dumps(summaries, indent=2))

if __name__ == "__main__": main()
