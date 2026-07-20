"""Create publication-ready VSL result plots from evaluation artifacts."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


def main():
    parser = argparse.ArgumentParser(); parser.add_argument("--metrics", required=True)
    parser.add_argument("--output-dir", default="work_dir/vsl/figures")
    args = parser.parse_args(); out = Path(args.output_dir); out.mkdir(parents=True, exist_ok=True)
    metrics = json.loads(Path(args.metrics).read_text(encoding="utf-8"))
    table = pd.DataFrame(metrics).T.reset_index(names="run")
    table.to_csv(out / "model_comparison.csv", index=False)
    sns.set_theme(style="whitegrid", context="talk")
    long = table.melt(id_vars="run", value_vars=["top1", "top5", "macro_f1"], var_name="metric", value_name="score")
    fig, ax = plt.subplots(figsize=(12, 6)); sns.barplot(long, x="run", y="score", hue="metric", palette="mako", ax=ax)
    ax.set(title="VSL model comparison", xlabel="", ylabel="Score", ylim=(0, 1)); ax.tick_params(axis="x", rotation=20)
    fig.tight_layout(); fig.savefig(out / "model_comparison.png", dpi=180); plt.close(fig)

if __name__ == "__main__": main()
