"""VSL feeder with robust per-clip 3-D normalization.

The per-frame normalization root is the midpoint of pose shoulders 11/12.
It is intentionally different from graph_root (original node 75).
"""
from __future__ import annotations

import csv
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
from torch.utils.data import Dataset

from graph.vsl_76 import BONE_PAIRS, Graph


@dataclass
class ScaleQuality:
    clip_scale: float
    max_distance: float
    ratio: float
    outlier_count: int
    fallback: bool
    flagged: bool


def robust_clip_scale(data: np.ndarray, mad_multiplier: float = 3.0,
                      eps: float = 1e-6, flag_ratio: float = 1.5) -> Tuple[float, ScaleQuality]:
    """Estimate one shoulder scale from the original (not resampled) clip."""
    distances = np.linalg.norm(data[:, 11, :] - data[:, 12, :], axis=-1)
    valid = distances[np.isfinite(distances) & (distances > eps)]
    fallback = False
    if valid.size == 0:
        scale, max_distance, outliers, fallback = 1.0, 0.0, len(distances), True
    else:
        initial = float(np.median(valid))
        mad = float(np.median(np.abs(valid - initial)))
        if mad <= eps:
            keep = np.isclose(valid, initial, rtol=1e-5, atol=eps)
        else:
            keep = np.abs(valid - initial) <= mad_multiplier * mad
        filtered = valid[keep]
        if filtered.size == 0:
            filtered, fallback = valid, True
        scale = float(np.median(filtered))
        max_distance = float(valid.max())
        outliers = int(valid.size - filtered.size)
        if not np.isfinite(scale) or scale <= eps:
            scale, fallback = float(np.median(valid)), True
        if not np.isfinite(scale) or scale <= eps:
            scale, fallback = 1.0, True
    ratio = max_distance / scale if scale > eps else float("inf")
    quality = ScaleQuality(scale, max_distance, ratio, outliers, fallback, ratio > flag_ratio)
    return scale, quality


def uniform_resample(data: np.ndarray, target_frames: int = 100) -> np.ndarray:
    if data.ndim != 3 or data.shape[0] < 1:
        raise ValueError(f"Expected non-empty [T,V,C], got {data.shape}")
    indices = np.rint(np.linspace(0, data.shape[0] - 1, target_frames)).astype(np.int64)
    return data[indices]


def normalize_clip(data: np.ndarray, target_frames: int = 100) -> Tuple[np.ndarray, ScaleQuality]:
    data = np.asarray(data, dtype=np.float32)
    if data.ndim != 3 or data.shape[1:] != (76, 3):
        raise ValueError(f"Expected [T,76,3] xyz coordinates, got {data.shape}")
    scale, quality = robust_clip_scale(data)
    # Center each original frame, but use one robust scale for the complete clip.
    normalization_root = (data[:, 11:12, :] + data[:, 12:13, :]) * 0.5
    centered_scaled = (data - normalization_root) / scale
    centered_scaled = np.nan_to_num(centered_scaled, nan=0.0, posinf=0.0, neginf=0.0)
    return uniform_resample(centered_scaled, target_frames), quality


def bone_stream(joints: np.ndarray, graph: Graph) -> np.ndarray:
    """Generate child-parent vectors; graph_root has a zero vector by definition."""
    bones = np.zeros_like(joints)
    for original_child, original_parent in BONE_PAIRS:
        if original_child in graph.old_to_new and original_parent in graph.old_to_new:
            child = graph.old_to_new[original_child]
            parent = graph.old_to_new[original_parent]
            if child != graph.graph_root:
                bones[:, child] = joints[:, child] - joints[:, parent]
    bones[:, graph.graph_root] = 0.0
    return bones


def augmentation_family(path: Path) -> str:
    match = re.match(r"aug_(\d+)_\d+$", path.stem)
    return match.group(1) if match else path.stem


def build_manifest(data_root: str | Path, split: str) -> Tuple[List[dict], Dict[str, int]]:
    root = Path(data_root) / "keypoints_splited" / split
    classes = sorted(p.name for p in root.iterdir() if p.is_dir())
    class_to_idx = {name: i for i, name in enumerate(classes)}
    rows = [{"path": str(path), "gloss": gloss, "label": class_to_idx[gloss],
             "family": augmentation_family(path), "split": split}
            for gloss in classes for path in sorted((root / gloss).glob("*.npy"))]
    return rows, class_to_idx


def split_train_validation(rows: Sequence[dict], val_fraction: float = 0.15,
                           seed: int = 42) -> Tuple[List[dict], List[dict]]:
    """Deterministic gloss-stratified, augmentation-family-grouped split."""
    train, val = [], []
    by_gloss: Dict[str, Dict[str, List[dict]]] = {}
    for row in rows:
        by_gloss.setdefault(row["gloss"], {}).setdefault(row["family"], []).append(row)
    rng = np.random.default_rng(seed)
    for families in by_gloss.values():
        keys = sorted(families); rng.shuffle(keys)
        n_val = max(1, int(round(len(keys) * val_fraction))) if len(keys) > 1 else 0
        val_keys = set(keys[:n_val])
        for key, family_rows in families.items():
            (val if key in val_keys else train).extend(family_rows)
    return sorted(train, key=lambda x: x["path"]), sorted(val, key=lambda x: x["path"])


class VSLFeeder(Dataset):
    """Read individual VSL npy clips without OpenPose confidence assumptions."""

    def __init__(self, data_root: str | Path, split: str = "train",
                 subset: str = "all", node_layout: str = "full_76",
                 stream: str = "joint", model_type: str = "stgcn",
                 target_frames: int = 100, val_fraction: float = 0.15,
                 seed: int = 42, online_augmentation: bool = False,
                 manifest: Sequence[dict] | None = None):
        if online_augmentation:
            raise ValueError("Online augmentation is disabled for pre-augmented VSL data")
        if stream not in {"joint", "bone"} or model_type not in {"stgcn", "bilstm"}:
            raise ValueError("Unsupported stream/model_type")
        rows, self.class_to_idx = build_manifest(data_root, split) if manifest is None else (list(manifest), {})
        if split == "train" and subset in {"train", "val"} and manifest is None:
            train_rows, val_rows = split_train_validation(rows, val_fraction, seed)
            rows = train_rows if subset == "train" else val_rows
        self.samples, self.graph = rows, Graph(node_layout)
        self.stream, self.model_type, self.target_frames = stream, model_type, target_frames

    def save_class_mapping(self, path: str | Path) -> None:
        if not self.class_to_idx:
            return
        output = Path(path)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(self.class_to_idx, ensure_ascii=False, indent=2), encoding="utf-8")

    def __len__(self) -> int: return len(self.samples)

    def __getitem__(self, index: int):
        row = self.samples[index]
        clip, quality = normalize_clip(np.load(row["path"]), self.target_frames)
        clip = clip[:, self.graph.kept_original_indices, :]
        if self.stream == "bone": clip = bone_stream(clip, self.graph)
        data = clip.reshape(self.target_frames, -1) if self.model_type == "bilstm" else clip.transpose(2, 0, 1)[..., None]
        return data.astype(np.float32), int(row["label"]), index

    def top_k(self, score: np.ndarray, top_k: int) -> float:
        labels = np.asarray([row["label"] for row in self.samples])
        return float(np.mean([label in score[i].argsort()[-top_k:] for i, label in enumerate(labels)]))
