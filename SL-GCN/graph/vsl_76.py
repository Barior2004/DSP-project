"""MediaPipe VSL topology for full-76 and reduced-62 layouts.

Node 75 is the graph/bone root. It is deliberately different from the
per-frame shoulder midpoint used only as the normalization root.
"""
from __future__ import annotations

import csv
from collections import deque
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np

POSE_NAMES = [
    "nose", "left_eye_inner", "left_eye", "left_eye_outer",
    "right_eye_inner", "right_eye", "right_eye_outer", "left_ear",
    "right_ear", "mouth_left", "mouth_right", "left_shoulder",
    "right_shoulder", "left_elbow", "right_elbow", "left_wrist",
    "right_wrist", "left_pinky_pose", "right_pinky_pose",
    "left_index_pose", "right_index_pose", "left_thumb_pose",
    "right_thumb_pose", "left_hip", "right_hip", "left_knee",
    "right_knee", "left_ankle", "right_ankle", "left_heel",
    "right_heel", "left_foot_index", "right_foot_index",
]
HAND_NAMES = [
    "wrist", "thumb_cmc", "thumb_mcp", "thumb_ip", "thumb_tip",
    "index_mcp", "index_pip", "index_dip", "index_tip", "middle_mcp",
    "middle_pip", "middle_dip", "middle_tip", "ring_mcp", "ring_pip",
    "ring_dip", "ring_tip", "pinky_mcp", "pinky_pip", "pinky_dip",
    "pinky_tip",
]
NODE_NAMES = POSE_NAMES + [f"left_hand_{x}" for x in HAND_NAMES] + [
    f"right_hand_{x}" for x in HAND_NAMES
] + ["graph_root_75"]

# BONE_PAIRS uses (child, parent). Every non-root node has exactly one parent,
# so bone generation cannot silently overwrite a joint with a second incident edge.
POSE_BONE_PAIRS = [
    (11, 75), (12, 75), (0, 75),
    (1, 0), (2, 1), (3, 2), (7, 3),
    (4, 0), (5, 4), (6, 5), (8, 6), (9, 0), (10, 0),
    (13, 11), (15, 13), (17, 15), (19, 15), (21, 15),
    (14, 12), (16, 14), (18, 16), (20, 16), (22, 16),
    (23, 11), (24, 12), (25, 23), (27, 25), (29, 27), (31, 27),
    (26, 24), (28, 26), (30, 28), (32, 28),
]
HAND_LOCAL_PAIRS = [
    (1, 0), (2, 1), (3, 2), (4, 3),
    (5, 0), (6, 5), (7, 6), (8, 7),
    (9, 0), (10, 9), (11, 10), (12, 11),
    (13, 0), (14, 13), (15, 14), (16, 15),
    (17, 0), (18, 17), (19, 18), (20, 19),
]
BONE_PAIRS = (
    POSE_BONE_PAIRS
    + [(33, 15)] + [(child + 33, parent + 33) for child, parent in HAND_LOCAL_PAIRS]
    + [(54, 16)] + [(child + 54, parent + 54) for child, parent in HAND_LOCAL_PAIRS]
)
REDUCED_REMOVED = frozenset(range(17, 23)) | frozenset(range(25, 33))
LAYOUTS = {"full_76": frozenset(), "reduced_62": REDUCED_REMOVED}


def _connected(num_nodes: int, edges: Sequence[Tuple[int, int]]) -> bool:
    neighbors = [[] for _ in range(num_nodes)]
    for a, b in edges:
        neighbors[a].append(b); neighbors[b].append(a)
    seen, queue = {0}, deque([0])
    while queue:
        for nxt in neighbors[queue.popleft()]:
            if nxt not in seen: seen.add(nxt); queue.append(nxt)
    return len(seen) == num_nodes


def symmetric_normalize(num_nodes: int, edges: Sequence[Tuple[int, int]]) -> np.ndarray:
    a = np.eye(num_nodes, dtype=np.float32)
    for source, target in edges:
        a[source, target] = a[target, source] = 1.0
    degree = a.sum(axis=1)
    inv_sqrt = np.power(degree, -0.5, where=degree > 0).astype(np.float32)
    normalized = inv_sqrt[:, None] * a * inv_sqrt[None, :]
    if not np.allclose(normalized, normalized.T, atol=1e-6):
        raise AssertionError("Normalized adjacency must be symmetric")
    if not np.isfinite(normalized).all():
        raise AssertionError("Normalized adjacency contains NaN/Inf")
    return normalized


class Graph:
    """Undirected VSL graph with a configurable 76/62-node layout."""

    def __init__(self, layout: str = "full_76", labeling_mode: str | None = None):
        if layout not in LAYOUTS:
            raise ValueError(f"Unknown layout {layout!r}; choose {tuple(LAYOUTS)}")
        removed = LAYOUTS[layout]
        self.layout = layout
        self.kept_original_indices = [i for i in range(76) if i not in removed]
        self.old_to_new = {old: new for new, old in enumerate(self.kept_original_indices)}
        self.node_names = [NODE_NAMES[i] for i in self.kept_original_indices]
        self.edges = [
            (self.old_to_new[a], self.old_to_new[b])
            for a, b in BONE_PAIRS if a not in removed and b not in removed
        ]
        self.num_node = len(self.kept_original_indices)
        self.graph_root = self.old_to_new[75]
        if self.num_node != (76 if layout == "full_76" else 62):
            raise AssertionError("Unexpected node count")
        if not _connected(self.num_node, self.edges):
            raise AssertionError(f"{layout} graph is disconnected")
        self.A = symmetric_normalize(self.num_node, self.edges)

    def get_adjacency_matrix(self, labeling_mode: str | None = None) -> np.ndarray:
        return self.A

    def export_topology(self, output_dir: str | Path) -> Tuple[Path, Path]:
        output_dir = Path(output_dir); output_dir.mkdir(parents=True, exist_ok=True)
        edge_path = output_dir / f"topology_{self.layout}.csv"
        map_path = output_dir / f"node_map_{self.layout}.csv"
        with edge_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(["source_index", "source_name", "target_index", "target_name"])
            for a, b in self.edges:
                writer.writerow([a, self.node_names[a], b, self.node_names[b]])
        with map_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle); writer.writerow(["original_index", "new_index", "name"])
            for old, new in self.old_to_new.items(): writer.writerow([old, new, NODE_NAMES[old]])
        return edge_path, map_path
