import csv
from pathlib import Path

import numpy as np
import torch

from feeders.vsl_feeder import bone_stream, normalize_clip, robust_clip_scale, uniform_resample
from graph.vsl_76 import BONE_PAIRS, Graph, REDUCED_REMOVED
from model.bilstm_vsl import Model as BiLSTM
from model.stgcn_vsl import Model as STGCN


def synthetic_clip(frames=7):
    x = np.zeros((frames, 76, 3), dtype=np.float32)
    x[:, 11] = [-1, 0, 0]; x[:, 12] = [1, 0, 0]
    x[:, 75] = [0, -0.5, 0.25]
    return x


def test_robust_per_clip_scale_and_order():
    x = synthetic_clip(); x[-1, 11] = [-5, 0, 0]; x[-1, 12] = [5, 0, 0]
    scale, quality = robust_clip_scale(x)
    assert np.isclose(scale, 2.0) and quality.flagged
    y, _ = normalize_clip(x, 100)
    assert y.shape == (100, 76, 3)
    assert np.allclose((y[:, 11] + y[:, 12]) / 2, 0, atol=1e-6)
    # Ordinary frames have shoulder distance 1 after using the same clip denominator.
    assert np.isclose(np.linalg.norm(y[0, 11] - y[0, 12]), 1.0)
    assert np.linalg.norm(y[-1, 11] - y[-1, 12]) > 1.5


def test_uniform_resample_short_and_long():
    assert uniform_resample(synthetic_clip(3), 100).shape[0] == 100
    assert uniform_resample(synthetic_clip(160), 100).shape[0] == 100


def test_graph_layouts_and_export(tmp_path):
    full, reduced = Graph("full_76"), Graph("reduced_62")
    assert full.num_node == 76 and reduced.num_node == 62
    assert set(range(76)) - set(reduced.kept_original_indices) == set(REDUCED_REMOVED)
    for graph in (full, reduced):
        assert graph.A.shape == (graph.num_node, graph.num_node)
        assert np.allclose(graph.A, graph.A.T)
        assert np.isfinite(graph.A).all()
        edge_file, map_file = graph.export_topology(tmp_path)
        assert edge_file.exists() and map_file.exists()
    assert reduced.old_to_new[75] == reduced.graph_root


def test_bone_graph_root_and_edges():
    graph = Graph("reduced_62")
    joints = synthetic_clip(2)[:, graph.kept_original_indices]
    bones = bone_stream(joints, graph)
    assert np.allclose(bones[:, graph.graph_root], 0)
    child, parent = graph.old_to_new[15], graph.old_to_new[13]
    assert np.allclose(bones[:, child], joints[:, child] - joints[:, parent])
    # BONE_PAIRS is a rooted tree: every retained node except node 75 has one parent.
    retained_children = [child for child, parent in BONE_PAIRS
                         if child in graph.old_to_new and parent in graph.old_to_new]
    assert len(retained_children) == graph.num_node - 1
    assert len(set(retained_children)) == len(retained_children)
    assert 75 not in retained_children


def test_models_have_required_shapes_and_blocks():
    g76 = STGCN(num_class=472, num_point=76, graph_args={"layout": "full_76"})
    assert len(g76.blocks) == 6
    assert [b.temporal_conv.stride[0] for b in g76.blocks] == [1, 1, 2, 1, 2, 1]
    assert g76(torch.randn(2, 3, 20, 76, 1)).shape == (2, 472)
    g62 = STGCN(num_class=472, num_point=62, graph_args={"layout": "reduced_62"})
    assert g62(torch.randn(1, 3, 20, 62, 1)).shape == (1, 472)
    lstm = BiLSTM(num_class=472, num_point=76, hidden_size=16)
    assert lstm(torch.randn(2, 20, 228)).shape == (2, 472)


def test_finite_backward_cpu():
    model = STGCN(num_class=5, num_point=62, graph_args={"layout": "reduced_62"})
    output = model(torch.randn(2, 3, 16, 62, 1))
    loss = torch.nn.functional.cross_entropy(output, torch.tensor([0, 1])); loss.backward()
    assert torch.isfinite(loss)
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
