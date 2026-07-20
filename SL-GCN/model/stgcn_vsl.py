"""Plain six-block ST-GCN for VSL.

This is intentionally a simple original-style ST-GCN: fixed symmetric adjacency,
no Decoupled GCN, spatial/temporal/channel attention, or DropGraph.
"""
from __future__ import annotations

import importlib
import torch
from torch import nn


class SpatialGraphConv(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, adjacency: torch.Tensor):
        super().__init__()
        self.register_buffer("adjacency", adjacency.float())
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Keep graph propagation in FP32 under AMP to avoid fp16 einsum instability.
        with torch.autocast(device_type=x.device.type, enabled=False):
            propagated = torch.einsum("nctv,vw->nctw", x.float(), self.adjacency)
        return self.conv(propagated.to(dtype=x.dtype))


class STGCNBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, adjacency: torch.Tensor,
                 stride: int = 1, residual: bool = True):
        super().__init__()
        self.gcn = SpatialGraphConv(in_channels, out_channels, adjacency)
        self.spatial_bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.temporal_conv = nn.Conv2d(out_channels, out_channels, (9, 1),
                                       stride=(stride, 1), padding=(4, 0), bias=False)
        self.temporal_bn = nn.BatchNorm2d(out_channels)
        if not residual:
            self.residual = None
        elif in_channels == out_channels and stride == 1:
            self.residual = nn.Identity()
        else:
            self.residual = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1, stride=(stride, 1), bias=False),
                nn.BatchNorm2d(out_channels),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = 0 if self.residual is None else self.residual(x)
        y = self.relu(self.spatial_bn(self.gcn(x)))
        y = self.temporal_bn(self.temporal_conv(y))
        return self.relu(y + residual)


class Model(nn.Module):
    CHANNELS = ((3, 64, 1), (64, 64, 1), (64, 128, 2),
                (128, 128, 1), (128, 256, 2), (256, 256, 1))

    def __init__(self, num_class=472, num_point=76, num_person=1,
                 graph="graph.vsl_76.Graph", graph_args=None, in_channels=3, **kwargs):
        super().__init__()
        graph_args = graph_args or {"layout": "full_76"}
        module_name, class_name = graph.rsplit(".", 1)
        graph_obj = getattr(importlib.import_module(module_name), class_name)(**graph_args)
        if graph_obj.num_node != num_point:
            raise ValueError(f"Graph has {graph_obj.num_node} nodes, model configured for {num_point}")
        adjacency = torch.from_numpy(graph_obj.A)
        self.data_bn = nn.BatchNorm1d(num_person * in_channels * num_point)
        self.blocks = nn.ModuleList([
            STGCNBlock(cin, cout, adjacency, stride, residual=(i != 0))
            for i, (cin, cout, stride) in enumerate(self.CHANNELS)
        ])
        self.fc = nn.Linear(256, num_class)
        self.num_person, self.num_point, self.in_channels = num_person, num_point, in_channels

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 5:
            raise ValueError(f"Expected [N,C,T,V,M], got {tuple(x.shape)}")
        n, c, t, v, m = x.shape
        if (c, v, m) != (self.in_channels, self.num_point, self.num_person):
            raise ValueError("Input channel/node/person dimensions do not match model")
        x = x.permute(0, 4, 3, 1, 2).contiguous().view(n, m * v * c, t)
        x = self.data_bn(x)
        x = x.view(n, m, v, c, t).permute(0, 1, 3, 4, 2).reshape(n * m, c, t, v)
        for block in self.blocks:
            x = block(x)
        x = x.mean(dim=(2, 3)).view(n, m, -1).mean(dim=1)
        return self.fc(x)
