"""ParticleNet: jet tagging via particle clouds (dynamic-graph EdgeConv).

Paper: Qu & Gouskos (2019), arXiv:1902.08570.

Ported from weaver-core (MIT License, Copyright (c) 2020 Huilin Qu):
https://github.com/hqucms/weaver-core/blob/main/weaver/nn/model/ParticleNet.py
"""

from __future__ import annotations

import torch
import torch.nn as nn

from .particle_transformer import SequenceTrimmer
from .registry import register_model


def pairwise_distance(x: torch.Tensor) -> torch.Tensor:
    # x: (N, C, P) -> (N, P, P) squared euclidean distance
    inner = -2 * torch.matmul(x.transpose(2, 1), x)
    xx = torch.sum(x**2, dim=1, keepdim=True)
    return (xx.transpose(2, 1) + inner + xx).clamp(min=0)


def knn(x: torch.Tensor, k: int) -> torch.Tensor:
    # nearest k neighbours excluding self: (N, P, k)
    return pairwise_distance(x).topk(k=k + 1, dim=-1, largest=False, sorted=True)[1][:, :, 1:]


def get_graph_feature(x: torch.Tensor, k: int, idx: torch.Tensor) -> torch.Tensor:
    # x: (N, C, P), idx: (N, P, k) -> (N, 2C, P, k) = [x_i, x_j - x_i]
    batch_size, num_dims, num_points = x.size()
    idx_base = torch.arange(0, batch_size, device=x.device).view(-1, 1, 1) * num_points
    flat_idx = (idx + idx_base).reshape(-1)
    fts = x.transpose(2, 1).reshape(-1, num_dims)[flat_idx, :]
    fts = fts.view(batch_size, num_points, k, num_dims).permute(0, 3, 1, 2).contiguous()
    xc = x.unsqueeze(-1).expand(-1, -1, -1, k)
    return torch.cat((xc, fts - xc), dim=1)


class EdgeConvBlock(nn.Module):
    def __init__(self, k: int, in_feat: int, out_feats: list[int]):
        super().__init__()
        self.k = k
        layers = []
        for i, out in enumerate(out_feats):
            layers.append(
                nn.Sequential(
                    nn.Conv2d(
                        2 * in_feat if i == 0 else out_feats[i - 1], out, kernel_size=1, bias=False
                    ),
                    nn.BatchNorm2d(out),
                    nn.ReLU(),
                )
            )
        self.convs = nn.Sequential(*layers)
        if in_feat == out_feats[-1]:
            self.sc = None
        else:
            self.sc = nn.Sequential(
                nn.Conv1d(in_feat, out_feats[-1], kernel_size=1, bias=False),
                nn.BatchNorm1d(out_feats[-1]),
            )
        self.sc_act = nn.ReLU()

    def forward(self, points: torch.Tensor, features: torch.Tensor) -> torch.Tensor:
        idx = knn(points, self.k)
        fts = self.convs(get_graph_feature(features, self.k, idx)).mean(dim=-1)  # (N, C_out, P)
        sc = features if self.sc is None else self.sc(features)
        return self.sc_act(sc + fts)


@register_model("particle_net")
class ParticleNet(nn.Module):
    """ParticleNet.

    forward(points, features, mask=None):
        points: (N, Cp, P) coordinates for the first kNN (e.g. deta, dphi)
        features: (N, C, P)
        mask: (N, 1, P), 1 for real particles
    """

    default_inputs = {"points": "pf_points", "features": "pf_features", "mask": "pf_mask"}

    def __init__(
        self,
        input_dim: int,
        num_classes: int,
        conv_params: list = ((16, (64, 64, 64)), (16, (128, 128, 128)), (16, (256, 256, 256))),
        fc_params: list = ((256, 0.1),),
        use_fusion: bool = True,
        use_fts_bn: bool = True,
        use_counts: bool = True,
        trim: bool = True,
        for_inference: bool = False,
    ):
        super().__init__()
        self.for_inference = for_inference
        self.trimmer = SequenceTrimmer(enabled=trim and not for_inference)
        self.bn_fts = nn.BatchNorm1d(input_dim) if use_fts_bn else None
        self.use_counts = use_counts

        self.edge_convs = nn.ModuleList()
        for i, (k, channels) in enumerate(conv_params):
            in_feat = input_dim if i == 0 else conv_params[i - 1][1][-1]
            self.edge_convs.append(EdgeConvBlock(k=k, in_feat=in_feat, out_feats=list(channels)))

        self.fusion_block = None
        in_chn = conv_params[-1][1][-1]
        if use_fusion:
            fusion_in = sum(c[-1] for _, c in conv_params)
            in_chn = int(min(max((fusion_in // 128) * 128, 128), 1024))
            self.fusion_block = nn.Sequential(
                nn.Conv1d(fusion_in, in_chn, kernel_size=1, bias=False),
                nn.BatchNorm1d(in_chn),
                nn.ReLU(),
            )

        fcs: list[nn.Module] = []
        for channels, drop_rate in fc_params:
            fcs.append(nn.Sequential(nn.Linear(in_chn, channels), nn.ReLU(), nn.Dropout(drop_rate)))
            in_chn = channels
        fcs.append(nn.Linear(in_chn, num_classes))
        self.fc = nn.Sequential(*fcs)
        # large shift pushes padded points out of every kNN neighbourhood
        self.coord_shift = 1e9

    def forward(
        self, points: torch.Tensor, features: torch.Tensor, mask: torch.Tensor | None = None
    ):
        with torch.no_grad():
            points, features, mask = self.trimmer(points, features, mask)
            padding_mask = ~mask  # (N, 1, P)
            counts = mask.float().sum(dim=-1).clamp(min=1)

        fts = self.bn_fts(features) if self.bn_fts is not None else features
        fts = fts.masked_fill(padding_mask, 0)
        coord_shift = self.coord_shift if fts.dtype == torch.float32 else 99.0
        outputs = []
        for i, conv in enumerate(self.edge_convs):
            pts = (points if i == 0 else fts).masked_fill(padding_mask, coord_shift)
            fts = conv(pts, fts).masked_fill(padding_mask, 0)
            outputs.append(fts)
        if self.fusion_block is not None:
            fts = self.fusion_block(torch.cat(outputs, dim=1)).masked_fill(padding_mask, 0)

        x = fts.sum(dim=-1) / counts if self.use_counts else fts.mean(dim=-1)
        out = self.fc(x)
        if self.for_inference:
            out = torch.softmax(out, dim=1)
        return out
