"""Frozen random EdgeConv encoder of PointELM++.

The encoder is a stack of EdgeConv layers whose weights keep their random initial
values. For each point, a layer builds edge features to its k nearest neighbours,
applies a shared 1x1 convolution with batch normalisation (default statistics) and
LeakyReLU, and takes the maximum over the neighbours. The outputs of all layers are
concatenated and projected to ``channels`` coordinates.

With ``context=True`` (the default for part segmentation) every point feature is
concatenated with the mean feature of its object and with a 64-dimensional random
code of the object category, which gives 1024 + 1024 + 64 = 2112 coordinates.

The random weights are drawn in the same order as the DGCNN classifier used by
PointELM, so a given seed yields exactly the encoder used in the paper.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

#: input width of the projection for 1, 2, 3 and 4 EdgeConv layers
_PROJ_IN = (0, 64, 128, 256, 512)
_EDGE = ((6, 64), (128, 64), (128, 128), (256, 256))


def set_exact_math() -> None:
    """Disable TF32 so that results do not depend on the GPU generation."""
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def _dgcnn_weights(seed: int, init: str = 'pointelm', a: float = .1):
    """Random weights of a DGCNN classifier, drawn in its construction order.

    Construction draws the default initialisation of every layer (including the
    classifier layers, which are discarded here). With ``init='pointelm'`` (the
    encoder of PointELM), the EdgeConv weights are then re-drawn as
    uniform -> normal -> orthogonal(gain 1.6) -> Kaiming-uniform(a); with
    ``init='default'`` (the reference DGCNN), they keep the default initialisation.
    The projection always keeps its default initialisation.
    """
    if init not in ('pointelm', 'default'):
        raise ValueError("init must be 'pointelm' or 'default'")
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(int(seed))
        edges = [nn.Conv2d(i, o, 1, bias=False) for i, o in _EDGE]
        proj = nn.Conv1d(512, 1024, 1, bias=False)
        nn.Linear(2048, 512, bias=False), nn.Linear(512, 256), nn.Linear(256, 15)  # RNG parity
        if init == 'pointelm':
            for conv in edges:
                nn.init.uniform_(conv.weight, 0, 1)
                nn.init.normal_(conv.weight)
                nn.init.orthogonal_(conv.weight, gain=1.6)
                nn.init.kaiming_uniform_(conv.weight, a=float(a))
    return [c.weight.detach().clone() for c in edges], proj.weight.detach().clone()


def _category_weights(seed: int, categories: int = 16) -> torch.Tensor:
    """Random 64 x 16 category projection, drawn as in the PointELM++ stem encoder."""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(int(seed))
        edge = nn.Conv2d(6, 64, 1, bias=True)
        cat = nn.Conv1d(categories, 64, 1, bias=False)
        nn.Conv1d(192, 128, 1, bias=True)  # RNG parity
        for w in (edge.weight, cat.weight):
            nn.init.kaiming_normal_(w, a=.2, mode='fan_in', nonlinearity='leaky_relu')
    return cat.weight.detach().clone()


def knn(x: torch.Tensor, k: int) -> torch.Tensor:
    """Indices of the k nearest neighbours (including the point itself); x: (B, C, N)."""
    inner = -2 * torch.matmul(x.transpose(2, 1), x)
    xx = torch.sum(x ** 2, dim=1, keepdim=True)
    return (-xx - inner - xx.transpose(2, 1)).topk(k=k, dim=-1)[1]


def edge_features(x: torch.Tensor, k: int) -> torch.Tensor:
    """EdgeConv input [x_j - x_i, x_i] of shape (B, 2C, N, k)."""
    b, c, n = x.shape
    idx = (knn(x, k) + torch.arange(b, device=x.device).view(-1, 1, 1) * n).view(-1)
    x = x.transpose(2, 1).contiguous()
    nb = x.view(b * n, -1)[idx, :].view(b, n, k, c)
    x = x.view(b, n, 1, c).repeat(1, 1, k, 1)
    return torch.cat((nb - x, x), dim=3).permute(0, 3, 1, 2).contiguous()


class FrozenEncoder(nn.Module):
    """Frozen random EdgeConv encoder.

    Args:
        seed: seed of the random weights.
        layers: number of EdgeConv layers (1-4). PointELM++ uses 2.
        k: neighbourhood size. PointELM++ uses 80.
        channels: output channels of the projection (<= 1024).
        context: append the object-mean feature and the category code.
        categories: number of object categories (16 for ShapeNetPart); 0 disables the code.
        init: 'pointelm' (part and scene segmentation, ScanObjectNN) or 'default'
            (ModelNet40); see :func:`_dgcnn_weights`.
        a: Kaiming parameter of the 'pointelm' initialisation.
    """

    def __init__(self, seed: int = 0, layers: int = 2, k: int = 80, channels: int = 1024,
                 context: bool = True, categories: int = 16, init: str = 'pointelm', a: float = .1):
        super().__init__()
        if not 1 <= layers <= 4 or not 1 <= channels <= 1024:
            raise ValueError('layers must be in 1..4 and channels in 1..1024')
        self.layers, self.k, self.channels, self.context = layers, k, channels, context
        edges, proj = _dgcnn_weights(seed, init, a)
        self.edges = nn.ModuleList()
        for (i, o), w in zip(_EDGE[:layers], edges):
            conv = nn.Conv2d(i, o, 1, bias=False)
            conv.weight.data.copy_(w)
            self.edges.append(nn.Sequential(conv, nn.BatchNorm2d(o), nn.LeakyReLU(.2)))
        self.register_buffer('proj', proj)  # (1024, 512, 1); sliced at run time
        self.bn = nn.BatchNorm1d(1024)
        self.categories = categories
        if categories:
            self.register_buffer('cat_weight', _category_weights(seed, categories))
        self.eval().requires_grad_(False)

    @property
    def dim(self) -> int:
        return self.channels * (2 if self.context else 1) + (64 if self.categories else 0)

    def spatial(self, xyz: torch.Tensor) -> torch.Tensor:
        """xyz: (B, 3, N) -> local features (B, channels, N)."""
        x, outs = xyz, []
        for block in self.edges:
            x = block(edge_features(x, self.k)).max(dim=-1).values
            outs.append(x)
        h = F.conv1d(torch.cat(outs, 1), self.proj[:, :_PROJ_IN[self.layers]])
        return F.leaky_relu(self.bn(h), .2)[:, :self.channels]

    def category_code(self, category: torch.Tensor) -> torch.Tensor:
        """category: (B,) integer -> (B, 64, 1)."""
        onehot = F.one_hot(category, self.categories).float().unsqueeze(-1)
        c = F.conv1d(onehot, self.cat_weight)
        c = F.layer_norm(c.transpose(1, 2), (64,)).transpose(1, 2).contiguous()
        return F.leaky_relu(c, .2)

    @torch.inference_mode()
    def forward(self, xyz: torch.Tensor, category: torch.Tensor | None = None) -> torch.Tensor:
        """xyz: (B, 3, N); category: (B,) -> features (B, dim, N)."""
        local = self.spatial(xyz)
        parts = [local]
        if self.context:
            parts.append(local.mean(-1, keepdim=True).expand_as(local))
        if self.categories:
            if category is None:
                raise ValueError('category is required when categories > 0')
            parts.append(self.category_code(category).expand(-1, -1, local.shape[-1]))
        return torch.cat(parts, 1)

    def encode(self, points: np.ndarray, category: int | None = None) -> np.ndarray:
        """Encode one cloud. points: (N, 3) -> float32 array (N, dim)."""
        device = self.proj.device
        x = torch.from_numpy(np.array(points, dtype=np.float32)).to(device).T.unsqueeze(0).contiguous()
        c = None if category is None else torch.tensor([int(category)], device=device)
        return self(x, c).squeeze(0).T.contiguous().cpu().numpy()

    @torch.inference_mode()
    def global_features(self, clouds: np.ndarray, pool: str = 'maxmean', batch: int = 16) -> np.ndarray:
        """One vector per cloud for classification. clouds: (B, N, 3) -> float32 (B, D).

        ``pool='maxmean'`` concatenates the maximum and the mean of the local features
        over the points (D = 2 * channels); ``pool='mean'`` keeps the mean (D = channels).
        """
        if pool not in ('maxmean', 'mean'):
            raise ValueError("pool must be 'maxmean' or 'mean'")
        device = self.proj.device
        out = []
        for at in range(0, len(clouds), batch):
            x = torch.as_tensor(np.array(clouds[at:at + batch], dtype=np.float32), device=device)
            local = self.spatial(x.transpose(1, 2).contiguous())
            v = local.mean(-1) if pool == 'mean' else torch.cat((local.amax(-1), local.mean(-1)), 1)
            out.append(v.cpu().numpy())
        return np.concatenate(out).astype(np.float32)
