"""Exemplar-node RBF hidden layer and closed-form readout from sufficient statistics.

The output weights solve (G + lambda I) W = B with G = Phi^T Phi and B = Phi^T Y,
which are sums over training samples. They are accumulated in double precision in
one pass, so the N x H activation matrix is never stored. Because the node order is
nested, the leading H' x H' block of G and the first H' rows of B are the
statistics of the model with the first H' nodes. Because the statistics are
additive, new labelled data are absorbed exactly by adding their contributions.
"""
from __future__ import annotations

import numpy as np
import torch


class RBFLayer:
    """phi_j(z) = exp(-gamma ||z - u_j||^2 / r^2) with exemplar centres u_j.

    Distances are computed in double precision on features centred by the mean of
    the centres, which keeps the expansion ||a||^2 + ||b||^2 - 2 a.b accurate.
    """

    def __init__(self, centers: np.ndarray, radius: float, gamma: float = 1e-3, device: str = 'cuda'):
        self.centers = np.asarray(centers, np.float32)
        self.radius, self.gamma, self.device = float(radius), float(gamma), device
        self.offset = torch.as_tensor(self.centers.astype(np.float64).mean(0), device=device)
        self._c = torch.as_tensor(self.centers, device=device).double() - self.offset
        self._cn = self._c.square().sum(1)

    @property
    def size(self) -> int:
        return len(self.centers)

    def __call__(self, z, nodes: int | None = None) -> torch.Tensor:
        """Activations (n, nodes) in float64 for features z (n, D)."""
        h = self.size if nodes is None else nodes
        x = torch.as_tensor(z, device=self.device).double() - self.offset
        sq = x.square().sum(1, keepdim=True) + self._cn[:h] - 2 * x @ self._c[:h].T
        return (-self.gamma * sq.clamp_min(0) / self.radius ** 2).exp()


def targets(labels, classes: int, device: str = 'cuda') -> torch.Tensor:
    """+1 / -1 target coding."""
    y = _labels(labels, device)
    return torch.nn.functional.one_hot(y, classes).double() * 2 - 1


def _labels(labels, device) -> torch.Tensor:
    if isinstance(labels, torch.Tensor):
        return labels.reshape(-1).to(device).long()
    return torch.as_tensor(np.asarray(labels).reshape(-1), device=device).long()


class SufficientStatistics:
    """G = Phi^T Phi and B = Phi^T Y in float64, optionally kept per class.

    Args:
        nodes: number of hidden nodes H.
        classes: number of labels C.
        per_class: keep G_c and B_c for every class, so that class weights can be
            changed after the fact (C times the memory).
    """

    def __init__(self, nodes: int, classes: int, per_class: bool = False, device: str = 'cuda'):
        self.nodes, self.classes, self.per_class, self.device = nodes, classes, per_class, device
        shape = (classes, nodes, nodes) if per_class else (nodes, nodes)
        self.G = torch.zeros(shape, device=device, dtype=torch.float64)
        self.B = torch.zeros(shape[:-2] + (nodes, classes), device=device, dtype=torch.float64)
        self.counts = torch.zeros(classes, device=device, dtype=torch.float64)

    def add(self, phi: torch.Tensor, labels) -> 'SufficientStatistics':
        """Add the contribution of samples with activations ``phi`` (n, H) and integer labels."""
        y = _labels(labels, self.device)
        t = targets(y, self.classes, self.device)
        self.counts += torch.bincount(y, minlength=self.classes).double()
        if not self.per_class:
            self.G += phi.T @ phi
            self.B += phi.T @ t
        else:
            for c in torch.unique(y).tolist():
                m = y == c
                self.G[c] += phi[m].T @ phi[m]
                self.B[c] += phi[m].T @ t[m]
        return self

    def merge(self, other: 'SufficientStatistics') -> 'SufficientStatistics':
        """Exact update G_t = G_{t-1} + G_new, B_t = B_{t-1} + B_new."""
        self.G += other.G
        self.B += other.B
        self.counts += other.counts
        return self

    def solve(self, lam: float = 1e-4, nodes: int | None = None, weights=None,
              float32: bool = True) -> torch.Tensor:
        """Output weights W (nodes, C).

        ``nodes`` selects the leading block (nested sub-model); ``weights`` are per-class
        sample weights and require ``per_class=True``. With ``float32=True`` (segmentation,
        as in the paper) W is rounded to single precision; classification keeps float64.
        """
        h = self.nodes if nodes is None else nodes
        if self.per_class:
            w = torch.ones(self.classes, dtype=torch.float64, device=self.device) if weights is None \
                else torch.as_tensor(weights, dtype=torch.float64, device=self.device)
            G = torch.einsum('c,cij->ij', w, self.G[:, :h, :h])
            B = torch.einsum('c,cij->ij', w, self.B[:, :h])
        else:
            if weights is not None:
                raise ValueError('class weights need per_class=True')
            G, B = self.G[:h, :h], self.B[:h]
        A = (G + G.T) * .5
        A = A + lam * torch.eye(h, dtype=torch.float64, device=self.device)
        W = torch.linalg.solve(A, B)
        return W.float().double() if float32 else W

    def state_dict(self) -> dict:
        return dict(G=self.G.cpu().numpy(), B=self.B.cpu().numpy(), counts=self.counts.cpu().numpy())

    def load_state_dict(self, state: dict) -> 'SufficientStatistics':
        self.G = torch.as_tensor(state['G'], device=self.device)
        self.B = torch.as_tensor(state['B'], device=self.device)
        self.counts = torch.as_tensor(state['counts'], device=self.device)
        return self


def predict(scores: torch.Tensor, legal: np.ndarray | None = None) -> np.ndarray:
    """Arg-max over the labels; ``legal`` is a boolean mask of allowed labels."""
    s = scores.cpu().numpy()
    if legal is not None:
        s[:, ~legal] = -np.inf
    return s.argmax(1)
