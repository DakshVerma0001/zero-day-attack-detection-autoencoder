from __future__ import annotations

import copy

import numpy as np
import torch
from torch import nn


def _mlp(sizes: list[int]) -> nn.Sequential:
    layers = []
    for i, (a, b) in enumerate(zip(sizes[:-1], sizes[1:])):
        layers.append(nn.Linear(a, b))
        if i < len(sizes) - 2:
            layers.append(nn.ReLU())
    return nn.Sequential(*layers)


class AutoencoderDetector:
    supervised = False

    def __init__(self, seed: int, hidden: list[int] | None = None, hidden_ratio: list[float] | None = None,
                 epochs: int = 100, batch_size: int = 512, lr: float = 1e-3, weight_decay: float = 0.0,
                 patience: int | None = 10):
        self.seed, self.hidden, self.hidden_ratio = seed, hidden, hidden_ratio
        self.epochs, self.batch_size, self.lr = epochs, batch_size, lr
        self.weight_decay, self.patience = weight_decay, patience
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def _tensor(self, X: np.ndarray) -> torch.Tensor:
        return torch.as_tensor(X, dtype=torch.float32, device=self.device)

    def _build(self, d: int) -> nn.Module:
        hidden = self.hidden or [max(2, round(d * r)) for r in self.hidden_ratio]
        return _mlp([d, *hidden, d])

    def _reconstruct(self, X: torch.Tensor) -> torch.Tensor:
        return self.net(X)

    def _errors(self, X: torch.Tensor) -> torch.Tensor:
        return ((self._reconstruct(X) - X) ** 2).mean(dim=1)

    def _train_loss(self, X: torch.Tensor) -> torch.Tensor:
        return self._errors(X).mean()

    @torch.no_grad()
    def _mean_loss(self, X: torch.Tensor) -> float:
        self.net.eval()
        return float(torch.cat([self._errors(b) for b in X.split(8192)]).mean())

    def fit(self, X: np.ndarray, X_val: np.ndarray) -> "AutoencoderDetector":
        torch.manual_seed(self.seed)
        self.net = self._build(X.shape[1]).to(self.device)
        opt = torch.optim.Adam(self.net.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        train, val = self._tensor(X), self._tensor(X_val)
        gen = torch.Generator(device=self.device).manual_seed(self.seed)
        best, best_state, stale = np.inf, None, 0
        for _ in range(self.epochs):
            self.net.train()
            for idx in torch.randperm(len(train), device=self.device, generator=gen).split(self.batch_size):
                opt.zero_grad()
                self._train_loss(train[idx]).backward()
                opt.step()
            if self.patience is None:
                continue
            loss = self._mean_loss(val)
            if loss < best:
                best, best_state, stale = loss, copy.deepcopy(self.net.state_dict()), 0
            else:
                stale += 1
                if stale >= self.patience:
                    break
        if best_state is not None:
            self.net.load_state_dict(best_state)
        self.val_loss_ = self._mean_loss(val)
        return self

    @torch.no_grad()
    def score(self, X: np.ndarray) -> np.ndarray:
        self.net.eval()
        batches = self._tensor(X).split(8192)
        return torch.cat([self._errors(b) for b in batches]).cpu().numpy().astype(np.float64)
