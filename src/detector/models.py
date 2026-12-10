from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch import nn

from ..baselines.autoencoder import AutoencoderDetector, _mlp


class _VAE(nn.Module):
    def __init__(self, d: int, widths: list[int], latent: int):
        super().__init__()
        self.encoder = nn.Sequential(_mlp([d, *widths]), nn.ReLU())
        self.mu = nn.Linear(widths[-1], latent)
        self.logvar = nn.Linear(widths[-1], latent)
        self.decoder = _mlp([latent, *widths[::-1], d])

    def encode(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.encoder(x)
        return self.mu(h), self.logvar(h)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.encode(x)[0])


class VariantAutoencoder(AutoencoderDetector):
    """Plain, denoising or variational autoencoder with two anomaly scores on the residual
    r = x_hat - x: mean squared error, and the squared Mahalanobis distance of r under the
    benign training residuals."""

    def __init__(self, seed: int, kind: str, widths: list[int], latent: int, noise_std: float, beta: float,
                 cov_ridge: float, max_rows: int | None = None, **train):
        super().__init__(seed, hidden=[*widths, latent, *widths[::-1]], **train)
        self.kind, self.widths, self.latent = kind, widths, latent
        self.noise_std, self.beta, self.cov_ridge, self.max_rows = noise_std, beta, cov_ridge, max_rows

    def _build(self, d: int) -> nn.Module:
        return _VAE(d, self.widths, self.latent) if self.kind == "vae" else super()._build(d)

    def _noise(self, like: torch.Tensor) -> torch.Tensor:
        return torch.randn(like.shape, generator=self._noise_gen, device=self.device)

    def _train_loss(self, X: torch.Tensor) -> torch.Tensor:
        if self.kind == "denoising":
            return ((self.net(X + self.noise_std * self._noise(X)) - X) ** 2).mean()
        if self.kind == "vae":
            mu, logvar = self.net.encode(X)
            recon = self.net.decoder(mu + self._noise(mu) * torch.exp(0.5 * logvar))
            kl = -0.5 * (1 + logvar - mu ** 2 - logvar.exp()).sum(dim=1).mean()
            return ((recon - X) ** 2).mean() + self.beta * kl / X.shape[1]
        return super()._train_loss(X)

    def fit(self, X: np.ndarray, X_val: np.ndarray) -> "VariantAutoencoder":
        self._noise_gen = torch.Generator(device=self.device).manual_seed(self.seed + 1)
        if self.max_rows and len(X) > self.max_rows:
            X = X[np.random.default_rng(self.seed).choice(len(X), self.max_rows, replace=False)]
        super().fit(X, X_val)
        self._fit_residuals(X)
        return self

    @torch.no_grad()
    def _fit_residuals(self, X: np.ndarray) -> None:
        self.net.eval()
        r = torch.cat([self._reconstruct(b) - b for b in self._tensor(X).split(8192)]).double()
        cov = torch.cov(r.T)
        ridge = self.cov_ridge * cov.diagonal().mean()
        self.res_mean_ = r.mean(dim=0)
        self.precision_ = torch.linalg.inv(cov + ridge * torch.eye(len(cov), dtype=cov.dtype, device=self.device))

    @torch.no_grad()
    def scores(self, X: np.ndarray) -> dict[str, np.ndarray]:
        self.net.eval()
        mse, maha = [], []
        for batch in torch.as_tensor(X, dtype=torch.float32).split(65536):
            batch = batch.to(self.device)
            r = self._reconstruct(batch) - batch
            mse.append((r ** 2).mean(dim=1).cpu())
            z = r.double() - self.res_mean_
            maha.append(((z @ self.precision_) * z).sum(dim=1).cpu())
        return {"mse": torch.cat(mse).numpy().astype(np.float64), "maha": torch.cat(maha).numpy()}

    @classmethod
    def load(cls, path: Path, seed: int) -> "VariantAutoencoder":
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
        model = cls(seed, ckpt["kind"], ckpt["widths"], ckpt["latent"], noise_std=0.0, beta=0.0, cov_ridge=0.0)
        model.net = model._build(len(ckpt["res_mean"]))
        model.net.load_state_dict(ckpt["state"])
        model.net.to(model.device).eval()
        model.res_mean_ = ckpt["res_mean"].to(model.device)
        model.precision_ = ckpt["precision"].to(model.device)
        return model

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"kind": self.kind, "widths": self.widths, "latent": self.latent,
                    "state": self.net.state_dict(), "res_mean": self.res_mean_.cpu(),
                    "precision": self.precision_.cpu()}, path)
