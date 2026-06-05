"""Denoising Diffusion Probabilistic Model utilities."""

from __future__ import annotations

import torch
import torch.nn.functional as F


class DDPM:
    """Forward and reverse diffusion process with a linear beta schedule."""

    def __init__(self, T: int = 1000, beta_start: float = 1e-4, beta_end: float = 0.02) -> None:
        self.T = T
        self.betas = torch.linspace(beta_start, beta_end, T)
        self.alphas = 1.0 - self.betas
        self.alpha_bars = torch.cumprod(self.alphas, dim=0)
        self.sqrt_alpha_bars = torch.sqrt(self.alpha_bars)
        self.sqrt_one_minus_alpha_bars = torch.sqrt(1.0 - self.alpha_bars)

    def _schedule(self, values: torch.Tensor, t: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        values = values.to(device=x.device, dtype=x.dtype)
        t = t.to(device=x.device, dtype=torch.long)
        return values.gather(0, t).view(-1, 1, 1, 1)

    def q_sample(self, x0: torch.Tensor, t: torch.Tensor, noise: torch.Tensor | None = None) -> torch.Tensor:
        """Add noise to x0 at timestep t."""
        if noise is None:
            noise = torch.randn_like(x0)
        sqrt_ab = self._schedule(self.sqrt_alpha_bars, t, x0)
        sqrt_one_minus_ab = self._schedule(self.sqrt_one_minus_alpha_bars, t, x0)
        return sqrt_ab * x0 + sqrt_one_minus_ab * noise

    def p_losses(
        self,
        model: torch.nn.Module,
        x0: torch.Tensor,
        t: torch.Tensor,
        label: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Predict injected Gaussian noise and return MSE loss."""
        noise = torch.randn_like(x0)
        x_noisy = self.q_sample(x0, t, noise=noise)
        predicted_noise = model(x_noisy, t, label)
        return F.mse_loss(predicted_noise, noise)

    @torch.no_grad()
    def p_sample(self, model: torch.nn.Module, x_t: torch.Tensor, t: torch.Tensor | int) -> torch.Tensor:
        """Run one reverse denoising step from x_t to x_{t-1}."""
        b = x_t.shape[0]
        if isinstance(t, int):
            t_tensor = torch.full((b,), t, device=x_t.device, dtype=torch.long)
        else:
            t_tensor = t.to(device=x_t.device, dtype=torch.long)

        beta_t = self._schedule(self.betas, t_tensor, x_t)
        alpha_t = self._schedule(self.alphas, t_tensor, x_t)
        alpha_bar_t = self._schedule(self.alpha_bars, t_tensor, x_t)
        pred_noise = model(x_t, t_tensor)

        mean = (1.0 / torch.sqrt(alpha_t)) * (
            x_t - ((1.0 - alpha_t) / torch.sqrt(1.0 - alpha_bar_t)) * pred_noise
        )
        noise = torch.randn_like(x_t)
        nonzero_mask = (t_tensor > 0).float().view(b, 1, 1, 1)
        return mean + nonzero_mask * torch.sqrt(beta_t) * noise

    @torch.no_grad()
    def p_sample_loop(
        self,
        model: torch.nn.Module,
        shape: tuple[int, int, int, int],
        label: torch.Tensor | None = None,
        device: torch.device | str | None = None,
    ) -> torch.Tensor:
        """Run the full reverse chain from pure noise to a synthetic image."""
        if device is None:
            device = next(model.parameters()).device
        x = torch.randn(shape, device=device)
        model.eval()
        for i in reversed(range(self.T)):
            x = self.p_sample(model, x, i)
        return x.clamp(-1.0, 1.0)
