"""Federated averaging and lightweight DP noise simulation."""

from __future__ import annotations

import torch


def fed_avg(
    global_model: dict[str, torch.Tensor],
    local_models: list[dict[str, torch.Tensor]],
    node_sizes: list[int],
) -> dict[str, torch.Tensor]:
    """
    Federated averaging weighted by node dataset size.

    Floating tensors are averaged. Integer buffers, such as batch norm counters,
    are copied from the largest participating node because averaging them is not
    meaningful for PyTorch state dict loading.
    """
    if not local_models:
        raise ValueError("fed_avg requires at least one local model")
    total = float(sum(node_sizes))
    if total <= 0:
        raise ValueError("node_sizes must sum to a positive value")
    largest_node = int(torch.tensor(node_sizes).argmax().item())
    avg_state: dict[str, torch.Tensor] = {}

    for key, global_value in global_model.items():
        first_value = local_models[0][key]
        if not torch.is_floating_point(first_value):
            avg_state[key] = local_models[largest_node][key].clone()
            continue
        weighted = torch.zeros_like(first_value, dtype=torch.float32)
        for idx, local_state in enumerate(local_models):
            weighted = weighted + (node_sizes[idx] / total) * local_state[key].float()
        avg_state[key] = weighted.to(dtype=global_value.dtype)
    return avg_state


def add_dp_noise(
    state_dict: dict[str, torch.Tensor],
    noise_multiplier: float = 0.01,
    clip_norm: float = 1.0,
) -> dict[str, torch.Tensor]:
    """Add Gaussian noise to floating point weights for DP-style simulation."""
    noisy_state: dict[str, torch.Tensor] = {}
    for key, param in state_dict.items():
        if torch.is_floating_point(param):
            noise = torch.randn_like(param) * (noise_multiplier * clip_norm)
            noisy_state[key] = param + noise
        else:
            noisy_state[key] = param.clone()
    return noisy_state
