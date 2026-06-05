"""Grad-CAM implementation for NeuroVisionBackbone."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F


class GradCAM:
    """Generate class activation heatmaps from the final EfficientNet conv layer."""

    def __init__(self, model: torch.nn.Module, target_layer: torch.nn.Module) -> None:
        self.model = model
        self.target_layer = target_layer
        self.gradients: torch.Tensor | None = None
        self.activations: torch.Tensor | None = None
        self.handles: list[torch.utils.hooks.RemovableHandle] = []
        self._register_hooks()

    def _register_hooks(self) -> None:
        def forward_hook(module, input, output):
            self.activations = output

        def backward_hook(module, grad_input, grad_output):
            self.gradients = grad_output[0]

        self.handles.append(self.target_layer.register_forward_hook(forward_hook))
        self.handles.append(self.target_layer.register_full_backward_hook(backward_hook))

    def generate(self, input_tensor: torch.Tensor, target_class: int | None = None) -> np.ndarray:
        """
        Return a normalized heatmap as numpy array.

        For a single input this returns (H, W). For a batch it returns
        (B, H, W), using each image's predicted class unless target_class is set.
        """
        device = next(self.model.parameters()).device
        x = input_tensor.to(device)
        if x.ndim == 3:
            x = x.unsqueeze(0)
        self.model.zero_grad(set_to_none=True)
        self.gradients = None
        self.activations = None

        cls_out, _, _ = self.model(x)
        if target_class is None:
            targets = cls_out.argmax(dim=1)
        else:
            targets = torch.full((x.shape[0],), int(target_class), dtype=torch.long, device=device)
        scores = cls_out[torch.arange(x.shape[0], device=device), targets].sum()
        scores.backward(retain_graph=True)

        if self.activations is None or self.gradients is None:
            raise RuntimeError("Grad-CAM hooks did not capture activations and gradients")

        weights = self.gradients.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((weights * self.activations).sum(dim=1, keepdim=True))
        cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)
        cam = cam.squeeze(1)
        flat = cam.flatten(start_dim=1)
        mins = flat.min(dim=1).values[:, None, None]
        maxs = flat.max(dim=1).values[:, None, None]
        cam = (cam - mins) / (maxs - mins + 1e-8)
        heatmaps = cam.detach().cpu().numpy()
        return heatmaps[0] if heatmaps.shape[0] == 1 else heatmaps

    def remove_hooks(self) -> None:
        """Remove all registered PyTorch hooks."""
        for handle in self.handles:
            handle.remove()
        self.handles.clear()
