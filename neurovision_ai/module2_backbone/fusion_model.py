"""EfficientNet-B4 fusion backbone with tumor and age heads."""

from __future__ import annotations

import torch
from torch import nn

try:
    import timm
except ImportError:
    timm = None


class NeuroVisionBackbone(nn.Module):
    """
    Multi-modal MRI fusion model.

    Input shape is (B, 3, 224, 224):
    channel 0 = T1, channel 1 = T2, channel 2 = FLAIR. Single-modal
    datasets are represented by RGB/grayscale replication through transforms.
    """

    def __init__(self, num_classes: int = 4, pretrained: bool = True) -> None:
        super().__init__()
        if timm is None:
            raise ImportError("timm is required for NeuroVisionBackbone. Install requirements.txt first.")

        self.encoder = timm.create_model("efficientnet_b4", pretrained=pretrained, num_classes=0)
        feat_dim = self.encoder.num_features
        self.feat_dim = feat_dim

        self.cls_head = nn.Sequential(
            nn.Linear(feat_dim, 512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, num_classes),
        )
        self.age_head = nn.Sequential(
            nn.Linear(feat_dim, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 1),
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        features = self.encoder(x)
        cls_out = self.cls_head(features)
        age_out = self.age_head(features)
        return cls_out, age_out, features

    def get_features(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)

    def gradcam_target_layer(self) -> nn.Module:
        """Return the final convolutional layer used by Grad-CAM."""
        return self.encoder.conv_head
