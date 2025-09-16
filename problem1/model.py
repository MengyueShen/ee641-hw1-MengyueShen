
"""
Part B: Multi-Scale Architecture

MultiScaleDetector:
- Backbone with 4 conv blocks producing features at 56x56, 28x28, 14x14.
- One detection head per scale.
- Each head outputs: [B, num_anchors * (5 + num_classes), H, W]
"""

import torch
import torch.nn as nn


class ConvBNReLU(nn.Sequential):
    """A helper block: Conv2d -> BatchNorm2d -> ReLU."""
    def __init__(self, in_ch: int, out_ch: int, kernel_size: int = 3, stride: int = 1, padding: int = 1):
        super().__init__(
            nn.Conv2d(in_ch, out_ch, kernel_size=kernel_size, stride=stride, padding=padding, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )


class ScaleHead(nn.Module):
    """
    Detection head for one scale:
    - 3x3 conv (keep channels)
    - 1x1 conv -> num_anchors * (5 + num_classes) channels
    """
    def __init__(self, in_ch: int, num_anchors: int, num_classes: int):
        super().__init__()
        self.conv3x3 = ConvBNReLU(in_ch, in_ch, kernel_size=3, stride=1, padding=1)
        out_ch = num_anchors * (5 + num_classes)  # 4 bbox + 1 objectness + C classes
        self.pred = nn.Conv2d(in_ch, out_ch, kernel_size=1, stride=1, padding=0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv3x3(x)
        x = self.pred(x)
        return x


class MultiScaleDetector(nn.Module):
    def __init__(self, num_classes: int = 3, num_anchors: int = 3):
        """
        Initialize the multi-scale detector.

        Args:
            num_classes: Number of object classes (excluding background)
            num_anchors: Number of anchors per spatial location
        """
        super().__init__()
        self.num_classes = num_classes
        self.num_anchors = num_anchors

        # -----------------------------
        # Backbone: 4 convolutional blocks
        # -----------------------------

        # Block 1 (Stem):
        # Conv(3->32, s=1) -> BN -> ReLU -> Conv(32->64, s=2) -> BN -> ReLU
        # Spatial: 224 -> 224 -> 112
        self.stem = nn.Sequential(
            ConvBNReLU(3, 32, kernel_size=3, stride=1, padding=1),
            ConvBNReLU(32, 64, kernel_size=3, stride=2, padding=1),
        )

        # Block 2:
        # Conv(64->128, s=2) -> BN -> ReLU
        # Spatial: 112 -> 56  (Scale 1)
        self.block2 = ConvBNReLU(64, 128, kernel_size=3, stride=2, padding=1)

        # Block 3:
        # Conv(128->256, s=2) -> BN -> ReLU
        # Spatial: 56 -> 28   (Scale 2)
        self.block3 = ConvBNReLU(128, 256, kernel_size=3, stride=2, padding=1)

        # Block 4:
        # Conv(256->512, s=2) -> BN -> ReLU
        # Spatial: 28 -> 14   (Scale 3)
        self.block4 = ConvBNReLU(256, 512, kernel_size=3, stride=2, padding=1)

        # -----------------------------
        # Detection Heads (one per scale)
        # Each outputs: [B, num_anchors*(5+C), H, W]
        # -----------------------------
        self.head_s1 = ScaleHead(in_ch=128, num_anchors=num_anchors, num_classes=num_classes)  # for 56x56
        self.head_s2 = ScaleHead(in_ch=256, num_anchors=num_anchors, num_classes=num_classes)  # for 28x28
        self.head_s3 = ScaleHead(in_ch=512, num_anchors=num_anchors, num_classes=num_classes)  # for 14x14

        # Optional: weight initialization for conv heads
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.normal_(m.weight, mean=0.0, std=0.01)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0.0)

    def forward(self, x: torch.Tensor):
        """
        Forward pass.

        Args:
            x: Input tensor of shape [B, 3, 224, 224]

        Returns:
            List[Tensor]: [pred_s1, pred_s2, pred_s3]
            Each of shape: [B, num_anchors * (5 + num_classes), H, W]
                - pred_s1 at 56x56
                - pred_s2 at 28x28
                - pred_s3 at 14x14
        """
        # Backbone forward
        x = self.stem(x)         # -> [B, 64, 112, 112]
        f1 = self.block2(x)      # -> [B, 128, 56, 56]   (Scale 1)
        f2 = self.block3(f1)     # -> [B, 256, 28, 28]   (Scale 2)
        f3 = self.block4(f2)     # -> [B, 512, 14, 14]   (Scale 3)

        # Detection heads
        p1 = self.head_s1(f1)    # -> [B, A*(5+C), 56, 56]
        p2 = self.head_s2(f2)    # -> [B, A*(5+C), 28, 28]
        p3 = self.head_s3(f3)    # -> [B, A*(5+C), 14, 14]

        return [p1, p2, p3]
