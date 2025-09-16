# problem2/model.py
# -*- coding: utf-8 -*-

import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBNReLU(nn.Sequential):
    """Conv2d(ks=3, pad=1) + BN + ReLU"""
    def __init__(self, in_ch, out_ch):
        super().__init__(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )


class Encoder(nn.Module):
    """
    Shared encoder for both HeatmapNet and RegressionNet.

    Spatial sizes:
      128x128 --(conv+pool)--> 64x64  --(conv+pool)--> 32x32
             --(conv+pool)--> 16x16  --(conv+pool)--> 8x8
    Channels:
      1 -> 32 -> 64 -> 128 -> 256
    """
    def __init__(self):
        super().__init__()
        self.conv1 = ConvBNReLU(1, 32)
        self.conv2 = ConvBNReLU(32, 64)
        self.conv3 = ConvBNReLU(64, 128)
        self.conv4 = ConvBNReLU(128, 256)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

    def forward(self, x):
        # x: [B,1,128,128]
        x1 = self.conv1(x)        # [B,32,128,128]
        p1 = self.pool(x1)        # [B,32,64,64]

        x2 = self.conv2(p1)       # [B,64,64,64]
        p2 = self.pool(x2)        # [B,64,32,32]  (skip for decoder)

        x3 = self.conv3(p2)       # [B,128,32,32]
        p3 = self.pool(x3)        # [B,128,16,16] (skip for decoder)

        x4 = self.conv4(p3)       # [B,256,16,16]
        p4 = self.pool(x4)        # [B,256,8,8]   (encoder output)

        # return pooled maps used for skip connections and final feat
        return p2, p3, p4  # [B,64,32,32], [B,128,16,16], [B,256,8,8]


class HeatmapNet(nn.Module):
    def __init__(self, num_keypoints: int = 5):
        """
        Heatmap regression network with U-Net-like decoder.
        Output heatmaps are 64x64.
        """
        super().__init__()
        self.num_keypoints = num_keypoints
        self.encoder = Encoder()

        # Decoder:
        # Deconv4: 256 -> 128  (8 -> 16)
        self.deconv4 = nn.Sequential(
            nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
        )
        # After concat with p3 (128 ch) -> 256 in
        # Deconv3: 256 -> 64  (16 -> 32)
        self.deconv3 = nn.Sequential(
            nn.ConvTranspose2d(256, 64, kernel_size=2, stride=2),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
        )
        # After concat with p2 (64 ch) -> 128 in
        # Deconv2: 128 -> 32  (32 -> 64)
        self.deconv2 = nn.Sequential(
            nn.ConvTranspose2d(128, 32, kernel_size=2, stride=2),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
        )

        # Final 1x1 conv to K channels (no activation)
        self.out_head = nn.Conv2d(32, num_keypoints, kernel_size=1, stride=1, padding=0)

        # init
        for m in self.modules():
            if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d)):
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
                if getattr(m, "bias", None) is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x):
        """
        Args:
            x: [B, 1, 128, 128]
        Returns:
            heatmaps: [B, K, 64, 64]
        """
        p2, p3, p4 = self.encoder(x)  # p2:[B,64,32,32], p3:[B,128,16,16], p4:[B,256,8,8]

        d4 = self.deconv4(p4)                 # [B,128,16,16]
        d4 = torch.cat([d4, p3], dim=1)       # [B,256,16,16]

        d3 = self.deconv3(d4)                 # [B,64,32,32]
        d3 = torch.cat([d3, p2], dim=1)       # [B,128,32,32]

        d2 = self.deconv2(d3)                 # [B,32,64,64]
        out = self.out_head(d2)               # [B,K,64,64]
        return out


class RegressionNet(nn.Module):
    def __init__(self, num_keypoints: int = 5):
        """
        Direct coordinate regression network.
        Shares the same encoder, then GAP + FC layers.
        """
        super().__init__()
        self.num_keypoints = num_keypoints
        self.encoder = Encoder()

        self.gap = nn.AdaptiveAvgPool2d(1)  # [B,256,1,1] -> [B,256]
        self.fc1 = nn.Linear(256, 128)
        self.fc2 = nn.Linear(128, 64)
        self.fc3 = nn.Linear(64, num_keypoints * 2)
        self.drop = nn.Dropout(p=0.5)

        # init
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x):
        """
        Args:
            x: [B, 1, 128, 128]
        Returns:
            coords: [B, K*2] in [0,1]
        """
        _, _, p4 = self.encoder(x)            # p4: [B,256,8,8]
        feat = self.gap(p4).flatten(1)        # [B,256]
        feat = F.relu(self.fc1(feat))         # [B,128]
        feat = self.drop(feat)
        feat = F.relu(self.fc2(feat))         # [B,64]
        feat = self.drop(feat)
        coords = torch.sigmoid(self.fc3(feat))  # [B, K*2], normalized to [0,1]
        return coords
