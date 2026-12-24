"""ResNet-18 classifier that also returns a class activation map (CAM), and the strip-wise CAM loss.

CAM: the last conv features F (C x h x w) weighted by the classifier weights of one class,
cam_c = sum_k w_ck F_k. Global-average-pooling cam_c (plus the bias) gives that class's logit, so
the map and the decision are tied together. layer4's stride is removed (and layer3's too with
cam_stride=8), so a 128-pixel input gives an 8 x 8 (or 16 x 16) map instead of 4 x 4; it is
upsampled to the input size for the loss.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models


class CAMNet(nn.Module):
    def __init__(self, in_channels: int = 1, n_classes: int = 2, pretrained: bool = True, cam_stride: int = 8):
        super().__init__()
        net = models.resnet18(weights=models.ResNet18_Weights.DEFAULT if pretrained else None)
        conv = net.conv1
        net.conv1 = nn.Conv2d(in_channels, 64, 7, 2, 3, bias=False)
        if pretrained:
            with torch.no_grad():
                net.conv1.weight.copy_(conv.weight.mean(1, keepdim=True).repeat(1, in_channels, 1, 1) * 3.0 / in_channels)
        layers = [net.layer4] + ([net.layer3] if cam_stride == 8 else [])
        for layer in layers:
            layer[0].conv1.stride = (1, 1)
            layer[0].downsample[0].stride = (1, 1)
        self.features = nn.Sequential(net.conv1, net.bn1, net.relu, net.maxpool, net.layer1, net.layer2, net.layer3, net.layer4)
        self.fc = nn.Linear(512, n_classes)

    def forward(self, x):
        f = self.features(x)                                       # B x 512 x h x w
        cams = torch.einsum("bchw,kc->bkhw", f, self.fc.weight)    # B x classes x h x w
        logits = cams.mean((2, 3)) + self.fc.bias
        return logits, cams


def run_strips(model: CAMNet, x: torch.Tensor, n_strips: int, mode: str = "whole"):
    """Logits and resonant-class CAM logit map (B x H x W) at input size.

    whole:    the full image goes through the network once; its CAM is later cut into strips for the loss.
    separate: the image is cut into n vertical strips, each goes through the same network on its own;
              strip logits are averaged and strip CAMs are stitched back side by side.
    """
    b, c, hgt, wid = x.shape
    if mode == "whole":
        logits, cams = model(x)
        cam = F.interpolate(cams[:, 1:2], size=(hgt, wid), mode="bilinear", align_corners=False)[:, 0]
        return logits, cam
    sw = wid // n_strips
    strips = x[..., : sw * n_strips].reshape(b, c, hgt, n_strips, sw).permute(0, 3, 1, 2, 4).reshape(b * n_strips, c, hgt, sw)
    logits, cams = model(strips)
    logits = logits.reshape(b, n_strips, -1).mean(1)
    cam = F.interpolate(cams[:, 1:2], size=(hgt, sw), mode="bilinear", align_corners=False)[:, 0]
    cam = cam.reshape(b, n_strips, hgt, sw).permute(0, 2, 1, 3).reshape(b, hgt, n_strips * sw)
    if cam.shape[-1] < wid:
        cam = F.pad(cam, (0, wid - cam.shape[-1]), mode="replicate")
    return logits, cam


def depth_weights(height: int, alpha: float, device=None) -> torch.Tensor:
    """Row weights growing with depth: 1 - alpha at the top row up to 1 at the bottom. alpha = 0 is uniform."""
    return (1 - alpha) + alpha * torch.linspace(0, 1, height, device=device)


def strip_cam_loss(cam_logit: torch.Tensor, target: torch.Tensor, n_strips: int, alpha: float) -> torch.Tensor:
    """Per-strip, depth-weighted BCE between the predicted map (sigmoid of the CAM) and the box map,
    with box pixels up-weighted by their rarity in the batch (capped at 20x).

    For every image and every vertical strip: rows are weighted by depth, the weighted mean BCE over the
    strip is taken; strips are averaged per image, images over the batch. Non-resonant images have an
    all-zero target, which teaches the map to stay dark on them.
    """
    b, hgt, wid = cam_logit.shape
    sw = wid // n_strips
    # resonance pixels are rare (small boxes, and none on non-resonant images): weight them by how rare
    pos = target.sum()
    pos_weight = ((target.numel() - pos) / pos).clamp(max=20.0) if pos > 0 else torch.tensor(1.0, device=target.device)
    bce = F.binary_cross_entropy_with_logits(cam_logit, target, reduction="none", pos_weight=pos_weight)[..., : sw * n_strips]
    w = depth_weights(hgt, alpha, cam_logit.device)[None, :, None, None]
    bce = bce.reshape(b, hgt, n_strips, sw)
    per_strip = (bce * w).sum((1, 3)) / (w.sum() * sw)          # B x n_strips
    return per_strip.mean()
