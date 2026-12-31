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


def resonance_weights(box_mask: torch.Tensor, depth_alpha: float = 0.5, sigma: float = 8.0) -> torch.Tensor:
    """Weight map (B x H x W) for the resonance loss, set by box position and depth.

    depth:  each row weighs 1 - depth_alpha at the top, rising linearly to 1 at the bottom (the tail is below the target)
    box:    pixels in the box are multiplied by (background pixels / box pixels), at most 20, since they are rare;
            the box is blurred vertically (Gaussian, `sigma` rows) so the weight fades in and out smoothly down
            the column instead of jumping at the box's top and bottom edges. sigma = 0 keeps hard edges.
    """
    h = box_mask.shape[1]
    depth = (1 - depth_alpha) + depth_alpha * torch.linspace(0, 1, h, device=box_mask.device)       # H
    n_box = box_mask.sum()
    box_w = ((box_mask.numel() - n_box) / n_box).clamp(max=20.0) if n_box > 0 else box_mask.new_tensor(1.0)
    soft = box_mask
    if sigma > 0:
        r = int(3 * sigma)
        t = torch.arange(-r, r + 1, device=box_mask.device, dtype=box_mask.dtype)
        k = torch.exp(-0.5 * (t / sigma) ** 2)
        k = (k / k.sum()).view(1, 1, -1, 1)                       # normalized blur: weight fades across each edge
        soft = F.conv2d(box_mask[:, None], k, padding=(r, 0))[:, 0]
    return depth[None, :, None] * (1 + (box_w - 1) * soft)


def resonance_loss(cam_logit: torch.Tensor, box_mask: torch.Tensor, depth_alpha: float = 0.5, sigma: float = 8.0) -> torch.Tensor:
    """Weighted overlap loss between the predicted resonance map and the box: per-pixel binary cross-entropy
    between sigmoid(map) and the mask, weighted by resonance_weights, averaged. Non-resonant images have an
    empty mask, so the loss pushes their map dark everywhere."""
    bce = F.binary_cross_entropy_with_logits(cam_logit, box_mask, reduction="none")
    w = resonance_weights(box_mask, depth_alpha, sigma)
    depth_sum = w.new_tensor(1 - depth_alpha / 2) * cam_logit.shape[1]                         # sum of the depth weights
    return (w * bce).sum() / (depth_sum * bce.shape[0] * bce.shape[2])
