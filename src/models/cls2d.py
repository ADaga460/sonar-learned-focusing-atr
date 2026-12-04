"""2D image classifier with any number of input channels."""

from __future__ import annotations

import torch
import torch.nn as nn
from torchvision import models


def build_classifier(in_channels: int, n_classes: int = 3, arch: str = "resnet18", pretrained: bool = True) -> nn.Module:
    """A torchvision backbone whose first conv accepts `in_channels` channels.

    With ImageNet weights, the first conv's RGB filters are averaged and repeated across the
    new channels (scaled so activations keep their size), the usual way to start a
    pretrained net on grayscale or multi-channel input.
    """
    if arch == "resnet18":
        net = models.resnet18(weights=models.ResNet18_Weights.DEFAULT if pretrained else None)
        conv = net.conv1
        net.conv1 = _adapt_conv(conv, in_channels, pretrained)
        net.fc = nn.Linear(net.fc.in_features, n_classes)
    elif arch == "densenet121":
        net = models.densenet121(weights=models.DenseNet121_Weights.DEFAULT if pretrained else None)
        conv = net.features.conv0
        net.features.conv0 = _adapt_conv(conv, in_channels, pretrained)
        net.classifier = nn.Linear(net.classifier.in_features, n_classes)
    else:
        raise ValueError(f"unknown arch {arch!r}")
    return net


def _adapt_conv(conv: nn.Conv2d, in_channels: int, pretrained: bool) -> nn.Conv2d:
    new = nn.Conv2d(in_channels, conv.out_channels, conv.kernel_size, conv.stride, conv.padding, bias=conv.bias is not None)
    if pretrained:
        with torch.no_grad():
            mean_w = conv.weight.mean(dim=1, keepdim=True)
            new.weight.copy_(mean_w.repeat(1, in_channels, 1, 1) * 3.0 / in_channels)
    return new
