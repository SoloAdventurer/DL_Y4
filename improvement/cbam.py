"""CBAM: Convolutional Block Attention Module (Woo et al., ECCV 2018), added to CheXNet's DenseNet-121.

CBAM refines a feature map F in two steps:
    channel attention   M_c = sigmoid(MLP(avgpool(F)) + MLP(maxpool(F)))       F' = M_c * F
    spatial attention   M_s = sigmoid(conv7x7([mean_c(F'); max_c(F')]))       F'' = M_s * F'
The channel step chooses *which* features matter, the spatial step *where* in the image they matter.

We put one CBAM after each of DenseNet-121's four dense blocks (the paper adds it to every block of a
ResNet; DenseNet's blocks are already 6-24 layers deep). The ImageNet weights are kept, CBAM layers start
from random initialisation, and everything is fine-tuned together. The result is still a
SingleLogitClassifier whose `features` ends in the final feature map, so Grad-CAM works unchanged.
"""
from collections import OrderedDict

import torch
import torch.nn as nn

from common.models import SingleLogitClassifier


class ChannelAttention(nn.Module):
    def __init__(self, channels: int, reduction: int = 16):
        super().__init__()
        self.mlp = nn.Sequential(nn.Conv2d(channels, channels // reduction, 1, bias=False),
                                 nn.ReLU(inplace=True),
                                 nn.Conv2d(channels // reduction, channels, 1, bias=False))

    def forward(self, x):
        avg = self.mlp(torch.mean(x, dim=(2, 3), keepdim=True))
        mx = self.mlp(torch.amax(x, dim=(2, 3), keepdim=True))
        return torch.sigmoid(avg + mx)


class SpatialAttention(nn.Module):
    def __init__(self, kernel_size: int = 7):
        super().__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size, padding=kernel_size // 2, bias=False)

    def forward(self, x):
        pooled = torch.cat([x.mean(dim=1, keepdim=True), x.amax(dim=1, keepdim=True)], dim=1)
        return torch.sigmoid(self.conv(pooled))


class CBAM(nn.Module):
    def __init__(self, channels: int, reduction: int = 16, kernel_size: int = 7):
        super().__init__()
        self.channel = ChannelAttention(channels, reduction)
        self.spatial = SpatialAttention(kernel_size)

    def forward(self, x):
        x = x * self.channel(x)
        return x * self.spatial(x)


def densenet121_cbam(pretrained: bool = True) -> SingleLogitClassifier:
    """DenseNet-121 (ImageNet weights) with a CBAM block after each dense block, one output logit."""
    from torchvision import models as tvm

    m = tvm.densenet121(weights=tvm.DenseNet121_Weights.IMAGENET1K_V1 if pretrained else None)
    children = list(m.features.named_children())
    layers = []
    for i, (name, module) in enumerate(children):
        layers.append((name, module))
        if name.startswith("denseblock"):
            # the next module (transition{k}.norm or norm5) tells us the block's output channels
            nxt = children[i + 1][1]
            channels = nxt.norm.num_features if hasattr(nxt, "norm") else nxt.num_features
            layers.append((f"cbam{name[-1]}", CBAM(channels)))
    features = nn.Sequential(OrderedDict(layers))
    return SingleLogitClassifier(features, m.classifier.in_features, relu_after=True)
