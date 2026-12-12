"""ImageNet-pretrained CNNs with a single output logit (pneumonia).

Every model is split into `features` (the convolutional part, ending in a spatial feature map) and a
head (ReLU -> global average pool -> linear). Keeping the feature map as the output of one module
gives Grad-CAM a uniform target (`model.features`) and lets the improvement insert CBAM blocks there.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class SingleLogitClassifier(nn.Module):
    def __init__(self, features: nn.Module, n_features: int, relu_after: bool = False):
        super().__init__()
        self.features = features
        self.relu_after = relu_after  # DenseNet's feature block ends in BatchNorm, ResNet's in a ReLU
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(n_features, 1)

    def forward(self, x):
        f = self.features(x)
        if self.relu_after:
            f = F.relu(f)  # not in-place, so Grad-CAM hooks on `features` see the unmodified map
        return self.fc(torch.flatten(self.pool(f), 1))


def build_model(name: str, pretrained: bool = True) -> SingleLogitClassifier:
    """densenet121 (CheXNet), densenet201 and resnet18 (Paper 3)."""
    from torchvision import models as tvm

    if name in ("densenet121", "densenet201"):
        weights = {"densenet121": tvm.DenseNet121_Weights.IMAGENET1K_V1,
                   "densenet201": tvm.DenseNet201_Weights.IMAGENET1K_V1}[name] if pretrained else None
        m = getattr(tvm, name)(weights=weights)
        return SingleLogitClassifier(m.features, m.classifier.in_features, relu_after=True)
    if name == "resnet18":
        m = tvm.resnet18(weights=tvm.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
        features = nn.Sequential(m.conv1, m.bn1, m.relu, m.maxpool, m.layer1, m.layer2, m.layer3, m.layer4)
        return SingleLogitClassifier(features, m.fc.in_features)
    raise ValueError(f"unknown model: {name}")
