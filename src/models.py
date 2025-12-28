# src/models.py
from torch import nn
from torchvision import models

def create_resnet18(num_classes: int, pretrained: bool = True) -> nn.Module:
    model = models.resnet18(
        weights=models.ResNet18_Weights.DEFAULT if pretrained else None
    )
    in_features = model.fc.in_features
    model.fc = nn.Linear(in_features, num_classes)
    return model
