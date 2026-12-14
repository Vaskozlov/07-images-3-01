"""Две архитектуры для классификации спутниковых снимков."""

from itertools import pairwise

from torch import nn
from torchvision.models import ResNet18_Weights, resnet18

MODEL_NAMES = ("simple_cnn", "resnet18")


class SimpleCNN(nn.Module):
    """Четыре свёрточных блока и линейный классификатор."""

    def __init__(self, num_classes=10):
        super().__init__()
        blocks = []
        # В каждом блоке сеть получает больше каналов, а MaxPool сокращает высоту и ширину вдвое.
        channels = (3, 32, 64, 128, 256)
        for in_channels, out_channels in pairwise(channels):
            blocks.extend(
                [
                    nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
                    nn.BatchNorm2d(out_channels),
                    nn.ReLU(),
                    nn.MaxPool2d(2),
                ]
            )
        # Усредняем каждую карту признаков и переводим 256 значений в оценки классов.
        self.layers = nn.Sequential(
            *blocks,
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes),
        )

    def forward(self, images):
        return self.layers(images)


def build_model(name, num_classes, pretrained=False):
    if name == "simple_cnn":
        return SimpleCNN(num_classes)
    if name == "resnet18":
        weights = ResNet18_Weights.DEFAULT if pretrained else None
        model = resnet18(weights=weights)
        # Заменяем выход на классы EuroSAT со случайно инициализированными весами.
        model.fc = nn.Linear(model.fc.in_features, num_classes)
        return model
    raise ValueError(f"Unknown model: {name}")
