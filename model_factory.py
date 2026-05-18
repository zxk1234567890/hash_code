"""Model factory: ResNet, VGG, ShuffleNet, MobileNetV2, MobileNetV3."""

import torch.nn as nn
import torchvision.models as models

MODEL_CHOICES = [
    # ResNet family
    "resnet18", "resnet34", "resnet50", "resnet101", "resnet152",
    # VGG family
    "vgg11", "vgg13", "vgg16", "vgg19",
    # ShuffleNet
    "shufflenet_v2_x0_5", "shufflenet_v2_x1_0", "shufflenet_v2_x1_5", "shufflenet_v2_x2_0",
    # MobileNet
    "mobilenet_v2",
    "mobilenet_v3_small", "mobilenet_v3_large",
]


def _adapt_resnet_for_small_input(model: nn.Module):
    """Replace 7x7/stride-2 stem with 3x3/stride-1, remove maxpool (CIFAR-style)."""
    model.conv1 = nn.Conv2d(
        3, 64, kernel_size=3, stride=1, padding=1, bias=False
    )
    model.maxpool = nn.Identity()


def _adapt_vgg_for_small_input(model: nn.Module, num_classes: int):
    """Replace VGG classifier to handle 32x32 input (1x1 feature maps)."""
    # After 5 maxpool stages on 32x32: 512 * 1 * 1 = 512 features
    model.classifier = nn.Sequential(
        nn.Linear(512, 512),
        nn.ReLU(True),
        nn.Dropout(),
        nn.Linear(512, 512),
        nn.ReLU(True),
        nn.Dropout(),
        nn.Linear(512, num_classes),
    )


def _adapt_mobilenet_v2_for_small_input(model: nn.Module):
    """Replace stride-2 first conv with stride-1."""
    model.features[0][0] = nn.Conv2d(
        3, 32, kernel_size=3, stride=1, padding=1, bias=False
    )


def _adapt_mobilenet_v3_for_small_input(model: nn.Module):
    """Replace stride-2 first conv with stride-1."""
    model.features[0][0] = nn.Conv2d(
        3, 16, kernel_size=3, stride=1, padding=1, bias=False
    )


def _adapt_shufflenet_for_small_input(model: nn.Module):
    """Replace stride-2 first conv with stride-1, remove maxpool."""
    model.conv1[0] = nn.Conv2d(
        3, 24, kernel_size=3, stride=1, padding=1, bias=False
    )
    model.maxpool = nn.Identity()


def create_model(
    model_name: str,
    num_classes: int = 10,
    image_size: int = 32,
    pretrained: bool = False,
):
    """Create a model, optionally adapting the stem for small images.

    Args:
        model_name: one of MODEL_CHOICES.
        num_classes: number of output classes.
        image_size: input image size (H == W). If <= 64 the stem is adapted.
        pretrained: load ImageNet pretrained weights.
    """
    model_name = model_name.lower()
    small_input = image_size <= 64

    # --- ResNet ---
    if model_name == "resnet18":
        model = models.resnet18(weights=pretrained)
        if small_input:
            _adapt_resnet_for_small_input(model)
        in_features = model.fc.in_features
        model.fc = nn.Linear(in_features, num_classes)

    elif model_name == "resnet34":
        model = models.resnet34(weights=pretrained)
        if small_input:
            _adapt_resnet_for_small_input(model)
        in_features = model.fc.in_features
        model.fc = nn.Linear(in_features, num_classes)

    elif model_name == "resnet50":
        model = models.resnet50(weights=pretrained)
        if small_input:
            _adapt_resnet_for_small_input(model)
        in_features = model.fc.in_features
        model.fc = nn.Linear(in_features, num_classes)

    elif model_name == "resnet101":
        model = models.resnet101(weights=pretrained)
        if small_input:
            _adapt_resnet_for_small_input(model)
        in_features = model.fc.in_features
        model.fc = nn.Linear(in_features, num_classes)

    elif model_name == "resnet152":
        model = models.resnet152(weights=pretrained)
        if small_input:
            _adapt_resnet_for_small_input(model)
        in_features = model.fc.in_features
        model.fc = nn.Linear(in_features, num_classes)

    # --- VGG ---
    elif model_name in ("vgg11", "vgg13", "vgg16", "vgg19"):
        model = models.__dict__[model_name](weights=pretrained)
        if small_input:
            _adapt_vgg_for_small_input(model, num_classes)
        else:
            in_features = model.classifier[-1].in_features
            model.classifier[-1] = nn.Linear(in_features, num_classes)

    # --- ShuffleNet V2 ---
    elif model_name.startswith("shufflenet_v2"):
        model = models.__dict__[model_name](weights=pretrained)
        if small_input:
            _adapt_shufflenet_for_small_input(model)
        in_features = model.fc.in_features
        model.fc = nn.Linear(in_features, num_classes)

    # --- MobileNet V2 ---
    elif model_name == "mobilenet_v2":
        model = models.mobilenet_v2(weights=pretrained)
        if small_input:
            _adapt_mobilenet_v2_for_small_input(model)
        in_features = model.classifier[-1].in_features
        model.classifier[-1] = nn.Linear(in_features, num_classes)

    # --- MobileNet V3 ---
    elif model_name in ("mobilenet_v3_small", "mobilenet_v3_large"):
        model = models.__dict__[model_name](weights=pretrained)
        if small_input:
            _adapt_mobilenet_v3_for_small_input(model)
        in_features = model.classifier[-1].in_features
        model.classifier[-1] = nn.Linear(in_features, num_classes)

    else:
        raise ValueError(
            f"Unknown model '{model_name}'. Choose from: {MODEL_CHOICES}"
        )

    return model
