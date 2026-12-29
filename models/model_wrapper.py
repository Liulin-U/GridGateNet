import torch.nn as nn

from models.GridGateNet import GridGateNet
from models.GridGateNetAblation import ABLATIONS


def _load_smp():
    # Custom models do not require the optional SMP/torchvision dependencies.
    import segmentation_models_pytorch as smp
    return smp


class SMP_Unet(nn.Module):
    def __init__(self, in_channels, out_channels, smp_config=None):
        super().__init__()
        smp_config = smp_config or {}
        self.model = _load_smp().Unet(
            encoder_name=smp_config.get("encoder_name", "resnet34"),
            encoder_weights=smp_config.get("encoder_weights"),
            in_channels=in_channels,
            classes=out_channels,
            activation=smp_config.get("activation"),
        )

    def forward(self, x):
        return self.model(x)


class SMP_UnetPlusPlus(nn.Module):
    def __init__(self, in_channels, out_channels, smp_config=None):
        super().__init__()
        smp_config = smp_config or {}
        self.model = _load_smp().UnetPlusPlus(
            encoder_name=smp_config.get("encoder_name", "resnet34"),
            encoder_weights=smp_config.get("encoder_weights"),
            in_channels=in_channels,
            classes=out_channels,
            activation=smp_config.get("activation"),
        )

    def forward(self, x):
        return self.model(x)


class SMP_Linknet(nn.Module):
    def __init__(self, in_channels, out_channels, smp_config=None):
        super().__init__()
        smp_config = smp_config or {}
        self.model = _load_smp().Linknet(
            encoder_name=smp_config.get("encoder_name", "resnet34"),
            encoder_weights=smp_config.get("encoder_weights"),
            in_channels=in_channels,
            classes=out_channels,
        )

    def forward(self, x):
        return self.model(x)


class SMP_DeepLabV3(nn.Module):
    def __init__(self, in_channels, out_channels, smp_config=None):
        super().__init__()
        smp_config = smp_config or {}
        self.model = _load_smp().DeepLabV3(
            encoder_name=smp_config.get("encoder_name", "resnet34"),
            encoder_weights=smp_config.get("encoder_weights"),
            in_channels=in_channels,
            classes=out_channels,
            activation=smp_config.get("activation"),
        )

    def forward(self, x):
        return self.model(x)


MODEL_REGISTRY = {
    "GridGateNet": GridGateNet,
    "SMP_Unet": SMP_Unet,
    "SMP_UnetPlusPlus": SMP_UnetPlusPlus,
    "SMP_Linknet": SMP_Linknet,
    "SMP_DeepLabV3": SMP_DeepLabV3,
}


MODEL_REGISTRY.update(ABLATIONS)


def build_model(model_name, in_channels, out_channels, smp_config=None):
    if model_name not in MODEL_REGISTRY:
        raise ValueError(
            f"Unknown model '{model_name}'. Available: {list(MODEL_REGISTRY.keys())}"
        )

    model_cls = MODEL_REGISTRY[model_name]
    if model_name.startswith("SMP_"):
        return model_cls(in_channels, out_channels, smp_config=smp_config)
    return model_cls(in_channels, out_channels)
