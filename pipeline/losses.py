from typing import Any, Dict

import torch
import torch.nn as nn
import torch.nn.functional as F


class DiceLoss(nn.Module):
    def __init__(self, smooth: float = 1e-6, empty_target_mode: str = "include"):
        super().__init__()
        self.smooth = smooth
        if empty_target_mode not in ("include", "ignore"):
            raise ValueError("empty_target_mode must be 'include' or 'ignore'")
        self.empty_target_mode = empty_target_mode

    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        # Cast BEFORE sigmoid: fp16 sigmoid can underflow on confident background
        # and create non-finite gradients with a very small Dice smoothing term.
        inputs = torch.sigmoid(inputs.float())
        inputs = inputs.view(inputs.size(0), -1)
        targets = targets.float().view(targets.size(0), -1)

        if self.empty_target_mode == "ignore":
            positive = targets.sum(dim=1) > 0
            if not positive.any():
                return inputs.sum() * 0.0
            inputs, targets = inputs[positive], targets[positive]

        intersection = (inputs * targets).sum(dim=1)
        dice = (2.0 * intersection + self.smooth) / (
            inputs.sum(dim=1) + targets.sum(dim=1) + self.smooth
        )
        return 1.0 - dice.mean()


class BCELoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.criterion = nn.BCEWithLogitsLoss()

    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        return self.criterion(inputs.float(), targets.float())


class BCEDiceLoss(nn.Module):
    def __init__(
        self,
        bce_weight: float = 0.5,
        dice_weight: float = 0.5,
        smooth: float = 1e-6,
        empty_target_mode: str = "include",
    ):
        super().__init__()
        self.bce_weight = bce_weight
        self.dice_weight = dice_weight
        self.bce = BCELoss()
        self.dice = DiceLoss(smooth=smooth, empty_target_mode=empty_target_mode)
        self.last_components = {}

    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        bce = self.bce(inputs, targets)
        dice = self.dice(inputs, targets)
        self.last_components = {"bce": bce.detach(), "dice": dice.detach()}
        return self.bce_weight * bce + self.dice_weight * dice


def build_loss(config: Dict[str, Any]) -> nn.Module:
    loss_cfg = config["loss"]
    name = loss_cfg["name"].lower()

    if name == "bce":
        return BCELoss()
    if name == "dice":
        return DiceLoss(smooth=loss_cfg.get("smooth", 1e-6),
                        empty_target_mode=loss_cfg.get("empty_target_mode", "include"))
    if name == "bce_dice":
        return BCEDiceLoss(
            bce_weight=loss_cfg.get("bce_weight", 0.5),
            dice_weight=loss_cfg.get("dice_weight", 0.5),
            smooth=loss_cfg.get("smooth", 1e-6),
            empty_target_mode=loss_cfg.get("empty_target_mode", "include"),
        )

    raise ValueError(f"Unsupported loss: {loss_cfg['name']}")
