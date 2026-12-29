from typing import Any, Dict, Optional

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from pipeline.metrics import MetricCalculator


class Evaluator:
    """验证与测试：计算 loss、IoU、Dice、Precision、Recall。"""

    def __init__(
        self,
        model: torch.nn.Module,
        criterion: torch.nn.Module,
        device: torch.device,
        metric_calculator: MetricCalculator,
    ):
        self.model = model
        self.criterion = criterion
        self.device = device
        self.metric_calculator = metric_calculator

    @torch.no_grad()
    def evaluate(self, dataloader: DataLoader) -> Dict[str, float]:
        self.model.eval()
        total_loss = 0.0
        num_samples = 0
        self.metric_calculator.reset()

        progress = tqdm(dataloader, desc="Evaluate", leave=False)
        for batch in progress:
            images = batch["image"].to(self.device, non_blocking=True)
            masks = batch["mask"].to(self.device, non_blocking=True)

            outputs = self.model(images)
            loss = self.criterion(outputs, masks)

            if not torch.isfinite(outputs).all() or not torch.isfinite(loss):
                raise FloatingPointError("Non-finite evaluation logits or loss")
            total_loss += loss.item() * images.size(0)
            num_samples += images.size(0)
            self.metric_calculator.update(outputs, masks)

        metrics = self.metric_calculator.compute()
        if not num_samples:
            raise RuntimeError("Empty evaluation dataloader")
        metrics["loss"] = total_loss / num_samples
        return metrics

    def format_metrics(self, metrics: Dict[str, float], prefix: str = "") -> str:
        lines = []
        for key in ["loss", "mae", "iou", "dice", "precision", "recall", "positive_dice",
                    "positive_recall", "empty_fp_rate", "pixel_precision", "pixel_recall"]:
            if key in metrics:
                name = f"{prefix}{key}" if prefix else key
                lines.append(f"{name}: {metrics[key]:.4f}")
        return ", ".join(lines)
