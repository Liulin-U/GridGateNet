from typing import Any, Dict, Optional
import math

import torch
from torch.cuda.amp import GradScaler, autocast
from torch.utils.data import DataLoader
from tqdm import tqdm

from pipeline.metrics import MetricCalculator
from pipeline.utils import get_lr


class Trainer:
    """训练循环：前向、反向、参数更新与 loss 统计。"""

    def __init__(
        self,
        model: torch.nn.Module,
        criterion: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        device: torch.device,
        enable_amp: bool = True,
        gradient_clip_norm: Optional[float] = None,
    ):
        self.model = model
        self.criterion = criterion
        self.optimizer = optimizer
        self.device = device
        self.enable_amp = enable_amp and device.type == "cuda"
        self.scaler = GradScaler(enabled=self.enable_amp)
        self.gradient_clip_norm = gradient_clip_norm
        if gradient_clip_norm is not None and gradient_clip_norm <= 0:
            raise ValueError("gradient_clip_norm must be positive or null")
        self.last_train_stats = {}

    def train_one_epoch(self, dataloader: DataLoader) -> float:
        self.model.train()
        total_loss = 0.0
        num_samples = 0
        stats = dict(bce=0.0, dice_loss=0.0, grad_norm=0.0, amp_skipped_steps=0,
                     probability_mean=0.0, pred_positive_fraction=0.0)
        component_samples = grad_batches = 0

        progress = tqdm(dataloader, desc="Train", leave=False)
        for batch in progress:
            images = batch["image"].to(self.device, non_blocking=True)
            masks = batch["mask"].to(self.device, non_blocking=True)

            self.optimizer.zero_grad(set_to_none=True)

            with autocast(enabled=self.enable_amp):
                outputs = self.model(images)
            # Only the network uses autocast. Loss arithmetic and sigmoid must
            # remain float32, including empty-mask Dice.
            with autocast(enabled=False):
                loss = self.criterion(outputs, masks)
            if not torch.isfinite(outputs).all() or not torch.isfinite(loss):
                raise FloatingPointError("Non-finite logits or loss; optimizer was not updated")

            if self.enable_amp:
                self.scaler.scale(loss).backward()
                self.scaler.unscale_(self.optimizer)
            else:
                loss.backward()

            if self.gradient_clip_norm is not None:
                grad_norm = torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(), self.gradient_clip_norm,
                    error_if_nonfinite=not self.enable_amp,
                )
            else:
                norms = [p.grad.detach().float().norm() for p in self.model.parameters() if p.grad is not None]
                grad_norm = torch.stack(norms).norm() if norms else torch.tensor(0.0)
            norm_value = grad_norm.item()
            if not self.enable_amp and not math.isfinite(norm_value):
                raise FloatingPointError("Non-finite gradients; optimizer was not updated")
            if math.isfinite(norm_value):
                stats["grad_norm"] += norm_value
                grad_batches += 1

            if self.enable_amp:
                previous_scale = self.scaler.get_scale()
                self.scaler.step(self.optimizer)
                self.scaler.update()
                stats["amp_skipped_steps"] += int(self.scaler.get_scale() < previous_scale)
            else:
                self.optimizer.step()

            n = images.size(0)
            total_loss += loss.item() * n
            num_samples += n
            components = getattr(self.criterion, "last_components", {})
            if components:
                stats["bce"] += float(components["bce"]) * n
                stats["dice_loss"] += float(components["dice"]) * n
                component_samples += n
            with torch.no_grad():
                probs = outputs.detach().float().sigmoid()
                stats["probability_mean"] += probs.mean().item() * n
                stats["pred_positive_fraction"] += (probs >= 0.5).float().mean().item() * n
            progress.set_postfix(loss=f"{loss.item():.4f}")

        if not num_samples:
            raise RuntimeError("Empty training dataloader")
        self.last_train_stats = {
            **stats,
            "bce": stats["bce"] / component_samples if component_samples else float("nan"),
            "dice_loss": stats["dice_loss"] / component_samples if component_samples else float("nan"),
            "grad_norm": stats["grad_norm"] / max(grad_batches, 1),
            "probability_mean": stats["probability_mean"] / num_samples,
            "pred_positive_fraction": stats["pred_positive_fraction"] / num_samples,
            "amp_scale": self.scaler.get_scale(),
        }
        return total_loss / num_samples

    @torch.no_grad()
    def validate(
        self,
        dataloader: DataLoader,
        metric_calculator: MetricCalculator,
    ) -> Dict[str, float]:
        self.model.eval()
        total_loss = 0.0
        num_samples = 0
        metric_calculator.reset()

        progress = tqdm(dataloader, desc="Val", leave=False)
        for batch in progress:
            images = batch["image"].to(self.device, non_blocking=True)
            masks = batch["mask"].to(self.device, non_blocking=True)

            outputs = self.model(images)
            loss = self.criterion(outputs, masks)
            if not torch.isfinite(outputs).all() or not torch.isfinite(loss):
                raise FloatingPointError("Non-finite validation logits or loss")

            total_loss += loss.item() * images.size(0)
            num_samples += images.size(0)
            metric_calculator.update(outputs, masks)

        metrics = metric_calculator.compute()
        if not num_samples:
            raise RuntimeError("Empty validation dataloader")
        metrics["loss"] = total_loss / num_samples
        return metrics
