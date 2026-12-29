from typing import Dict, List

import torch


class MetricCalculator:
    """计算 MAE、IoU、Dice、Precision、Recall。"""

    def __init__(self, threshold: float = 0.5, metric_names: List[str] = None):
        self.threshold = threshold
        self.metric_names = metric_names or ["mae", "iou", "dice"]
        self.reset()

    def reset(self) -> None:
        self.total_mae = 0.0
        self.total_iou = 0.0
        self.total_dice = 0.0
        self.total_precision = 0.0
        self.total_recall = 0.0
        self.count = 0
        self.positive_count = 0
        self.positive_dice = 0.0
        self.positive_iou = 0.0
        self.positive_recall = 0.0
        self.empty_count = 0
        self.empty_fp_count = 0
        self.tp = self.fp = self.fn = 0.0
        self.pixel_count = 0
        self.probability_sum = 0.0
        self.probability_max = 0.0

    @staticmethod
    def _binarize(probs: torch.Tensor, threshold: float) -> torch.Tensor:
        return (probs >= threshold).float()

    def update(self, logits: torch.Tensor, targets: torch.Tensor) -> None:
        probs = torch.sigmoid(logits.float())
        preds = self._binarize(probs, self.threshold)

        batch_size = logits.size(0)
        probs_flat = probs.view(batch_size, -1)
        preds_flat = preds.view(batch_size, -1)
        targets_flat = targets.view(batch_size, -1)

        mae = torch.abs(probs_flat - targets_flat).mean(dim=1)
        intersection = (preds_flat * targets_flat).sum(dim=1)
        union = preds_flat.sum(dim=1) + targets_flat.sum(dim=1) - intersection

        iou = (intersection + 1e-6) / (union + 1e-6)
        dice = (2.0 * intersection + 1e-6) / (
            preds_flat.sum(dim=1) + targets_flat.sum(dim=1) + 1e-6
        )

        true_positive = intersection
        predicted_positive = preds_flat.sum(dim=1)
        actual_positive = targets_flat.sum(dim=1)

        precision = (true_positive + 1e-6) / (predicted_positive + 1e-6)
        recall = (true_positive + 1e-6) / (actual_positive + 1e-6)

        positive = actual_positive > 0
        self.positive_count += int(positive.sum().item())
        self.positive_dice += dice[positive].sum().item()
        self.positive_iou += iou[positive].sum().item()
        self.positive_recall += recall[positive].sum().item()
        self.empty_count += int((~positive).sum().item())
        self.empty_fp_count += int(((~positive) & (predicted_positive > 0)).sum().item())
        self.tp += true_positive.sum().item()
        self.fp += (predicted_positive - true_positive).sum().item()
        self.fn += (actual_positive - true_positive).sum().item()
        self.pixel_count += probs.numel()
        self.probability_sum += probs.sum().item()
        self.probability_max = max(self.probability_max, probs.max().item())

        self.total_mae += mae.sum().item()
        self.total_iou += iou.sum().item()
        self.total_dice += dice.sum().item()
        self.total_precision += precision.sum().item()
        self.total_recall += recall.sum().item()
        self.count += batch_size

    def compute(self) -> Dict[str, float]:
        if self.count == 0:
            return {
                "mae": 0.0,
                "iou": 0.0,
                "dice": 0.0,
                "precision": 0.0,
                "recall": 0.0,
            }

        return {
            "mae": self.total_mae / self.count,
            "iou": self.total_iou / self.count,
            "dice": self.total_dice / self.count,
            "precision": self.total_precision / self.count,
            "recall": self.total_recall / self.count,
            # Subset metrics are NaN when no member of that subset was evaluated.
            "positive_dice": self.positive_dice / self.positive_count if self.positive_count else float("nan"),
            "positive_iou": self.positive_iou / self.positive_count if self.positive_count else float("nan"),
            "positive_recall": self.positive_recall / self.positive_count if self.positive_count else float("nan"),
            "empty_fp_rate": self.empty_fp_count / self.empty_count if self.empty_count else float("nan"),
            "positive_images": self.positive_count,
            "empty_images": self.empty_count,
            "pixel_precision": self.tp / (self.tp + self.fp) if self.tp + self.fp else float("nan"),
            "pixel_recall": self.tp / (self.tp + self.fn) if self.tp + self.fn else float("nan"),
            "pixel_iou": self.tp / (self.tp + self.fp + self.fn) if self.tp + self.fp + self.fn else float("nan"),
            "pixel_dice": 2 * self.tp / (2 * self.tp + self.fp + self.fn) if 2 * self.tp + self.fp + self.fn else float("nan"),
            "pred_positive_fraction": (self.tp + self.fp) / self.pixel_count,
            "target_positive_fraction": (self.tp + self.fn) / self.pixel_count,
            "probability_mean": self.probability_sum / self.pixel_count,
            "probability_max": self.probability_max,
        }

    def compute_selected(self) -> Dict[str, float]:
        metrics = self.compute()
        return {name: metrics[name] for name in self.metric_names if name in metrics}
