from pathlib import Path
from typing import Dict, List, Optional

import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image

from pipeline.transforms import IMAGENET_MEAN, IMAGENET_STD


class Visualizer:
    """保存训练曲线与预测可视化结果。"""

    def __init__(self, save_dir: Path):
        self.save_dir = Path(save_dir)
        self.curve_dir = self.save_dir / "curves"
        self.val_pred_dir = self.save_dir / "val_predictions"
        self.curve_dir.mkdir(parents=True, exist_ok=True)
        self.val_pred_dir.mkdir(parents=True, exist_ok=True)

    def save_curves(self, history: List[Dict[str, str]]) -> None:
        if not history:
            return

        def _to_float(value):
            try:
                return float(value)
            except (TypeError, ValueError):
                return None

        epochs = [int(row["epoch"]) for row in history if row.get("epoch")]

        curve_map = {
            "loss_curve.png": ["train_loss", "val_loss"],
            "iou_curve.png": ["val_iou"],
            "dice_curve.png": ["val_dice"],
        }

        for filename, metric_keys in curve_map.items():
            plt.figure(figsize=(8, 5))
            has_data = False

            for metric_key in metric_keys:
                values = [_to_float(row.get(metric_key)) for row in history]
                if any(v is not None for v in values):
                    plt.plot(epochs, values, marker="o", label=metric_key)
                    has_data = True

            if not has_data:
                plt.close()
                continue

            plt.xlabel("Epoch")
            plt.ylabel("Value")
            plt.title(filename.replace("_", " ").replace(".png", ""))
            plt.legend()
            plt.grid(True, alpha=0.3)
            plt.tight_layout()
            plt.savefig(self.curve_dir / filename, dpi=150)
            plt.close()

    @staticmethod
    def _to_numpy_image(tensor: torch.Tensor, denormalize: Optional[bool] = None) -> np.ndarray:
        image = tensor.detach().cpu().float()
        if image.ndim == 3 and image.shape[0] in (1, 3):
            image = image.permute(1, 2, 0)
        image = image.numpy()

        is_rgb = image.ndim == 3 and image.shape[-1] == 3
        if denormalize is None:
            # 训练/验证 dataloader 使用 ImageNet 归一化；推理传入 [0, 1] 原图
            denormalize = is_rgb and (image.min() < -0.01 or image.max() > 1.01)

        if denormalize and is_rgb:
            mean = np.array(IMAGENET_MEAN, dtype=np.float32)
            std = np.array(IMAGENET_STD, dtype=np.float32)
            image = image * std + mean

        if is_rgb:
            image = np.clip(image, 0, 1)
        else:
            image = np.clip(image.squeeze(), 0, 1)
        return image

    @staticmethod
    def _to_numpy_mask(tensor: torch.Tensor) -> np.ndarray:
        # Remove only batch/channel axes; retain one-pixel spatial dimensions.
        mask = tensor.detach().cpu().numpy()
        if mask.ndim > 2 and all(size == 1 for size in mask.shape[:-2]):
            mask = mask.reshape(mask.shape[-2:])
        if mask.ndim != 2:
            raise ValueError("Expected a single mask with shape H,W, 1,H,W or 1,1,H,W")
        return (mask > 0.5).astype(np.uint8) * 255

    def save_comparison(
        self,
        image: torch.Tensor,
        gt_mask: torch.Tensor,
        pred_mask: torch.Tensor,
        save_path: Path,
        title: Optional[str] = None,
    ) -> None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)

        image_np = self._to_numpy_image(image)
        gt_np = self._to_numpy_mask(gt_mask)
        pred_np = self._to_numpy_mask(pred_mask)

        fig, axes = plt.subplots(1, 3, figsize=(12, 4))
        axes[0].imshow(image_np, cmap=None if image_np.ndim == 3 else "gray")
        axes[0].set_title("Origin")
        axes[0].axis("off")

        axes[1].imshow(gt_np, cmap="gray")
        axes[1].set_title("Ground Truth")
        axes[1].axis("off")

        axes[2].imshow(pred_np, cmap="gray")
        axes[2].set_title("Prediction")
        axes[2].axis("off")

        if title:
            fig.suptitle(title)

        plt.tight_layout()
        plt.savefig(save_path, dpi=150)
        plt.close()

    def save_overlay(
        self,
        image: torch.Tensor,
        pred_mask: torch.Tensor,
        save_path: Path,
        color: tuple = (255, 0, 0),
        alpha: float = 0.45,
    ) -> None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)

        image_np = self._to_numpy_image(image)
        if image_np.ndim == 2:
            image_np = np.stack([image_np] * 3, axis=-1)

        image_uint8 = (image_np * 255).astype(np.uint8)
        pred_np = self._to_numpy_mask(pred_mask) > 0

        overlay = image_uint8.copy()
        for c in range(3):
            overlay[:, :, c] = np.where(
                pred_np,
                (1 - alpha) * overlay[:, :, c] + alpha * color[c],
                overlay[:, :, c],
            )

        Image.fromarray(overlay.astype(np.uint8)).save(save_path)

    def save_error_map(
        self,
        gt_mask: torch.Tensor,
        pred_mask: torch.Tensor,
        save_path: Path,
    ) -> None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)

        gt = self._to_numpy_mask(gt_mask) > 0
        pred = self._to_numpy_mask(pred_mask) > 0

        error_map = np.zeros((*gt.shape, 3), dtype=np.uint8)
        # 漏检: 绿色 (GT=1, Pred=0)
        error_map[gt & ~pred] = [0, 255, 0]
        # 误检: 红色 (GT=0, Pred=1)
        error_map[~gt & pred] = [255, 0, 0]

        Image.fromarray(error_map).save(save_path)
