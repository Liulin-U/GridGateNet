from pathlib import Path
from typing import Any, Dict, Optional

import torch
import numpy as np
import random
import math
import warnings


class CheckpointManager:
    """保存和加载 best / last 模型检查点。"""

    def __init__(self, save_dir: Path, config: Dict[str, Any]):
        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)

        checkpoint_cfg = config["checkpoint"]
        self.best_name = checkpoint_cfg["best_name"]
        self.last_name = checkpoint_cfg["last_name"]
        self.save_optimizer = checkpoint_cfg.get("save_optimizer", True)

        train_cfg = config["train"]
        self.monitor_metric = train_cfg["monitor_metric"]
        self.monitor_mode = train_cfg["monitor_mode"]
        self.best_score = None

    def _is_better(self, current: float, best: float) -> bool:
        if self.monitor_mode == "max":
            return current > best
        return current < best

    def _metric_key(self, metrics: Dict[str, float]) -> str:
        key = self.monitor_metric
        if key.startswith("val_"):
            key = key[4:]
        return key

    def should_save_best(self, metrics: Dict[str, float]) -> bool:
        metric_key = self._metric_key(metrics)
        if metric_key not in metrics:
            raise KeyError(f"Monitor metric '{self.monitor_metric}' not found in metrics")

        current = metrics[metric_key]
        if not math.isfinite(current):
            raise ValueError(f"Monitor metric '{self.monitor_metric}' is not finite")
        if self.best_score is None:
            self.best_score = current
            return True

        if self._is_better(current, self.best_score):
            self.best_score = current
            return True

        return False

    def save(
        self,
        model: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        epoch: int,
        metrics: Dict[str, float],
        filename: str,
        scheduler: Optional[torch.optim.lr_scheduler._LRScheduler] = None,
        scaler=None,
        extra_state: Optional[Dict[str, Any]] = None,
    ) -> Path:
        checkpoint = {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "metrics": metrics,
            "best_score": self.best_score,
            "checkpoint_format_version": 2,
            "scheduler_step_timing": "after_step",
            "extra_state": extra_state or {},
        }
        # Store NumPy RNG as primitive values/tensor so weights_only loading works.
        numpy_rng = np.random.get_state()
        checkpoint["rng_state"] = {
            "python": random.getstate(), "torch": torch.get_rng_state(),
            "numpy": {"algorithm": numpy_rng[0], "keys": torch.from_numpy(numpy_rng[1].astype(np.int64)),
                      "position": numpy_rng[2], "has_gauss": numpy_rng[3], "cached_gauss": numpy_rng[4]},
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
        }
        if scaler is not None:
            checkpoint["scaler_state_dict"] = scaler.state_dict()

        if self.save_optimizer:
            checkpoint["optimizer_state_dict"] = optimizer.state_dict()
            if scheduler is not None:
                checkpoint["scheduler_state_dict"] = scheduler.state_dict()

        save_path = self.save_dir / filename
        temporary = save_path.with_suffix(save_path.suffix + ".tmp")
        torch.save(checkpoint, temporary)
        temporary.replace(save_path)
        return save_path

    def save_best(
        self,
        model: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        epoch: int,
        metrics: Dict[str, float],
        scheduler: Optional[torch.optim.lr_scheduler._LRScheduler] = None,
        scaler=None,
        extra_state: Optional[Dict[str, Any]] = None,
    ) -> Path:
        return self.save(model, optimizer, epoch, metrics, self.best_name, scheduler, scaler, extra_state)

    def save_last(
        self,
        model: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        epoch: int,
        metrics: Dict[str, float],
        scheduler: Optional[torch.optim.lr_scheduler._LRScheduler] = None,
        scaler=None,
        extra_state: Optional[Dict[str, Any]] = None,
    ) -> Path:
        return self.save(model, optimizer, epoch, metrics, self.last_name, scheduler, scaler, extra_state)

    def load(
        self,
        model: torch.nn.Module,
        checkpoint_path: Path,
        optimizer: Optional[torch.optim.Optimizer] = None,
        scheduler: Optional[torch.optim.lr_scheduler._LRScheduler] = None,
        device: Optional[torch.device] = None,
        scaler=None,
        restore_rng: bool = False,
    ) -> Dict[str, Any]:
        checkpoint_path = Path(checkpoint_path)
        if not checkpoint_path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

        map_location = device if device is not None else "cpu"
        checkpoint = torch.load(checkpoint_path, map_location=map_location, weights_only=True)
        model.load_state_dict(checkpoint["model_state_dict"])

        if optimizer is not None and "optimizer_state_dict" in checkpoint:
            optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

        if scheduler is not None and "scheduler_state_dict" in checkpoint:
            scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
            if checkpoint.get("scheduler_step_timing") != "after_step":
                # Legacy train.py saved BEFORE its end-of-epoch scheduler step.
                if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                    scheduler.step(checkpoint["metrics"]["loss"])
                else:
                    scheduler.step()
                warnings.warn("Advanced legacy scheduler once to restore the next epoch learning rate")

        scores = []
        if checkpoint.get("best_score") is not None:
            scores.append(float(checkpoint["best_score"]))
        key = self._metric_key(checkpoint.get("metrics", {}))
        if key in checkpoint.get("metrics", {}):
            scores.append(float(checkpoint["metrics"][key]))
        # Older last checkpoints omitted historical best; recover its sibling.
        sibling = checkpoint_path.parent / self.best_name
        if "best_score" not in checkpoint and sibling.is_file() and sibling != checkpoint_path:
            old_best = torch.load(sibling, map_location="cpu", weights_only=True)
            if key in old_best.get("metrics", {}):
                scores.append(float(old_best["metrics"][key]))
        scores = [score for score in scores if math.isfinite(score)]
        if scores:
            self.best_score = max(scores) if self.monitor_mode == "max" else min(scores)

        if scaler is not None:
            if checkpoint.get("scaler_state_dict"):
                scaler.load_state_dict(checkpoint["scaler_state_dict"])
            elif scaler.is_enabled():
                warnings.warn("Legacy checkpoint has no AMP scaler state; exact resumption is unavailable")
        if restore_rng:
            state = checkpoint.get("rng_state")
            if state:
                random.setstate(state["python"])
                torch.set_rng_state(state["torch"].cpu())
                nr = state["numpy"]
                np.random.set_state((nr["algorithm"], nr["keys"].cpu().numpy().astype(np.uint32),
                                     nr["position"], nr["has_gauss"], nr["cached_gauss"]))
                if state["cuda"] and torch.cuda.is_available():
                    torch.cuda.set_rng_state_all([s.cpu() for s in state["cuda"]])
            else:
                warnings.warn("Legacy checkpoint has no random-generator state; exact resumption is unavailable")

        return checkpoint
