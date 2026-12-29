import os

os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")

import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from models.model_wrapper import build_model
from pipeline.checkpoint import CheckpointManager
from pipeline.dataset import CrackSegmentationDataset
from pipeline.evaluator import Evaluator
from pipeline.losses import build_loss
from pipeline.metrics import MetricCalculator
from pipeline.transforms import get_val_transforms
from pipeline.utils import (
    get_device,
    get_experiment_dir,
    get_model_names,
    load_config,
    set_seed,
)


def build_eval_dataloader(config, split):
    data_cfg = config["data"]
    dataset = CrackSegmentationDataset(
        root_dir=data_cfg["root_dir"],
        split=split,
        image_folder=data_cfg["image_folder"],
        mask_folder=data_cfg["mask_folder"],
        image_exts=data_cfg.get("image_exts"),
        transform=get_val_transforms(
            data_cfg["image_size"],
            data_cfg["in_channels"],
            data_cfg["mask_threshold"],
        ),
    )

    return DataLoader(
        dataset,
        batch_size=config["eval"]["batch_size"],
        shuffle=False,
        num_workers=config["eval"]["num_workers"],
        pin_memory=True,
    )


def evaluate_model(config, model_name):
    eval_cfg = config["eval"]
    data_cfg = config["data"]
    device = get_device(eval_cfg["device"])

    split = eval_cfg.get("mode", "test")
    if split not in (data_cfg["val_split"], data_cfg["test_split"]):
        split = data_cfg["test_split"]

    exp_dir = get_experiment_dir(config, model_name)
    checkpoint_path = exp_dir / eval_cfg["checkpoint_name"]

    model = build_model(
        model_name,
        data_cfg["in_channels"],
        data_cfg["out_channels"],
        smp_config=config.get("smp"),
    ).to(device)

    checkpoint_manager = CheckpointManager(exp_dir, config)
    checkpoint = checkpoint_manager.load(model, checkpoint_path, device=device)
    print(f"Loaded checkpoint: {checkpoint_path}")
    print(f"Checkpoint epoch: {checkpoint.get('epoch', 'unknown')}")

    criterion = build_loss(config)
    metric_calculator = MetricCalculator(
        threshold=config["metrics"]["threshold"],
        metric_names=config["metrics"]["names"],
    )

    evaluator = Evaluator(model, criterion, device, metric_calculator)
    dataloader = build_eval_dataloader(config, split)
    metrics = evaluator.evaluate(dataloader)

    print(f"\n[{model_name}] {split} results:")
    print(evaluator.format_metrics(metrics))

    return metrics


def main():
    parser = argparse.ArgumentParser(description="Evaluate crack segmentation models")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/GridGateNet.yaml",
        help="Path to config yaml",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Model name. If omitted, evaluate all configured models.",
    )
    args = parser.parse_args()

    config = load_config(args.config)
    set_seed(config["project"]["seed"])

    if args.model:
        model_names = [args.model]
    else:
        model_names = get_model_names(config)

    all_results = {}
    for model_name in model_names:
        all_results[model_name] = evaluate_model(config, model_name)

    print("\nSummary:")
    for model_name, metrics in all_results.items():
        print(
            f"{model_name}: "
            f"loss={metrics['loss']:.4f}, "
            f"mae={metrics['mae']:.4f}, "
            f"iou={metrics['iou']:.4f}, "
            f"dice={metrics['dice']:.4f}, "
            f"precision={metrics['precision']:.4f}, "
            f"recall={metrics['recall']:.4f}"
        )


if __name__ == "__main__":
    main()
