import os

os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")

import argparse
import copy
import gc
import json
import warnings
import yaml
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from models.model_wrapper import build_model
from pipeline.checkpoint import CheckpointManager
from pipeline.dataset import CrackSegmentationDataset
from pipeline.logger import TrainingLogger
from pipeline.losses import build_loss
from pipeline.run_state import (
    RunLock,
    atomic_text,
    ensure_fresh_outputs,
    read_checkpoint,
    require_recovery_state,
    resolve_model_run_action,
    validate_run_protocol,
)
from pipeline.metrics import MetricCalculator
from pipeline.trainer import Trainer
from pipeline.transforms import get_train_transforms, get_val_transforms
from pipeline.utils import (
    count_parameters,
    ensure_dir,
    get_device,
    get_experiment_dir,
    get_lr,
    get_model_names,
    load_config,
    set_seed,
    validate_camera_groups,
)
from pipeline.visualizer import Visualizer


def build_scheduler(optimizer, config):
    train_cfg = config["train"]
    scheduler_name = train_cfg.get("scheduler", "none").lower()
    num_epochs = train_cfg["num_epochs"]

    if scheduler_name == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs)
    if scheduler_name == "step":
        return torch.optim.lr_scheduler.StepLR(optimizer, step_size=30, gamma=0.1)
    if scheduler_name == "plateau":
        return torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min")
    return None


def build_optimizer(model, config):
    train_cfg = config["train"]
    optimizer_name = train_cfg.get("optimizer", "adamw").lower()
    lr = train_cfg["learning_rate"]
    weight_decay = train_cfg.get("weight_decay", 0.0)

    if optimizer_name == "adam":
        return torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    if optimizer_name == "sgd":
        return torch.optim.SGD(
            model.parameters(), lr=lr, momentum=0.9, weight_decay=weight_decay
        )
    return torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)


def build_dataloader(config, split, transform):
    data_cfg = config["data"]
    dataset = CrackSegmentationDataset(
        root_dir=data_cfg["root_dir"],
        split=split,
        image_folder=data_cfg["image_folder"],
        mask_folder=data_cfg["mask_folder"],
        image_exts=data_cfg.get("image_exts"),
        transform=transform,
    )

    if split == config["data"]["train_split"]:
        batch_size = config["train"]["batch_size"]
        num_workers = config["train"]["num_workers"]
        shuffle = True
        # Drop leftover batch of size 1: BatchNorm (e.g. GridGateNet ASPP) requires N>1 in train mode.
        drop_last = True
    else:
        batch_size = config["eval"]["batch_size"]
        num_workers = config["eval"]["num_workers"]
        shuffle = False
        drop_last = False

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=drop_last,
        # Independent of the number of random draws during model construction.
        generator=torch.Generator().manual_seed(int(config["project"]["seed"]) + (0 if shuffle else 1)),
    )


def train_single_model(config, model_name):
    # Also protect direct Python callers, not only the CLI model queue.
    with RunLock(get_experiment_dir(config, model_name) / ".training.lock"):
        return _train_single_model(config, model_name)


def _train_single_model(config, model_name):
    print(f"\n{'=' * 60}\nTraining model: {model_name}\n{'=' * 60}")

    data_cfg = config["data"]
    train_cfg = config["train"]
    logging_cfg = config["logging"]
    exp_dir = get_experiment_dir(config, model_name)
    resuming = bool(config["checkpoint"].get("resume", False))
    if resuming and not config["checkpoint"].get("resume_path"):
        raise ValueError("checkpoint.resume requires an explicit resume_path")
    protocol = validate_run_protocol(config, model_name, exp_dir)
    if resuming:
        source = Path(config["checkpoint"]["resume_path"])
        saved = read_checkpoint(source)
        validate_run_protocol(config, model_name, source.parent, saved, required=True)
        require_recovery_state(saved, config, source)
        del saved
    else:
        ensure_fresh_outputs(config, exp_dir)
    set_seed(config["project"]["seed"])
    validate_camera_groups(config)
    exp_dir = ensure_dir(exp_dir)
    device = get_device(train_cfg["device"])

    train_loader = build_dataloader(
        config,
        data_cfg["train_split"],
        get_train_transforms(
            data_cfg["image_size"],
            data_cfg["in_channels"],
            data_cfg["mask_threshold"],
        ),
    )
    val_loader = build_dataloader(
        config,
        data_cfg["val_split"],
        get_val_transforms(
            data_cfg["image_size"],
            data_cfg["in_channels"],
            data_cfg["mask_threshold"],
        ),
    )

    model = build_model(
        model_name,
        data_cfg["in_channels"],
        data_cfg["out_channels"],
        smp_config=config.get("smp"),
    ).to(device)

    print(f"Trainable parameters: {count_parameters(model):,}")

    criterion = build_loss(config)
    optimizer = build_optimizer(model, config)
    scheduler = build_scheduler(optimizer, config)

    metric_calculator = MetricCalculator(
        threshold=config["metrics"]["threshold"],
        metric_names=config["metrics"]["names"],
    )

    trainer = Trainer(
        model=model,
        criterion=criterion,
        optimizer=optimizer,
        device=device,
        enable_amp=train_cfg.get("enable_amp", False),
        gradient_clip_norm=train_cfg.get("gradient_clip_norm"),
    )

    checkpoint_manager = CheckpointManager(exp_dir, config)
    visualizer = Visualizer(exp_dir)

    # Keep the actual protocol beside each model, including module switches.
    snapshot = exp_dir / "run_config.yaml"
    protocol_path = exp_dir / "run_protocol.json"
    if not protocol_path.exists():
        if resuming:
            warnings.warn("Adopting a legacy run: YAML settings were checked, but the original "
                          "dataset manifest hash was not recorded. Dataset identity is frozen from now on.")
        atomic_text(protocol_path, json.dumps(protocol, ensure_ascii=False, indent=2))
    if not snapshot.exists():
        atomic_text(snapshot, yaml.safe_dump(config, allow_unicode=True, sort_keys=False))
    elif resuming:
        # Keep the initial snapshot and record the effective resume settings too.
        atomic_text(exp_dir / "resume_config.yaml",
                    yaml.safe_dump(config, allow_unicode=True, sort_keys=False))
    atomic_text(exp_dir / "runtime.json", json.dumps({
        "model": model_name, "seed": config["project"]["seed"],
        "torch": str(torch.__version__), "device": str(device),
        "ablation_options": getattr(model, "ablation_options", None),
        "protocol_version": 2, "loss_precision": "float32", "resuming": resuming,
    }, ensure_ascii=False, indent=2))

    logger = None
    if logging_cfg.get("save_log", True):
        logger = TrainingLogger(exp_dir / logging_cfg["log_name"], logging_cfg["log_metrics"])

    start_epoch = 1
    if config["checkpoint"].get("resume", False) and config["checkpoint"].get("resume_path"):
        resume_path = Path(config["checkpoint"]["resume_path"])
        checkpoint = checkpoint_manager.load(model, resume_path, optimizer, scheduler, device,
                                             scaler=trainer.scaler, restore_rng=True)
        loader_states = checkpoint.get("extra_state", {}).get("loader_rng", {})
        for name, loader in (("train", train_loader), ("val", val_loader)):
            if name in loader_states:
                loader.generator.set_state(loader_states[name].cpu())
        start_epoch = checkpoint.get("epoch", 0) + 1
        if logger is not None:
            logger.reconcile_checkpoint(start_epoch - 1, checkpoint.get("extra_state", {}).get("log_metrics"))
        print(f"Resumed from epoch {start_epoch - 1}: {resume_path}")

    for epoch in range(start_epoch, train_cfg["num_epochs"] + 1):
        train_loss = trainer.train_one_epoch(train_loader)
        val_metrics = trainer.validate(val_loader, metric_calculator)

        log_metrics = {
            "train_loss": train_loss,
            "val_loss": val_metrics["loss"],
            "val_mae": val_metrics["mae"],
            "val_iou": val_metrics["iou"],
            "val_dice": val_metrics["dice"],
            "learning_rate": get_lr(optimizer),
        }
        log_metrics.update({"train_" + key: value for key, value in trainer.last_train_stats.items()})
        log_metrics.update({"val_" + key: value for key, value in val_metrics.items() if key != "loss"})

        print(
            f"Epoch [{epoch}/{train_cfg['num_epochs']}] "
            f"train_loss={train_loss:.4f}, val_loss={val_metrics['loss']:.4f}, "
            f"val_iou={val_metrics['iou']:.4f}, val_dice={val_metrics['dice']:.4f}"
        )

        is_best = checkpoint_manager.should_save_best(val_metrics)
        if val_metrics.get("positive_images", 0) and val_metrics.get("positive_recall", 1) < 1e-6:
            warnings.warn(f"Epoch {epoch}: zero recall on positive validation images; inspect probability and loss diagnostics")
        if trainer.last_train_stats.get("amp_skipped_steps", 0):
            warnings.warn(f"Epoch {epoch}: AMP skipped {trainer.last_train_stats['amp_skipped_steps']} optimizer steps")

        if scheduler is not None:
            if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                scheduler.step(val_metrics["loss"])
            else:
                scheduler.step()

        if (
            logging_cfg.get("save_val_prediction", False)
            and epoch % logging_cfg.get("val_vis_interval", 10) == 0
        ):
            save_val_visualizations(model, val_loader, device, visualizer, epoch, config)

        # Save the state needed by the NEXT epoch, after scheduler and any
        # visualization dataloader iteration have consumed their randomness.
        extra = {"loader_rng": {"train": train_loader.generator.get_state(),
                                "val": val_loader.generator.get_state()},
                 "log_metrics": log_metrics,
                 "training_protocol": protocol}
        if is_best:
            checkpoint_manager.save_best(model, optimizer, epoch, val_metrics, scheduler, trainer.scaler, extra)
            print(f"Saved best model to {exp_dir / config['checkpoint']['best_name']}")
        if epoch % train_cfg.get("save_interval", 1) == 0 or epoch == train_cfg["num_epochs"]:
            checkpoint_manager.save_last(model, optimizer, epoch, val_metrics, scheduler, trainer.scaler, extra)
            print(f"[checkpoint] {model_name}: epoch {epoch} committed; safe to stop/restart")
        if logger is not None:
            logger.log(epoch, log_metrics)

    if logger is not None and logging_cfg.get("save_curve", True):
        visualizer.save_curves(logger.get_history())


@torch.no_grad()
def save_val_visualizations(model, dataloader, device, visualizer, epoch, config):
    model.eval()
    save_dir = visualizer.val_pred_dir / f"epoch_{epoch:03d}"
    save_dir.mkdir(parents=True, exist_ok=True)

    batch = next(iter(dataloader))
    images = batch["image"].to(device)
    masks = batch["mask"].to(device)
    outputs = model(images)
    preds = (torch.sigmoid(outputs) >= config["metrics"]["threshold"]).float()

    num_samples = min(4, images.size(0))
    for idx in range(num_samples):
        visualizer.save_comparison(
            images[idx].cpu(),
            masks[idx].cpu(),
            preds[idx].cpu(),
            save_dir / f"sample_{idx}_compare.png",
            title=f"Epoch {epoch}",
        )
        visualizer.save_overlay(
            images[idx].cpu(),
            preds[idx].cpu(),
            save_dir / f"sample_{idx}_overlay.png",
        )
        visualizer.save_error_map(
            masks[idx].cpu(),
            preds[idx].cpu(),
            save_dir / f"sample_{idx}_error.png",
        )


def main():
    parser = argparse.ArgumentParser(description="Train crack segmentation models")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/GridGateNet.yaml",
        help="Path to config yaml",
    )
    parser.add_argument(
        "--auto-resume",
        dest="auto_resume",
        action="store_true",
        default=True,
        help="Skip finished models and resume unfinished ones from last_model.pth (default: on)",
    )
    parser.add_argument(
        "--no-auto-resume",
        dest="auto_resume",
        action="store_false",
        help="Disable auto resume; require empty run dirs or explicit checkpoint.resume in yaml",
    )
    args = parser.parse_args()

    config = load_config(args.config)

    model_names = get_model_names(config)
    if config["checkpoint"].get("resume", False) and len(model_names) != 1:
        raise ValueError("An explicit resume_path can resume only one selected model")
    if len(model_names) != len(set(model_names)):
        raise ValueError("experiment.model_names contains duplicate models")

    project = config["project"]
    case_dir = Path(project["result_dir"]) / project["case_name"]
    with RunLock(case_dir / ".training.lock"):
        # Check the whole queue before spending GPU time on its first model.
        plan = [(name, resolve_model_run_action(config, name, args.auto_resume))
                for name in model_names]
        for model_name, (action, resume_path) in plan:
            if action == "skip":
                print(f"\n[skip] {model_name}: verified completed weights ({config['train']['num_epochs']} epochs)")
                continue
            model_config = copy.deepcopy(config)
            model_config["checkpoint"]["resume"] = action == "resume"
            model_config["checkpoint"]["resume_path"] = str(resume_path) if resume_path else None
            if action == "resume":
                print(f"\n[auto-resume] {model_name}: {resume_path}")
            try:
                train_single_model(model_config, model_name)
            except KeyboardInterrupt:
                print(f"\n[interrupted] {model_name}: restart with the same command. "
                      "The unfinished epoch will replay from the latest saved checkpoint; "
                      "if none exists, training restarts at epoch 1.")
                raise
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
