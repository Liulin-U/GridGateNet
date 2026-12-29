"""Single-writer locks and protocol checks for restartable model queues."""
import csv
import hashlib
import json
import os
import warnings
from collections.abc import Mapping
from pathlib import Path

import yaml


class RunLock:
    """An OS-held lock: process exit releases it, including abnormal exit.

    Keep the lock file on disk; deleting it would allow locks on two inodes.
    A surviving file alone never means the experiment is still running.
    """

    def __init__(self, path):
        self.path = Path(path)
        self.handle = None

    def __enter__(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        handle = open(self.path, "a+b", buffering=0)
        try:
            if os.name == "nt":
                import msvcrt
                if self.path.stat().st_size == 0:
                    handle.write(b"\0")
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            handle.close()
            raise RuntimeError(
                f"Training directory is locked by another process: {self.path.parent}. "
                "Stop the previous training process before restarting; do not delete the lock file."
            ) from error
        self.handle = handle
        return self

    def __exit__(self, *exc):
        try:
            self.handle.seek(0)
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(self.handle.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl
                fcntl.flock(self.handle.fileno(), fcntl.LOCK_UN)
        finally:
            self.handle.close()
            self.handle = None


def atomic_text(path, text):
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(path)


def training_protocol(config, model_name, include_manifest=True):
    # Queue order, output paths and resume flags do not change model training.
    data = dict(config["data"])
    root = Path(data["root_dir"]).resolve()
    data["root_dir"] = os.path.normcase(str(root))
    train = {k: v for k, v in config["train"].items()
             if k not in ("save_interval", "diagnostics")}
    logging = config["logging"]
    protocol = dict(version=1, model=model_name, seed=config["project"]["seed"],
                    data=data, train=train, smp=config.get("smp", {}),
                    loss=config["loss"], metrics=config["metrics"],
                    eval=config.get("eval", {}), train_drop_last=True,
                    save_optimizer=config["checkpoint"].get("save_optimizer", True),
                    log_schema={key: logging.get(key) for key in
                                ("save_log", "log_name", "log_metrics")})
    if include_manifest:
        manifest = root / "split_manifest.csv"
        protocol["dataset_manifest_sha256"] = (
            hashlib.sha256(manifest.read_bytes()).hexdigest() if manifest.is_file() else None)
    return protocol


def _differences(old, new, prefix=""):
    if isinstance(old, dict) and isinstance(new, dict):
        result = []
        for key in sorted(old.keys() | new.keys()):
            name = f"{prefix}.{key}" if prefix else key
            if key not in old or key not in new:
                result.append(name)
            else:
                result.extend(_differences(old[key], new[key], name))
        return result
    return [] if old == new else [prefix]


def validate_run_protocol(config, model_name, directory, checkpoint=None, required=False):
    """Check before any training writes, including when a model will be skipped."""
    directory = Path(directory)
    expected = training_protocol(config, model_name)
    recorded = []
    frozen = directory / "run_protocol.json"
    snapshot = directory / "run_config.yaml"
    if frozen.is_file():
        recorded.append(json.loads(frozen.read_text(encoding="utf-8")))
    if snapshot.is_file():
        old = yaml.safe_load(snapshot.read_text(encoding="utf-8"))
        recorded.append(training_protocol(old, model_name, include_manifest=False))
    embedded = (checkpoint or {}).get("extra_state", {}).get("training_protocol")
    if embedded is not None:
        recorded.append(embedded)
    if required and not recorded:
        raise ValueError(f"No saved training protocol for {directory}; cannot safely resume/skip. "
                         "Use the original run_config.yaml or a new case_name.")
    for previous in recorded:
        candidate = expected
        if "dataset_manifest_sha256" not in previous:
            candidate = {k: v for k, v in expected.items() if k != "dataset_manifest_sha256"}
        changed = _differences(previous, candidate)
        if changed:
            raise ValueError("Training protocol changed: " + ", ".join(changed) +
                             ". Restore the original settings or use a new case_name.")
    return expected


def read_checkpoint(path):
    """An epoch number or CSV alone is not evidence of saved model weights."""
    import torch
    path = Path(path)
    try:
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        epoch = checkpoint["epoch"]
        state = checkpoint["model_state_dict"]
        if (not isinstance(epoch, int) or isinstance(epoch, bool) or epoch < 1
                or not isinstance(state, Mapping) or not state
                or not any(isinstance(value, torch.Tensor) for value in state.values())):
            raise ValueError("Invalid epoch or model state")
    except Exception as error:
        raise ValueError(f"Checkpoint is unreadable or incomplete: {path}. "
                         "The file was preserved; restore a valid checkpoint before continuing.") from error
    return checkpoint


def _log_has_rows(path):
    if not path.is_file():
        return False
    with path.open(encoding="utf-8", newline="") as handle:
        return any(any(value not in (None, "") for value in row.values())
                   for row in csv.DictReader(handle))


def ensure_fresh_outputs(config, directory):
    directory = Path(directory)
    checkpoint = config["checkpoint"]
    if (any((directory / checkpoint[key]).exists() for key in ("best_name", "last_name"))
            or _log_has_rows(directory / config["logging"]["log_name"])):
        raise FileExistsError(f"Saved training outputs exist: {directory}. "
                              "Resume them or use a new case_name.")


def require_recovery_state(checkpoint, config, path):
    missing = []
    if "optimizer_state_dict" not in checkpoint:
        missing.append("optimizer")
    if config["train"].get("scheduler", "none").lower() != "none" and "scheduler_state_dict" not in checkpoint:
        missing.append("scheduler")
    if not checkpoint.get("rng_state"):
        missing.append("random generators")
    loaders = checkpoint.get("extra_state", {}).get("loader_rng", {})
    if not all(key in loaders for key in ("train", "val")):
        missing.append("data loader generators")
    if config["train"].get("enable_amp", False) and not checkpoint.get("scaler_state_dict"):
        missing.append("AMP scaler")
    if missing:
        raise ValueError(f"Cannot fully resume {path}: missing " + ", ".join(missing) +
                         ". Preserve this checkpoint for inference; use a new case_name for fresh training.")


def resolve_model_run_action(config, model_name, auto_resume):
    """Read-only planning; callers hold the experiment/model lock."""
    project = config["project"]
    directory = Path(project["result_dir"]) / project["case_name"] / model_name
    ckpt = config["checkpoint"]
    explicit = bool(ckpt.get("resume", False))
    if explicit and not ckpt.get("resume_path"):
        raise ValueError("checkpoint.resume requires an explicit resume_path")
    last = directory / ckpt["last_name"]
    best = directory / ckpt["best_name"]
    selected = Path(ckpt["resume_path"]) if explicit else last if last.exists() else best
    has_weights = last.exists() or best.exists()
    validate_run_protocol(config, model_name, directory)
    if not explicit and not has_weights:
        if _log_has_rows(directory / config["logging"]["log_name"]):
            raise FileNotFoundError(f"Training log has recorded epochs but checkpoint weights are missing: {directory}. "
                                    "Restore the original checkpoints or use a new case_name; "
                                    "CSV history alone cannot be resumed or marked complete.")
        if auto_resume and not ckpt.get("save_optimizer", True):
            raise ValueError("Auto-resume requires checkpoint.save_optimizer=true to preserve training state")
        ensure_fresh_outputs(config, directory)
        return "fresh", None
    if not auto_resume and not explicit:
        raise FileExistsError(f"Saved training outputs exist: {directory}; use --auto-resume or a new case_name.")
    saved = read_checkpoint(selected)
    validate_run_protocol(config, model_name, selected.parent, saved, required=True)
    if not explicit and saved["epoch"] >= int(config["train"]["num_epochs"]):
        if not best.is_file():
            raise FileNotFoundError(f"Completed checkpoint exists but best weights are missing: {best}")
        best_saved = read_checkpoint(best) if selected != best else saved
        validate_run_protocol(config, model_name, directory, best_saved, required=True)
        return "skip", None
    require_recovery_state(saved, config, selected)
    if not explicit and selected == best:
        warnings.warn(f"Last checkpoint is missing; resuming from best checkpoint at epoch {saved['epoch']}. "
                      "Progress after that epoch will be replayed.")
    return "resume", selected
