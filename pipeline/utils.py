import os
import random
from pathlib import Path
from typing import Any, Dict, Optional, Union

import numpy as np
import torch
import yaml
import re
from collections import defaultdict


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def ensure_dir(path: Union[str, Path]) -> Path:
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def load_config(config_path: Union[str, Path]) -> Dict[str, Any]:
    config_path = Path(config_path)
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    if config is None:
        raise ValueError(f"Config file is empty: {config_path}")

    return config


def count_parameters(model: torch.nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def get_lr(optimizer: torch.optim.Optimizer) -> float:
    return optimizer.param_groups[0]["lr"]


def get_device(device_name: Optional[str] = None) -> torch.device:
    if device_name is None:
        device_name = "cuda" if torch.cuda.is_available() else "cpu"

    if device_name == "cuda" and not torch.cuda.is_available():
        print("CUDA is not available, falling back to CPU.")
        return torch.device("cpu")

    return torch.device(device_name)


def resolve_path(base_dir: Union[str, Path], relative_path: Union[str, Path]) -> Path:
    relative_path = Path(relative_path)
    if relative_path.is_absolute():
        return relative_path
    return Path(base_dir) / relative_path


def get_experiment_dir(config: Dict[str, Any], model_name: str) -> Path:
    project = config["project"]
    return Path(project["result_dir"]) / project["case_name"] / model_name


def get_model_names(config: Dict[str, Any]) -> list:
    experiment = config["experiment"]
    if experiment.get("run_multiple_models", False):
        return list(experiment["model_names"])
    return [experiment["single_model_name"]]


def validate_camera_groups(config: Dict[str, Any]) -> Dict[str, list]:
    """Check identical camera IDs only; this does not prove spatial independence."""
    data = config["data"]
    groups = defaultdict(set)
    for split in (data["train_split"], data["val_split"], data["test_split"]):
        folder = Path(data["root_dir"]) / split / data["image_folder"]
        if not folder.is_dir():
            raise FileNotFoundError(f"Image directory not found: {folder}")
        for path in folder.iterdir():
            match = re.match(r"^(plane_capture_\d+)_(center|up|down|left|right)_\d+$", path.stem)
            if match:
                groups[match[1]].add(split)
    overlaps = {key: sorted(value) for key, value in groups.items() if len(value) > 1}
    if data.get("require_disjoint_camera_points", False):
        if not groups:
            raise ValueError("No recognized camera IDs; provide an explicit reviewed spatial split manifest")
        if overlaps:
            raise ValueError("Camera points cross dataset splits: " + str(overlaps) +
                             ". Group all views/tiles of each point before formal training. "
                             "Disjoint camera IDs alone do not prove spatial independence.")
    return overlaps
