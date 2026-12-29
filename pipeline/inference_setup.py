"""Shared, bounded-memory inference setup for visual and paired evaluation."""
import copy
from pathlib import Path

import torch

from models.model_wrapper import build_model
from pipeline.mask_io import sha256_file
from pipeline.predictor import Predictor
from pipeline.utils import get_device, get_experiment_dir


def add_inference_arguments(parser):
    parser.add_argument("--mode", choices=("sliding", "resize"))
    parser.add_argument("--overlap", type=int, help="Window overlap in pixels")
    parser.add_argument("--batch-size", type=int, help="Inference windows per batch")
    parser.add_argument("--blending", choices=("hann", "uniform"))
    parser.add_argument("--device", help="cpu, cuda, or cuda:N")
    parser.add_argument("--save-probabilities", action="store_true")


def predictor_options(config, args):
    data, inference = config["data"], config.get("inference", {})
    defaults = dict(mode="sliding", overlap=data["image_size"] // 2,
                    batch_size=1, blending="hann")
    options = {key: getattr(args, key, None) if getattr(args, key, None) is not None
               else inference.get(key, default) for key, default in defaults.items()}
    options.update(image_size=data["image_size"], in_channels=data["in_channels"],
                   threshold=inference.get("threshold", 0.5), image_exts=data.get("image_exts"))
    return options


def checkpoint_for(config, model_name, override=None):
    return Path(override) if override else get_experiment_dir(config, model_name) / config["inference"]["checkpoint_name"]


def load_predictor(config, model_name, checkpoint_path, options, device=None):
    if config["data"]["out_channels"] != 1:
        raise ValueError("This inference/evaluation entry supports binary segmentation only")
    if model_name.startswith("SMP_") and config.get("smp", {}).get("activation") is not None:
        raise ValueError("SMP activation must be null: inference expects logits before sigmoid")
    checkpoint_path = Path(checkpoint_path)
    checkpoint_hash = sha256_file(checkpoint_path)
    # Never load optimizer tensors onto the GPU just to perform inference.
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if sha256_file(checkpoint_path) != checkpoint_hash:
        raise RuntimeError("Checkpoint changed while loading; use a stable checkpoint copy for evaluation")
    if not isinstance(checkpoint, dict) or "model_state_dict" not in checkpoint:
        raise ValueError(f"Expected project checkpoint with model_state_dict: {checkpoint_path}")
    smp_config = copy.deepcopy(config.get("smp", {}))
    smp_config["encoder_weights"] = None  # all weights come from the checkpoint; no download
    model = build_model(model_name, config["data"]["in_channels"], 1, smp_config=smp_config)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    metadata = dict(model=model_name, checkpoint=str(checkpoint_path.resolve()),
                    checkpoint_sha256=checkpoint_hash, checkpoint_epoch=checkpoint.get("epoch"),
                    checkpoint_protocol=checkpoint.get("extra_state", {}).get("training_protocol"),
                    torch_version=str(torch.__version__), requested_device=str(device or config["inference"].get("device")))
    del checkpoint
    predictor = Predictor(model, get_device(device or config["inference"].get("device")), **options)
    metadata["actual_device"] = str(predictor.device)
    manifest = Path(config["data"].get("root_dir", "")) / "split_manifest.csv"
    metadata["dataset_manifest_sha256"] = sha256_file(manifest) if manifest.is_file() else None
    return predictor, metadata
