"""Paired crack segmentation evaluation before/after the geometric beam constraint."""
import os
os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")

import argparse
from datetime import datetime
from pathlib import Path

from pipeline.inference_setup import add_inference_arguments, checkpoint_for, load_predictor, predictor_options
from pipeline.mask_io import sha256_file, collect_image_paths
from pipeline.paired_evaluation import evaluate_pairs, preflight_pairs, write_json
from pipeline.utils import get_model_names, load_config, set_seed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/GridGateNet.yaml")
    parser.add_argument("--model", help="One model; omit to evaluate the configured queue")
    parser.add_argument("--checkpoint", help="Only valid with --model")
    parser.add_argument("--split", choices=("train", "val", "test"), default="test")
    parser.add_argument("--input", help="External image file/folder; requires explicit --gt-mask-dir AND --beam-mask")
    parser.add_argument("--gt-mask-dir", help="GT file (single image only) or exact-stem directory")
    parser.add_argument("--beam-mask", help="Beam file (single image only) or directory")
    parser.add_argument("--output", help="New output directory; existing directories are rejected")
    parser.add_argument("--save-masks", action="store_true")
    add_inference_arguments(parser)
    args = parser.parse_args()
    if args.checkpoint and not args.model:
        parser.error("--checkpoint requires --model")
    if args.input and not (args.gt_mask_dir and args.beam_mask):
        parser.error("External images require both explicit ground truth and beam mask paths")
    config = load_config(args.config)
    data = config["data"]
    split_root = Path(data["root_dir"]) / data[f"{args.split}_split"]
    image_path = args.input or split_root / data["image_folder"]
    gt_path = args.gt_mask_dir or split_root / data["mask_folder"]
    beam_path = args.beam_mask or split_root / "beam_masks"
    # Collect/pair/validate the entire collection before loading models or writing outputs.
    pairs = preflight_pairs(collect_image_paths(image_path, data.get("image_exts")), gt_path, beam_path, data.get("mask_threshold", 127))
    names = [args.model] if args.model else get_model_names(config)
    if not names or len(set(names)) != len(names):
        raise ValueError("Model queue must be nonempty and unique")
    checkpoints = {name: checkpoint_for(config, name, args.checkpoint) for name in names}
    for path in checkpoints.values():
        if not path.is_file():
            raise FileNotFoundError(f"Complete training / provide a checkpoint first: {path}")
    output = Path(args.output) if args.output else Path(config["project"]["result_dir"]) / config["project"]["case_name"] / "paired" / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    output.mkdir(parents=True, exist_ok=False)
    options = predictor_options(config, args)
    report = dict(status="running", config=str(Path(args.config).resolve()), config_sha256=sha256_file(args.config),
                  cohort="external" if args.input else args.split, inference=options, models={})
    write_json(output / "comparison.json", report)
    try:
        for name in names:
            set_seed(config["project"].get("seed", 42))
            predictor, metadata = load_predictor(config, name, checkpoints[name], options, args.device)
            metadata.update(config_sha256=report["config_sha256"], cohort=report["cohort"])
            result = evaluate_pairs(predictor, pairs, output / name, metadata, data.get("mask_threshold", 127),
                                    args.save_masks, args.save_probabilities)
            report["models"][name] = {key: result[key] for key in ("raw", "constrained", "delta_constrained_minus_raw", "constraint_effect")}
            del predictor
        report["status"] = "completed"
    except BaseException as error:
        report.update(status="failed", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        write_json(output / "comparison.json", report)
    print(f"Paired evaluation saved: {output}")


if __name__ == "__main__":
    main()
