import os

os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")

import argparse
from datetime import datetime
from pathlib import Path

from pipeline.inference_setup import add_inference_arguments, checkpoint_for, load_predictor, predictor_options
from pipeline.mask_io import sha256_file
from pipeline.utils import get_experiment_dir, load_config, set_seed


def main():
    parser = argparse.ArgumentParser(description="Run inference on image(s)")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/GridGateNet.yaml",
        help="Path to config yaml",
    )
    parser.add_argument(
        "--input",
        type=str,
        required=True,
        help="Path to a single image or image folder",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Model name. Default: single_model_name in config",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help="Checkpoint path. Default: experiment best checkpoint",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Output directory. Default: experiment inference folder",
    )
    parser.add_argument(
        "--gt-mask-dir",
        type=str,
        default=None,
        help="Optional ground truth mask directory for comparison",
    )
    parser.add_argument(
        "--beam-mask",
        type=str,
        default=None,
        help="Beam mask file or directory for hard-mask constraint (crack ∩ beam)",
    )
    parser.add_argument(
        "--save-raw",
        action="store_true",
        default=True,
        help="When --beam-mask is set, also save unconstrained raw masks (default: True)",
    )
    parser.add_argument(
        "--no-save-raw",
        action="store_true",
        help="Do not save unconstrained raw masks when using --beam-mask",
    )
    add_inference_arguments(parser)
    parser.add_argument("--preview-max-size", type=int, default=2048)
    parser.add_argument("--no-preview", action="store_true")
    parser.add_argument("--allow-beam-resize", action="store_true",
                        help="Explicit nearest resize for qualitative inference only; never paired evaluation")
    args = parser.parse_args()

    config = load_config(args.config)
    set_seed(config["project"]["seed"])
    infer_cfg = config["inference"]

    model_name = args.model or config["experiment"]["single_model_name"]
    exp_dir = get_experiment_dir(config, model_name)

    checkpoint_path = checkpoint_for(config, model_name, args.checkpoint)
    output_dir = Path(args.output) if args.output else exp_dir / infer_cfg["save_folder"] / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    options = predictor_options(config, args)
    options.update(allow_beam_resize=args.allow_beam_resize, preview_max_size=args.preview_max_size)
    predictor, metadata = load_predictor(config, model_name, checkpoint_path, options, args.device)
    metadata.update(config=str(Path(args.config).resolve()), config_sha256=sha256_file(args.config))
    print(f"Loaded model '{model_name}' from {checkpoint_path}")

    save_raw = False if args.no_save_raw else args.save_raw

    if infer_cfg.get("save_result", True):
        saved_paths = predictor.predict_and_save(
            input_path=args.input,
            save_dir=output_dir,
            save_mask=infer_cfg.get("save_mask", True),
            save_comparison=infer_cfg.get("save_comparison", True) and not args.no_preview,
            save_overlay=not args.no_preview,
            gt_mask_path=args.gt_mask_dir,
            beam_mask_path=args.beam_mask,
            save_raw=save_raw,
            save_probabilities=args.save_probabilities,
            run_metadata=metadata,
        )
        print(f"Saved {len(saved_paths)} files to {output_dir}")
        if args.beam_mask:
            print(f"Hard-mask applied with beam mask: {args.beam_mask}")
    else:
        image_paths = predictor._collect_image_paths(args.input)
        for image_path in image_paths:
            result = predictor.predict_image(image_path, beam_mask_path=args.beam_mask, include_image=False)
            print(f"{image_path.name}: pred_mask shape={tuple(result['pred_mask'].shape)}")


if __name__ == "__main__":
    main()
