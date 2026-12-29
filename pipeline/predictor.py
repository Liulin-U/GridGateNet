import json
from pathlib import Path
from typing import Dict, List, Optional, Union

import numpy as np
import torch
from PIL import Image
from torchvision.transforms.functional import to_tensor

from pipeline.sliding_window import predict_sliding, blending_weights, window_starts
from pipeline.mask_io import MaskResolver, load_binary_mask, save_binary_mask, collect_image_paths
from pipeline.run_state import RunLock
from pipeline.transforms import get_val_transforms
from pipeline.visualizer import Visualizer


class Predictor:
    """单张图像或文件夹推理，保存 mask 与叠加图。"""

    def __init__(
        self,
        model: torch.nn.Module,
        device: torch.device,
        image_size: int,
        in_channels: int = 3,
        threshold: float = 0.5,
        image_exts: Optional[List[str]] = None,
        mode: str = "sliding",
        overlap: Optional[int] = None,
        batch_size: int = 1,
        blending: str = "hann",
        allow_beam_resize: bool = False,
        preview_max_size: int = 2048,
    ):
        self.model = model
        self.device = device
        self.image_size = image_size
        self.in_channels = in_channels
        self.threshold = threshold
        self.mode = mode
        self.overlap = image_size // 2 if overlap is None else overlap
        self.batch_size = batch_size
        self.blending = blending
        self.allow_beam_resize = allow_beam_resize
        self.preview_max_size = preview_max_size
        self.last_prediction_info = {}
        if mode not in ("sliding", "resize") or not 0 <= threshold <= 1:
            raise ValueError("mode must be sliding/resize and threshold must be in [0, 1]")
        if in_channels not in (1, 3) or batch_size < 1 or preview_max_size < 1:
            raise ValueError("Require 1/3 input channels and positive batch/preview sizes")
        window_starts(image_size, image_size, self.overlap)
        blending_weights(image_size, blending)
        self.transform = get_val_transforms(image_size, in_channels, 127)
        self.image_exts = image_exts or [".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"]
        self.model.to(device)
        self.model.eval()

    def _collect_image_paths(self, input_path: Union[str, Path]) -> List[Path]:
        return collect_image_paths(input_path, self.image_exts)

    def _preprocess(self, image: Image.Image) -> torch.Tensor:
        # Exactly the same PIL resize -> tensor -> normalization as validation.
        return self.transform(image, Image.new("L", image.size))["image"].unsqueeze(0)

    def _predict_probabilities(self, image_tensor: torch.Tensor) -> torch.Tensor:
        with torch.inference_mode():
            logits = self.model(image_tensor.to(self.device))
            if (not isinstance(logits, torch.Tensor) or logits.ndim != 4
                    or logits.shape[0] != image_tensor.shape[0] or logits.shape[1] != 1
                    or logits.shape[-2:] != image_tensor.shape[-2:]):
                raise ValueError("Model must return binary segmentation logits with shape N,1,H,W")
            if not torch.isfinite(logits).all():
                raise FloatingPointError("Non-finite inference logits")
            return logits.float().sigmoid().cpu()

    def _predict_tensor(self, image_tensor: torch.Tensor) -> torch.Tensor:
        return self._predict_probabilities(image_tensor) >= self.threshold

    def predict_probabilities(self, image_path: Union[str, Path]) -> torch.Tensor:
        """Return native-resolution CPU float32 probabilities [1,1,H,W]."""
        with Image.open(image_path) as original:
            image = original.convert("L" if self.in_channels == 1 else "RGB")
        if self.mode == "sliding":
            result, info = predict_sliding(
                image, lambda crop: self._preprocess(crop)[0], self._predict_probabilities,
                self.image_size, self.overlap, self.batch_size, self.blending)
        else:
            result = self._predict_probabilities(self._preprocess(image))
            if result.shape[-2:] != (image.height, image.width):
                result = torch.nn.functional.interpolate(result, size=(image.height, image.width),
                                                         mode="bilinear", align_corners=False)
            info = {"mode": "resize", "original_size_wh": list(image.size),
                    "network_size": self.image_size, "window_count": 1,
                    "threshold_order": "resize probabilities before threshold"}
        self.last_prediction_info = info
        return result

    @staticmethod
    def _resolve_beam_mask_path(
        image_path: Path,
        beam_mask_path: Optional[Union[str, Path]],
    ) -> Optional[Path]:
        if beam_mask_path is None:
            return None

        return MaskResolver(beam_mask_path, "beam").resolve(image_path)

    @staticmethod
    def _load_beam_mask(
        beam_path: Path,
        height: int,
        width: int,
        allow_resize: bool = False,
    ) -> torch.Tensor:
        array = load_binary_mask(beam_path, (width, height), allow_resize=allow_resize)
        return torch.from_numpy(array)[None, None]

    def predict_image(
        self,
        image_path: Union[str, Path],
        beam_mask_path: Optional[Union[str, Path]] = None,
        include_image: bool = True,
        return_probabilities: bool = False,
    ) -> Dict[str, torch.Tensor]:
        image_path = Path(image_path)
        probability = self.predict_probabilities(image_path)
        raw_mask = probability >= self.threshold
        pred_mask = raw_mask
        resolved_beam = self._resolve_beam_mask_path(image_path, beam_mask_path)
        beam_mask = None
        if resolved_beam is not None:
            beam_mask = self._load_beam_mask(
                resolved_beam,
                height=raw_mask.shape[-2],
                width=raw_mask.shape[-1],
                allow_resize=self.allow_beam_resize,
            )
            pred_mask = raw_mask & beam_mask.bool()

        result = {
            "pred_mask": pred_mask,
            "raw_mask": raw_mask,
        }
        if include_image:
            with Image.open(image_path) as image:
                result["image"] = to_tensor(image.convert("RGB"))
        if beam_mask is not None:
            result["beam_mask"] = beam_mask
        if return_probabilities:
            result["probabilities"] = probability
        return result

    def predict_and_save(
        self,
        input_path: Union[str, Path],
        save_dir: Union[str, Path],
        save_mask: bool = True,
        save_comparison: bool = True,
        save_overlay: bool = True,
        gt_mask_path: Optional[Union[str, Path]] = None,
        beam_mask_path: Optional[Union[str, Path]] = None,
        save_raw: bool = True,
        save_probabilities: bool = False,
        run_metadata: Optional[dict] = None,
    ) -> List[Path]:
        save_dir = Path(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)
        image_paths = self._collect_image_paths(input_path)
        with RunLock(save_dir / ".prediction.lock"):
            if any(p.name != ".prediction.lock" for p in save_dir.iterdir()):
                raise FileExistsError(f"Use a new output directory to preserve previous results: {save_dir}")
            return self._save_predictions(image_paths, save_dir, save_mask, save_comparison,
                                          save_overlay, gt_mask_path, beam_mask_path, save_raw,
                                          save_probabilities, run_metadata)

    def _save_predictions(self, image_paths, save_dir, save_mask, save_comparison,
                          save_overlay, gt_mask_path, beam_mask_path, save_raw,
                          save_probabilities, run_metadata):
        gt_resolver = MaskResolver(gt_mask_path) if gt_mask_path else None
        beam_resolver = MaskResolver(beam_mask_path, "beam") if beam_mask_path else None
        if len(image_paths) > 1 and gt_resolver and gt_resolver.path.is_file():
            raise ValueError("Multiple input images require a GT directory")
        plans = []
        filenames = set()
        for image_path in image_paths:
            with Image.open(image_path) as source:
                size = source.size
            beam_path = beam_resolver.resolve(image_path) if beam_resolver else None
            beam_original_size = None
            if beam_path:
                with Image.open(beam_path) as source:
                    beam_original_size = source.size
                load_binary_mask(beam_path, size, allow_resize=self.allow_beam_resize)
            if gt_resolver:
                load_binary_mask(gt_resolver.resolve(image_path), size)
            suffixes = ["mask"] if save_mask else []
            if save_mask and beam_path:
                suffixes += ["masked_mask", "beam_used"] + (["raw_mask"] if save_raw else [])
            if save_overlay:
                suffixes += ["overlay"] + (["raw_overlay"] if beam_path and save_raw else [])
            if save_comparison and gt_resolver:
                suffixes += ["compare"]
            for suffix in suffixes:
                name = f"{image_path.stem}_{suffix}.png".casefold()
                if name in filenames:
                    raise ValueError(f"Output filename collision: {name}")
                filenames.add(name)
            plans.append((image_path, beam_path, beam_original_size))
        visualizer = Visualizer(save_dir) if save_overlay or save_comparison else None
        saved_paths = []
        records = []
        for image_path, beam_path, beam_original_size in plans:
            result = self.predict_image(image_path, beam_mask_path=beam_path,
                                        include_image=False, return_probabilities=save_probabilities)
            stem = image_path.stem
            has_beam = "beam_mask" in result
            records.append(dict(image=str(image_path.resolve()), beam=str(beam_path) if beam_path else None,
                                beam_original_size_wh=beam_original_size,
                                beam_was_resized=beam_original_size is not None and list(beam_original_size) != self.last_prediction_info["original_size_wh"],
                                **self.last_prediction_info))
            if save_mask:
                outputs = {"mask": "pred_mask"}
                if has_beam:
                    outputs.update(masked_mask="pred_mask", beam_used="beam_mask")
                    if save_raw:
                        outputs["raw_mask"] = "raw_mask"
                for suffix, key in outputs.items():
                    path = save_dir / f"{stem}_{suffix}.png"
                    save_binary_mask(result[key], path)
                    saved_paths.append(path)
            if save_probabilities:
                path = save_dir / f"{stem}_probabilities.npy"
                np.save(path, result["probabilities"][0, 0].numpy(), allow_pickle=False)
                saved_paths.append(path)
            if not (save_overlay or (save_comparison and gt_resolver)):
                continue
            with Image.open(image_path) as source:
                preview = source.convert("RGB")
            original_size = preview.size
            preview.thumbnail((self.preview_max_size, self.preview_max_size), Image.Resampling.BILINEAR)
            image_tensor = to_tensor(preview)

            def preview_mask(mask):
                array = mask[0, 0].numpy() if isinstance(mask, torch.Tensor) else mask
                reduced = Image.fromarray(array.astype(np.uint8) * 255).resize(preview.size, Image.Resampling.NEAREST)
                return to_tensor(reduced)[None]

            pred = preview_mask(result["pred_mask"])
            if save_overlay:
                path = save_dir / f"{stem}_overlay.png"
                visualizer.save_overlay(image_tensor, pred, path)
                saved_paths.append(path)
                if has_beam and save_raw:
                    path = save_dir / f"{stem}_raw_overlay.png"
                    visualizer.save_overlay(image_tensor, preview_mask(result["raw_mask"]), path)
                    saved_paths.append(path)
            if save_comparison and gt_resolver:
                gt = preview_mask(load_binary_mask(gt_resolver.resolve(image_path), original_size))
                path = save_dir / f"{stem}_compare.png"
                visualizer.save_comparison(image_tensor, gt, pred, path, title=stem)
                saved_paths.append(path)
        metadata = dict(run_metadata or {})
        metadata.update(status="completed", threshold=self.threshold,
                        beam_mask_resize_allowed=self.allow_beam_resize,
                        preview_max_size=self.preview_max_size, images=records)
        (save_dir / "prediction_run.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False,
                                                                 allow_nan=False), encoding="utf-8")
        return saved_paths
