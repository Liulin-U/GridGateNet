from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple, Union

import torch
from PIL import Image
from torch.utils.data import Dataset


class CrackSegmentationDataset(Dataset):
    """读取 origin 图像与 mask 标签，保证一一对应并返回 tensor。"""

    def __init__(
        self,
        root_dir: Union[str, Path],
        split: str,
        image_folder: str = "origin",
        mask_folder: str = "mask",
        image_exts: Optional[List[str]] = None,
        transform: Optional[Callable] = None,
    ):
        self.root_dir = Path(root_dir)
        self.split = split
        self.image_dir = self.root_dir / split / image_folder
        self.mask_dir = self.root_dir / split / mask_folder
        self.image_exts = image_exts or [".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"]
        self.transform = transform

        if not self.image_dir.exists():
            raise FileNotFoundError(f"Image directory not found: {self.image_dir}")
        if not self.mask_dir.exists():
            raise FileNotFoundError(f"Mask directory not found: {self.mask_dir}")

        self.samples = self._build_samples()
        if len(self.samples) == 0:
            raise RuntimeError(f"No valid image-mask pairs found in {self.image_dir}")

    def _build_samples(self) -> List[Tuple[Path, Path]]:
        image_files = []
        for ext in self.image_exts:
            image_files.extend(self.image_dir.glob(f"*{ext}"))
            image_files.extend(self.image_dir.glob(f"*{ext.upper()}"))

        image_files = sorted(set(image_files))
        samples = []

        for image_path in image_files:
            mask_path = self._find_mask_path(image_path.stem)
            if mask_path is None:
                raise FileNotFoundError(
                    f"Mask not found for image: {image_path.name} in {self.mask_dir}"
                )
            samples.append((image_path, mask_path))

        return samples

    def _find_mask_path(self, stem: str) -> Optional[Path]:
        for ext in self.image_exts:
            candidate = self.mask_dir / f"{stem}{ext}"
            if candidate.exists():
                return candidate
            candidate = self.mask_dir / f"{stem}{ext.upper()}"
            if candidate.exists():
                return candidate
        return None

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> Dict[str, torch.Tensor]:
        image_path, mask_path = self.samples[index]

        image = Image.open(image_path).convert("RGB")
        mask = Image.open(mask_path)

        if self.transform is not None:
            output = self.transform(image, mask)
            if isinstance(output, dict):
                image_tensor = output["image"]
                mask_tensor = output["mask"]
            else:
                image_tensor, mask_tensor = output
        else:
            from torchvision.transforms.functional import to_tensor

            image_tensor = to_tensor(image)
            mask_tensor = to_tensor(mask.convert("L"))
            mask_tensor = (mask_tensor > 0.5).float()

        return {
            "image": image_tensor,
            "mask": mask_tensor,
            "image_path": str(image_path),
            "mask_path": str(mask_path),
        }
