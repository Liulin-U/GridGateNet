import random
from typing import Dict, Tuple

import numpy as np
import torch
import torchvision.transforms.functional as TF
from PIL import Image


IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def _to_pil(image) -> Image.Image:
    if isinstance(image, Image.Image):
        return image
    if isinstance(image, np.ndarray):
        if image.ndim == 2:
            return Image.fromarray(image.astype(np.uint8), mode="L")
        return Image.fromarray(image.astype(np.uint8))
    raise TypeError(f"Unsupported image type: {type(image)}")


class Compose:
    def __init__(self, transforms):
        self.transforms = transforms

    def __call__(self, image: Image.Image, mask: Image.Image):
        for transform in self.transforms:
            output = transform(image, mask)
            if isinstance(output, dict):
                return output
            image, mask = output
        return image, mask


class Resize:
    def __init__(self, size: int):
        self.size = size

    def __call__(self, image: Image.Image, mask: Image.Image) -> Tuple[Image.Image, Image.Image]:
        image = TF.resize(image, [self.size, self.size], interpolation=TF.InterpolationMode.BILINEAR)
        mask = TF.resize(mask, [self.size, self.size], interpolation=TF.InterpolationMode.NEAREST)
        return image, mask


class RandomHorizontalFlip:
    def __init__(self, p: float = 0.5):
        self.p = p

    def __call__(self, image: Image.Image, mask: Image.Image) -> Tuple[Image.Image, Image.Image]:
        if random.random() < self.p:
            image = TF.hflip(image)
            mask = TF.hflip(mask)
        return image, mask


class RandomVerticalFlip:
    def __init__(self, p: float = 0.5):
        self.p = p

    def __call__(self, image: Image.Image, mask: Image.Image) -> Tuple[Image.Image, Image.Image]:
        if random.random() < self.p:
            image = TF.vflip(image)
            mask = TF.vflip(mask)
        return image, mask


class RandomRotation:
    def __init__(self, degrees: float = 15.0, p: float = 0.5):
        self.degrees = degrees
        self.p = p

    def __call__(self, image: Image.Image, mask: Image.Image) -> Tuple[Image.Image, Image.Image]:
        if random.random() < self.p:
            angle = random.uniform(-self.degrees, self.degrees)
            image = TF.rotate(image, angle, interpolation=TF.InterpolationMode.BILINEAR)
            mask = TF.rotate(mask, angle, interpolation=TF.InterpolationMode.NEAREST)
        return image, mask


class Normalize:
    def __init__(self, in_channels: int = 3):
        self.in_channels = in_channels

    def __call__(self, image: Image.Image, mask: Image.Image) -> Tuple[Image.Image, Image.Image]:
        return image, mask


class ToTensor:
    def __init__(self, in_channels: int = 3, mask_threshold: int = 127):
        self.in_channels = in_channels
        self.mask_threshold = mask_threshold

    def __call__(self, image: Image.Image, mask: Image.Image) -> Dict[str, torch.Tensor]:
        if self.in_channels == 1:
            image = image.convert("L")
        else:
            image = image.convert("RGB")

        image_tensor = TF.to_tensor(image)
        if self.in_channels == 1:
            image_tensor = image_tensor[:1]

        if self.in_channels == 3:
            image_tensor = TF.normalize(image_tensor, IMAGENET_MEAN, IMAGENET_STD)

        mask_array = np.array(mask.convert("L"), dtype=np.float32)
        mask_tensor = torch.from_numpy(mask_array / 255.0)
        mask_tensor = (mask_tensor > (self.mask_threshold / 255.0)).float().unsqueeze(0)

        return {"image": image_tensor, "mask": mask_tensor}


class ValToTensor(ToTensor):
    pass


def get_train_transforms(image_size: int, in_channels: int = 3, mask_threshold: int = 127) -> Compose:
    return Compose(
        [
            Resize(image_size),
            RandomHorizontalFlip(),
            RandomVerticalFlip(),
            RandomRotation(),
            Normalize(in_channels=in_channels),
            ToTensor(in_channels=in_channels, mask_threshold=mask_threshold),
        ]
    )


def get_val_transforms(image_size: int, in_channels: int = 3, mask_threshold: int = 127) -> Compose:
    return Compose(
        [
            Resize(image_size),
            Normalize(in_channels=in_channels),
            ValToTensor(in_channels=in_channels, mask_threshold=mask_threshold),
        ]
    )
