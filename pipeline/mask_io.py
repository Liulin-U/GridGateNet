"""Explicit image/mask pairing and native-resolution binary mask loading."""
import hashlib
from pathlib import Path
import re

import numpy as np
from PIL import Image

MASK_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def collect_image_paths(input_path, image_exts=None):
    input_path = Path(input_path)
    extensions = {ext.lower() for ext in image_exts} if image_exts else MASK_EXTENSIONS
    if input_path.is_file():
        if input_path.suffix.lower() not in extensions:
            raise ValueError(f"Unsupported input image: {input_path}")
        paths = [input_path]
    elif input_path.is_dir():
        paths = sorted(path for path in input_path.iterdir() if path.is_file() and path.suffix.lower() in extensions)
    else:
        raise FileNotFoundError(input_path)
    if not paths:
        raise ValueError(f"No input images: {input_path}")
    stems = [path.stem.casefold() for path in paths]
    if len(set(stems)) != len(stems):
        raise ValueError("Input images have duplicate stems; output/GT pairing would be ambiguous")
    return paths


class MaskResolver:
    def __init__(self, path, kind="gt"):
        self.path = Path(path)
        self.kind = kind
        self.index = {}
        if not self.path.exists():
            raise FileNotFoundError(self.path)
        if self.path.is_dir():
            for candidate in self.path.iterdir():
                if candidate.is_file() and candidate.suffix.lower() in MASK_EXTENSIONS:
                    self.index.setdefault(candidate.stem.casefold(), []).append(candidate)

    def resolve(self, image_path):
        if self.path.is_file():
            return self.path
        stem = Path(image_path).stem
        stems = [stem]
        if self.kind == "beam":
            stems = [stem + "_beam_mask", stem]
            tile = re.search(r"(?<!\d)(1\d{3})(?!\d)", stem)
            if tile:
                stems.extend([tile[1] + "_beam_mask", tile[1]])
        for candidate_stem in dict.fromkeys(stems):
            matches = self.index.get(candidate_stem.casefold(), [])
            if len(matches) > 1:
                raise ValueError(f"Ambiguous {self.kind} mask for {image_path}: {matches}")
            if matches:
                return matches[0]
        raise FileNotFoundError(f"Missing {self.kind} mask for {image_path} in {self.path}")


def load_binary_mask(path, size_wh, threshold=127, allow_resize=False):
    if not 0 <= threshold <= 255:
        raise ValueError("Mask threshold must be in [0, 255]")
    with Image.open(path) as source:
        mask = source.convert("L")
    if mask.size != tuple(size_wh):
        if not allow_resize:
            raise ValueError(f"Mask size {mask.size} differs from image {tuple(size_wh)}: {path}")
        mask = mask.resize(tuple(size_wh), Image.Resampling.NEAREST)
    return np.asarray(mask) > threshold


def save_binary_mask(mask, path):
    if hasattr(mask, "detach"):
        mask = mask.detach().cpu().numpy()
    mask = np.asarray(mask)
    if mask.ndim == 4 and mask.shape[:2] == (1, 1):
        mask = mask[0, 0]
    if mask.ndim != 2:
        raise ValueError("Binary mask must have shape H,W or 1,1,H,W")
    array = (mask > 0).astype(np.uint8)
    array *= 255
    Image.fromarray(array).save(path)


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()
