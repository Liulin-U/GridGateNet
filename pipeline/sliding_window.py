"""Native-resolution sliding windows; only window batches go to the GPU."""
from itertools import islice, product

import numpy as np
from PIL import Image
import torch


def window_starts(length, size, overlap):
    if size < 1 or length < 1 or not 0 <= overlap < size:
        raise ValueError("Require positive image/window size and 0 <= overlap < window size")
    if length <= size:
        return [0]
    starts = list(range(0, length - size + 1, size - overlap))
    if starts[-1] != length - size:
        starts.append(length - size)
    return starts


def blending_weights(size, blending):
    if blending == "uniform":
        return np.ones((size, size), dtype=np.float32)
    if blending != "hann":
        raise ValueError("blending must be 'hann' or 'uniform'")
    # Nonzero floor protects outer image boundaries, including one-pixel images.
    vector = np.hanning(size).astype(np.float32) if size > 1 else np.ones(1, dtype=np.float32)
    return np.maximum(np.outer(vector, vector), np.float32(1e-3))


def predict_sliding(image, preprocess, predict_batch, size, overlap, batch_size, blending):
    if batch_size < 1:
        raise ValueError("inference batch_size must be positive")
    width, height = image.size
    xs, ys = window_starts(width, size, overlap), window_starts(height, size, overlap)
    weight = blending_weights(size, blending)
    accumulated = np.zeros((height, width), dtype=np.float32)
    normalization = np.zeros((height, width), dtype=np.float32)
    positions = product(ys, xs)
    while True:
        chunk = list(islice(positions, batch_size))
        if not chunk:
            break
        tensors = []
        for y, x in chunk:
            crop = image.crop((x, y, min(x + size, width), min(y + size, height)))
            if crop.size != (size, size):
                array = np.asarray(crop)
                padding = [(0, size - crop.height), (0, size - crop.width)]
                if array.ndim == 3:
                    padding.append((0, 0))
                crop = Image.fromarray(np.pad(array, padding, mode="edge"))
            tensors.append(preprocess(crop))
        probabilities = predict_batch(torch.stack(tensors)).numpy()
        if probabilities.shape != (len(chunk), 1, size, size):
            raise ValueError(f"Expected binary window probabilities N,1,{size},{size}; got {probabilities.shape}")
        for index, (y, x) in enumerate(chunk):
            h, w = min(size, height - y), min(size, width - x)
            accumulated[y:y+h, x:x+w] += probabilities[index, 0, :h, :w] * weight[:h, :w]
            normalization[y:y+h, x:x+w] += weight[:h, :w]
    if not np.all(normalization > 0):
        raise RuntimeError("Sliding window coverage contains holes")
    np.divide(accumulated, normalization, out=accumulated)
    return torch.from_numpy(accumulated)[None, None], {
        "mode": "sliding", "original_size_wh": [width, height], "window_size": size,
        "overlap": overlap, "stride": size - overlap, "blending": blending,
        "window_count": len(xs) * len(ys), "batch_size": batch_size,
        "small_image_padding": "edge, bottom/right only", "accumulation": "CPU float32 weighted probability mean",
    }
