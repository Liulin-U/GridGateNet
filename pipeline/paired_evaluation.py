"""Compare P>=t and (P>=t)&B against the SAME unmodified crack ground truth."""
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image

from pipeline.mask_io import MaskResolver, load_binary_mask, save_binary_mask, sha256_file


def ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def confusion(prediction, target):
    prediction, target = np.asarray(prediction, dtype=bool), np.asarray(target, dtype=bool)
    if prediction.shape != target.shape:
        raise ValueError("Prediction and ground truth must have identical shape")
    tp = int(np.count_nonzero(prediction & target))
    fp = int(np.count_nonzero(prediction & ~target))
    fn = int(np.count_nonzero(~prediction & target))
    return dict(tp=tp, fp=fp, fn=fn, tn=target.size - tp - fp - fn)


def scores(counts):
    tp, fp, fn = (counts[key] for key in ("tp", "fp", "fn"))
    # Both-empty masks score 1 for image Dice/IoU; undefined P/R remain null.
    return dict(dice=ratio(2 * tp, 2 * tp + fp + fn) if tp + fp + fn else 1.0,
                iou=ratio(tp, tp + fp + fn) if tp + fp + fn else 1.0,
                precision=ratio(tp, tp + fp), recall=ratio(tp, tp + fn))


def paired_record(raw, target, beam):
    raw, target, beam = (np.asarray(mask, dtype=bool) for mask in (raw, target, beam))
    if raw.shape != target.shape or beam.shape != target.shape:
        raise ValueError("Prediction, crack GT and beam mask must share the original pixel grid")
    constrained = raw & beam
    before, after = confusion(raw, target), confusion(constrained, target)
    record = dict(gt_positive_pixels=int(target.sum()), total_pixels=target.size,
                  gt_in_beam_pixels=int(np.count_nonzero(target & beam)),
                  beam_pixels=int(beam.sum()), lost_tp=before["tp"] - after["tp"],
                  removed_fp=before["fp"] - after["fp"], added_fn=after["fn"] - before["fn"])
    for prefix, counts in (("raw", before), ("constrained", after)):
        record.update({f"{prefix}_{key}": value for key, value in {**counts, **scores(counts)}.items()})
    for key in ("dice", "iou", "precision", "recall"):
        a, b = record[f"raw_{key}"], record[f"constrained_{key}"]
        record[f"delta_{key}"] = b - a if a is not None and b is not None else None
    record["beam_gt_coverage"] = ratio(record["gt_in_beam_pixels"], record["gt_positive_pixels"])
    assert record["lost_tp"] >= 0 and record["removed_fp"] >= 0 and record["lost_tp"] == record["added_fn"]
    return record


def mean(values):
    values = [value for value in values if value is not None]
    return sum(values) / len(values) if values else None


def summarize(records):
    if not records:
        raise ValueError("Cannot summarize an empty evaluation")
    result = dict(images=len(records), positive_images=sum(row["gt_positive_pixels"] > 0 for row in records))
    result["empty_images"] = result["images"] - result["positive_images"]
    for prefix in ("raw", "constrained"):
        counts = {key: sum(row[f"{prefix}_{key}"] for row in records) for key in ("tp", "fp", "fn", "tn")}
        pixel_scores = scores(counts)
        # With no foreground in the entire collection, micro Dice/IoU are undefined.
        if counts["tp"] + counts["fp"] + counts["fn"] == 0:
            pixel_scores.update(dice=None, iou=None)
        metrics = dict(**counts, **{f"pixel_{key}": value for key, value in pixel_scores.items()})
        metrics.update({f"macro_{key}": mean(row[f"{prefix}_{key}"] for row in records) for key in ("dice", "iou")})
        metrics.update({f"positive_{key}": mean(row[f"{prefix}_{key}"] for row in records if row["gt_positive_pixels"] > 0)
                        for key in ("dice", "iou", "recall")})
        empty = [row for row in records if row["gt_positive_pixels"] == 0]
        metrics["empty_image_fp_rate"] = ratio(sum(row[f"{prefix}_fp"] > 0 for row in empty), len(empty))
        metrics["empty_pixel_fp_rate"] = ratio(sum(row[f"{prefix}_fp"] for row in empty), sum(row["total_pixels"] for row in empty))
        result[prefix] = metrics
    result["delta_constrained_minus_raw"] = {
        key: result["constrained"][key] - value if value is not None and result["constrained"][key] is not None else None
        for key, value in result["raw"].items()}
    result["constraint_effect"] = {key: sum(row[key] for row in records) for key in ("lost_tp", "removed_fp", "added_fn")}
    effect = result["constraint_effect"]
    effect.update(beam_gt_coverage=ratio(sum(row["gt_in_beam_pixels"] for row in records), sum(row["gt_positive_pixels"] for row in records)),
                  raw_tp_retention=ratio(result["constrained"]["tp"], result["raw"]["tp"]),
                  raw_fp_removal_fraction=ratio(effect["removed_fp"], result["raw"]["fp"]))
    return result


def preflight_pairs(image_paths, gt_path, beam_path, mask_threshold=127):
    if len(image_paths) > 1 and (Path(gt_path).is_file() or Path(beam_path).is_file()):
        raise ValueError("Multiple images require GT and beam DIRECTORIES; single-mask reuse is not allowed")
    gt_resolver, beam_resolver = MaskResolver(gt_path), MaskResolver(beam_path, "beam")
    pairs = []
    for image in image_paths:
        gt, beam = gt_resolver.resolve(image), beam_resolver.resolve(image)
        with Image.open(image) as source:
            size = source.size
        load_binary_mask(gt, size, mask_threshold)
        load_binary_mask(beam, size)
        pairs.append(dict(image=str(image.resolve()), gt=str(gt.resolve()), beam=str(beam.resolve()),
                          width=size[0], height=size[1], image_sha256=sha256_file(image),
                          gt_sha256=sha256_file(gt), beam_sha256=sha256_file(beam)))
    return pairs


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")


def evaluate_pairs(predictor, pairs, output, metadata, mask_threshold=127,
                   save_masks=False, save_probabilities=False):
    if predictor.allow_beam_resize:
        raise ValueError("Paired quantitative evaluation never permits beam resizing")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    rows, grids = [], []
    try:
        for index, pair in enumerate(pairs, 1):
            size = (pair["width"], pair["height"])
            target = load_binary_mask(pair["gt"], size, mask_threshold)
            beam = load_binary_mask(pair["beam"], size)
            # A single fused probability field feeds BOTH branches. Never re-run the model for B.
            probability = predictor.predict_probabilities(pair["image"])[0, 0].numpy()
            raw = probability >= predictor.threshold
            row = {**pair, **paired_record(raw, target, beam)}
            rows.append(row)
            grids.append(dict(image=pair["image"], **predictor.last_prediction_info))
            stem = Path(pair["image"]).stem
            if save_masks:
                save_binary_mask(raw, output / f"{stem}_raw_mask.png")
                save_binary_mask(raw & beam, output / f"{stem}_constrained_mask.png")
            if save_probabilities:
                np.save(output / f"{stem}_probabilities.npy", probability, allow_pickle=False)
            print(f"Paired {index}/{len(pairs)}: {Path(pair['image']).name}", flush=True)
        with (output / "per_image.csv").open("w", newline="", encoding="utf-8-sig") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        summary = summarize(rows)
        summary.update(status="completed", metadata=metadata, threshold=predictor.threshold,
                       gt_threshold=mask_threshold, beam_threshold=127,
                       comparison="raw=(P>=threshold); constrained=raw AND B; GT is unchanged",
                       metric_unit="native input pixels; overlapping input images are counted separately",
                       undefined_metrics="JSON null / empty CSV cell; both-empty image Dice/IoU=1",
                       limitations="B is a geometric prediction, not ground truth. Paired differences are descriptive; input images may be correlated.",
                       inference_grids=grids)
        write_json(output / "summary.json", summary)
        return summary
    except BaseException as error:
        write_json(output / "failure.json", dict(status="failed", completed_images=len(rows),
                                                error=f"{type(error).__name__}: {error}"))
        raise
