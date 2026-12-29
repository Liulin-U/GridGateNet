"""Re-run the saved networks on all held-out tiles, then audit beam filtering."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
from PIL import Image
from scipy import ndimage
import torch

from models.model_wrapper import build_model
from pipeline.predictor import Predictor
from pipeline.utils import set_seed
import yaml

ROOT = Path(__file__).resolve().parent
MAIN = "GridGateNet"


def records(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1048576), b""):
            h.update(block)
    return h.hexdigest()


def read_mask(path):
    with Image.open(path) as im:
        if im.size != (512, 512):
            raise ValueError(f"Unexpected mask size at {path}")
        return np.asarray(im.convert("L")) > 127


def count(pred, gt):
    tp = int(np.count_nonzero(pred & gt))
    ng, npred = int(gt.sum()), int(pred.sum())
    return tp, npred - tp, ng - tp, gt.size - ng - npred + tp


def sum_scores(counts):
    table = np.asarray(counts, dtype=np.int64)
    tp, fp, fn, tn = map(int, table.sum(0))
    pos = table[:, 0] + table[:, 2] > 0
    a, b, c, _ = table[pos].T
    return dict(tp=tp, fp=fp, fn=fn, tn=tn,
                mean_dice_pct=round(float(np.mean(2*a/(2*a+b+c))) * 100, 6),
                mean_iou_pct=round(float(np.mean(a/(a+b+c))) * 100, 6),
                pooled_dice_pct=round(200*tp/(2*tp+fp+fn), 6),
                pooled_iou_pct=round(100*tp/(tp+fp+fn), 6),
                pooled_precision_pct=round(100*tp/(tp+fp), 6),
                pooled_recall_pct=round(100*tp/(tp+fn), 6),
                false_alarm_tiles=int(np.count_nonzero(table[~pos,1])),
                false_alarm_rate_pct=round(float(np.mean(table[~pos,1] > 0)) * 100, 6))


def load_inputs(folder, skip_verify):
    rows = [r for r in records(folder/"dataset/split_manifest.csv") if r["split"] == "test"]
    if len(rows) != 1058 or len({r["stem"] for r in rows}) != len(rows):
        raise ValueError("Expected exactly 1,058 distinct test tiles.")
    if not skip_verify:
        for row in rows:
            for field in ("image", "label", "beam_mask"):
                if sha(folder / row[field]) != row[field+"_sha256"]:
                    raise ValueError(f"File does not match this release: {row[field]}")
    return rows


def as_tuple(row, prefix=""):
    return tuple(int(row[prefix+k]) for k in ("tp", "fp", "fn", "tn"))


def evaluate(name, folder, meta, rows, device, out, reference, screen_reference, args):
    start = time.perf_counter()
    cfg = yaml.safe_load((ROOT / "configs" / f"{name}.yaml").read_text(encoding="utf8"))
    # Match the archived evaluation entry point, including deterministic cuDNN convolution.
    set_seed(cfg["project"]["seed"])
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cuda.matmul.allow_tf32 = False
    path = folder / meta["file"]
    if sha(path) != meta["sha256"]:
        raise ValueError(f"Incorrect checkpoint for {name}")
    state = torch.load(path, map_location="cpu", weights_only=True)
    model = build_model(name, 3, 1, smp_config={"encoder_name": "resnet34", "encoder_weights": None})
    model.load_state_dict(state["model_state_dict"], strict=True)
    del state
    model.to(device).eval()
    predictor = Predictor(model, device, 512, in_channels=3, threshold=0.5,
                          mode="sliding", overlap=256, batch_size=1, blending="hann")
    raw_counts, filtered_counts, diffs = [], [], []
    components = np.zeros(3, dtype=np.int64)
    coverage = 0
    ref_dir = folder / "reference_masks"
    compare_pixels = name == MAIN and ref_dir.is_dir()
    pixel_diffs = [0, 0]
    mask_dest = out / "predictions" / name
    if args.save_masks:
        mask_dest.mkdir(exist_ok=True, parents=True)
    with (out / f"{name}.csv").open("w", newline="", encoding="utf-8") as fh, torch.no_grad():
        writer = csv.writer(fh)
        writer.writerow(["tile_id","tp","fp","fn","tn"] +
                        (["filtered_tp","filtered_fp","filtered_fn","filtered_tn"] if name==MAIN else []))
        for idx, row in enumerate(rows, start=1):
            stem = row["stem"]
            gt = read_mask(folder / row["label"])
            prob = predictor.predict_probabilities(folder / row["image"]).detach().cpu().numpy().squeeze()
            if prob.shape != gt.shape or not np.isfinite(prob).all():
                raise ValueError(f"Invalid prediction for {stem}")
            raw = prob >= 0.5
            before = count(raw, gt)
            raw_counts.append(before)
            after = ()
            if args.save_masks:
                Image.fromarray(raw.astype(np.uint8)*255).save(mask_dest / f"{stem}_raw.png")
            if before != reference[name, stem]:
                diffs.append([stem, "raw"])
            if name == MAIN:
                beam = read_mask(folder / row["beam_mask"])
                filtered = raw & beam
                after = count(filtered, gt)
                filtered_counts.append(after)
                coverage += int(np.count_nonzero(beam & gt))
                if after != screen_reference[stem]:
                    diffs.append([stem, "filtered"])
                if args.save_masks:
                    Image.fromarray(filtered.astype(np.uint8)*255).save(mask_dest / f"{stem}_filtered.png")
                if compare_pixels:
                    for i, (stage, array) in enumerate((("raw", raw), ("filtered", filtered))):
                        pixel_diffs[i] += int(np.count_nonzero(array != read_mask(ref_dir/stage/f"{stem}.png")))
                if gt.any():
                    segments, num = ndimage.label(gt, structure=np.ones((3,3), dtype=np.uint8))
                    sizes = np.bincount(segments.ravel(), minlength=num+1)[1:]
                    def hits(mask):
                        overlaps = np.bincount(segments[gt & mask], minlength=num+1)[1:]
                        return int(np.count_nonzero(2 * overlaps >= sizes))
                    components += (num, hits(raw), hits(filtered))
            writer.writerow([stem, *before, *after])
            if idx % 250 == 0:
                print(f"  {name} {idx}/{len(rows)}", flush=True)
    report = dict(epoch=int(meta["epoch"]), tiles=len(rows),
                  parameters=sum(p.numel() for p in model.parameters()),
                  raw=sum_scores(raw_counts), count_mismatches=len(diffs),
                  mismatches=diffs[:25], elapsed_seconds=round(time.perf_counter()-start, 2))
    if name == MAIN:
        report.update(filtered=sum_scores(filtered_counts),
                      gt_covered_pixels=coverage,
                      gt_components=int(components[0]), detected_before=int(components[1]),
                      detected_after=int(components[2]),
                      different_pixels_raw_filtered=pixel_diffs if compare_pixels else None)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=MAIN, help="Checkpoint name in weights_manifest.csv or all")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu", choices=["cuda","cpu"])
    parser.add_argument("--root", type=Path, default=ROOT, help="Directory containing dataset/ and weights/")
    parser.add_argument("--out", type=Path, default=ROOT / "outputs" / "retest")
    parser.add_argument("--save-masks", action="store_true")
    parser.add_argument("--skip-verify", action="store_true", help="Skip input file checksums")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    device = torch.device(args.device)
    print("Checking images, masks and weights.", flush=True)
    rows = load_inputs(args.root, args.skip_verify)
    weights = {r["model"]: r for r in records(ROOT/"weights_manifest.csv")}
    models = list(weights) if args.model == "all" else [args.model]
    if not set(models) <= weights.keys():
        parser.error(f"Choose one of: {', '.join(weights)} or all")
    ref = {(r["model"],r["tile_id"]): as_tuple(r) for r in records(ROOT/"results/test_counts.csv")}
    ref_filtered = {r["tile_id"]: as_tuple(r,"filtered_") for r in records(ROOT/"results/beam_filtering.csv")}
    if any((model,r['stem']) not in ref or r["stem"] not in ref_filtered for model in models for r in rows):
        raise ValueError("The reference counts and dataset contain different IDs.")
    run = {"torch":str(torch.__version__),"device":str(device),
           "hardware":torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU", "models":{}}
    failed = False
    for name in models:
        report = evaluate(name, args.root, weights[name], rows, device, args.out, ref, ref_filtered, args)
        run["models"][name] = report
        failed |= report["count_mismatches"] != 0
        if name == MAIN:
            failed |= any(report["different_pixels_raw_filtered"] or [])
            failed |= (report["gt_components"], report["detected_before"], report["detected_after"]) != (533,517,517)
            failed |= report["gt_covered_pixels"] != 122460
        print(name, report["raw"], "mismatches", report["count_mismatches"], flush=True)
        if name == MAIN:
            print("After", report["filtered"], "components", report["detected_before"], report["detected_after"],flush=True)
        (args.out/"report.json").write_text(json.dumps(run, indent=2)+"\n",encoding="utf8")
    if failed:
        sys.exit("Differences detected. Inspect report.json and the per-tile CSV files.")
    print("All requested counts match. See", args.out/"report.json")


if __name__ == "__main__":
    main()
