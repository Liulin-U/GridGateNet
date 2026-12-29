"""Verify every released input, class counts, spatial separation and tile references."""
from pathlib import Path
import argparse
import csv
import hashlib
from itertools import combinations

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent
SPLITS = ("train", "val", "test")


def require(test, message):
    if not test:
        raise ValueError(str(message))


def check(row, kind, root):
    rel = row[kind]
    subdir = {"image":"images", "label":"labels", "beam_mask":"beam_masks"}[kind]
    expected = f"dataset/{row['split']}/{subdir}/{row['stem']}.png"
    require(rel == expected, rel)
    p = root / rel
    require(hashlib.sha256(p.read_bytes()).hexdigest()==row[kind+"_sha256"], rel)
    with Image.open(p) as im:
        require(im.size==(512,512), rel)
        if kind=="image":
            require(im.mode=="RGB", rel)
            return
        arr = np.asarray(im.convert("L"))
        require(not np.any((arr != 0) & (arr != 255)), rel)
        return arr > 127


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    root = parser.parse_args().root
    with (root/"dataset/split_manifest.csv").open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    require(len(rows)==6584 and len({r["stem"] for r in rows})==6584, "Manifest cardinality")
    require(set(r["split"] for r in rows)==set(SPLITS), "Split names")
    with np.load(ROOT/"results/split_face_support.npz",allow_pickle=False) as z:
        faces = {s:set(z[s+"_face_ids"].tolist()) for s in SPLITS}
    for a,b in combinations(SPLITS, 2):
        require(faces[a].isdisjoint(faces[b]), f"Mesh faces shared by {a} and {b}")
        for key in ("camera_point","source_image","image_sha256"):
            one, two = [{r[key] for r in rows if r["split"]==s} for s in (a,b)]
            require(one.isdisjoint(two), f"{key} overlap between {a} and {b}")
    expected = {"train":(4577,2520,2057,935799,110,440),
                "val":(949,362,587,118274,34,113),
                "test":(1058,365,693,122460,36,116)}
    for split in SPLITS:
        part = [r for r in rows if r["split"]==split]
        positive, pixels = 0, 0
        stems = {r["stem"] for r in part}
        for sub in ["images","labels"] + (["beam_masks"] if split=="test" else []):
            require({p.stem for p in (root/"dataset"/split/sub).glob("*.png")}==stems, (split,sub))
        for row in part:
            check(row,"image",root)
            gt = check(row,"label",root)
            require(int(gt.sum())==int(row["crack_pixels"]),row["stem"])
            positive += int(gt.any())
            pixels += int(gt.sum())
            if split == "test":
                beam = check(row,"beam_mask",root)
                require(int(beam.sum())==int(row["beam_pixels"]),row["stem"])
                require(not np.any(gt & ~beam),row["stem"])
            else:
                require(not row["beam_mask"],row["stem"])
        got = (len(part),positive,len(part)-positive,pixels,
               len({r["camera_point"] for r in part}),len({r["source_image"] for r in part}))
        print(split, got, "distinct mesh faces", len(faces[split]), flush=True)
        require(expected[split]==got, split)
    print("PASS: 6,584 RGB/label pairs, 1,058 beam masks and disjoint partition records.")


if __name__=="__main__":
    main()
