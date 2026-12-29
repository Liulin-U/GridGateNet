"""Audit the paper tables using reference counts or a new reproduce.py report."""
import argparse
import csv
import json
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
MAIN = "GridGateNet"


def rows(name):
    with (RESULTS / (name + ".csv")).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def require(condition, what):
    if not condition:
        raise ValueError(what)


def counts(row, prefix=""):
    t = tuple(int(row[prefix+k]) for k in ("tp", "fp", "fn", "tn"))
    require(sum(t) == 512*512 and min(t) >= 0, str(row))
    return t


def metrics(items):
    pos = [t for t in items.values() if t[0]+t[2]]
    neg = [t for t in items.values() if t[0]+t[2] == 0]
    require((len(pos), len(neg)) == (365, 693), "Inconsistent test split")
    a, b, c, d = map(sum, zip(*items.values()))
    return dict(tp=a, fp=b, fn=c, tn=d,
                mean_dice=mean(200*x/(2*x+y+z) for x,y,z,_ in pos),
                mean_iou=mean(100*x/(x+y+z) for x,y,z,_ in pos),
                pooled_dice=200*a/(2*a+b+c), pooled_iou=100*a/(a+b+c),
                precision=100*a/(a+b), recall=100*a/(a+c),
                false_alarm_rate=100*sum(t[1]>0 for t in neg)/len(neg))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, help="Optional report from reproduce.py --model all")
    report = parser.parse_args().report
    rerun = json.loads(report.read_text(encoding="utf8"))["models"] if report else {}
    by = {}
    for r in rows("test_counts"):
        group = by.setdefault(r["model"], {})
        require(r["tile_id"] not in group, "Duplicate tile")
        group[r["tile_id"]] = counts(r)
    grid = by[MAIN]
    require(len(by)==8 and len(grid)==1058 and all(c.keys()==grid.keys() for c in by.values()), "Model coverage")
    curves = {}
    for r in rows("training_curves"):
        curves.setdefault(r["model"], {})[int(r["epoch"])] = float(r["val_positive_dice"])
    require(len(rows("training_curves"))==800 and len(rows("checkpoint_selection"))==8, "Training history")
    with (ROOT/"weights_manifest.csv").open(encoding="utf8", newline="") as f:
        epochs = {r["model"]:int(r["epoch"]) for r in csv.DictReader(f)}
    for r in rows("checkpoint_selection"):
        h = curves[r["model"]]
        require(sorted(h)==list(range(1,101)) and max(h,key=h.get)==int(r["epoch"])==epochs[r["model"]],
                "Checkpoint selection " + r["model"])
    print("Checked the 800 logged epochs and eight checkpoint selections.")
    if report:
        require(set(rerun)==set(by), "For the full audit, run reproduce.py --model all.")
        for model, info in rerun.items():
            require(info["count_mismatches"]==0 and info["tiles"]==1058, model + " mismatch")
            require(info["epoch"]==epochs[model], model + " epoch mismatch")
            require(all(info["raw"][k] == metrics(by[model])[k] for k in ["tp","fp","fn","tn"]), model)
    for n in [3,4]:
        for r in rows("table"+str(n)):
            m = r["model"]
            a = metrics(by[m])
            scores = {k:round(v,2) for k,v in a.items() if k in r}
            if n==3 and report:
                scores["parameters_millions"] = round(rerun[m]["parameters"]/1e6,3)
            print("Table", n, m, scores)
            require(all(v==float(r[k]) for k,v in scores.items()), f"Table {n} {m}")
    after, groups = {}, {}
    for r in rows("beam_filtering"):
        t = r["tile_id"]
        a, b = counts(r,"raw_"), counts(r,"filtered_")
        require(t not in after and grid[t]==a and b[0]==a[0] and b[1]<=a[1] and b[2]==a[2], t)
        after[t] = b
        name = "crack_containing" if a[0]+a[2] else (
            "crack_free_nonempty_mask" if int(r["beam_pixels"]) else "crack_free_empty_mask")
        g = groups.setdefault(name,[0,0,0,0])
        g[0] += 1
        g[1] += a[1]>0
        g[2] += b[1]>0
        g[3] += a[1]-b[1]
    require(grid.keys()==after.keys(), "Inconsistent filtering IDs")
    pre, post = metrics(grid), metrics(after)
    if report:
        info = rerun[MAIN]
        require(all(info["filtered"][k]==post[k] for k in ["tp","fp","fn","tn"]), "Filtered counts")
        require(info["gt_components"]==533 and info["gt_covered_pixels"]==122460, "Ground-truth coverage")
        if info["different_pixels_raw_filtered"] is not None:
            require(info["different_pixels_raw_filtered"]==[0,0], "Pixel masks differ")
            print("Verified against both sets of archived reference masks.")
        pre["detected_components"],post["detected_components"] = info["detected_before"],info["detected_after"]
    for r in rows("table5"):
        k = r["metric"]
        if k=="detected_components" and not report:
            continue
        a, b = pre[k], post[k]
        expected = [float(r[q]) for q in ("before","after","change")]
        values = [round(x,2) for x in (a,b,b-a)]
        print("Table 5",k, values)
        require(values == expected, f"Table 5 {k} expected {expected}")
    for r in rows("figure18"):
        group = r["group"]
        for k, value in zip(("tile_count","tiles_with_fp_before","tiles_with_fp_after","removed_fp_pixels"),groups[group]):
            if r[k]:
                require(int(r[k])==value, "Figure 18 "+group)
        print("Figure 18",group,groups[group])
    require(pre["tp"]==post["tp"]==108917 and pre["fp"]-post["fp"]==2050, "Overall change")
    require(round(groups["crack_free_empty_mask"][3]*100/2050,2)==87.51, "Figure 18 share")
    if not report:
        print("For component counts and parameter counts, supply --report from the full inference run.")
    print("PASS: all requested checks succeeded.")


if __name__ == "__main__":
    main()
