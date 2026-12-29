"""Rebuild an immutable split using conservative projected mesh support.

No source images are moved/edited. Near-plane clipping, occluded faces and
projected triangle AABBs intentionally overestimate geometric support.
"""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import json
import shutil
import time
from pathlib import Path

import numpy as np

MODALITIES = ("origin", "mask", "beam_mask")
SPLITS = ("train", "val", "test")
XS = (0, 512, 1024, 1408)
YS = (0, 512, 568)
DEFAULT_CUTS = (-20.383142471313477, 25.617834091186523)


def sha256(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


def region_for_interval(low, high, cuts=DEFAULT_CUTS, buffer=1.0):
    """A 2*buffer-wide interval around each cut belongs to no split."""
    if high < cuts[0] - buffer:
        return "val"
    if low > cuts[0] + buffer and high < cuts[1] - buffer:
        return "train"
    if low > cuts[1] + buffer:
        return "test"
    return None


def clip_near(triangles, near=0.1):
    """Clip camera triangles to -z>=near, retaining original face IDs.

    Returns triangles with 3 or 4 vertices (near clipping adds at most one).
    """
    depth = -triangles[:, :, 2]
    inside = depth >= near
    complete = inside.all(axis=1)
    ids = np.flatnonzero(complete)
    polygons = triangles[complete]
    crossing = np.flatnonzero(inside.any(axis=1) & ~complete)
    clipped = []
    for index in crossing:
        polygon = []
        tri = triangles[index]
        for i in range(3):
            a, b = tri[i - 1], tri[i]
            a_inside, b_inside = -a[2] >= near, -b[2] >= near
            if a_inside != b_inside:
                t = (-near - a[2]) / (b[2] - a[2])
                polygon.append(a + t * (b - a))
            if b_inside:
                polygon.append(b)
        if len(polygon) not in (3, 4):
            raise RuntimeError("Unresolved near-plane intersection")
        clipped.append((int(index), np.asarray(polygon)))
    return ids, polygons, clipped


def project_bounds(vertices, faces, matrix_world, fx=1920*12/17.3,
                   width=1920, height=1080, near=0.1,
                   focal_m=0.012, fstop=2.8, focus=30.0, pixel_margin=2.0):
    """Conservative image bounding boxes for ALL potentially projected faces.

    Includes occluded faces, triangle bounding-box empty corners, a conservative
    depth-of-field radius and extra AA margin; does not claim exact visibility.
    """
    matrix_world = np.asarray(matrix_world, dtype=np.float64)
    if not np.allclose(matrix_world[3], [0, 0, 0, 1], atol=1e-7):
        raise ValueError("Non-affine camera pose")
    inv = np.linalg.inv(matrix_world)
    camera_vertices = vertices @ inv[:3, :3].T + inv[:3, 3]
    ids, triangles, crossing = clip_near(camera_vertices[faces], near)

    def bounds(poly):
        z = -poly[:, :, 2]
        uv = np.stack([width/2 + fx*poly[:, :, 0]/z,
                       height/2 - fx*poly[:, :, 1]/z], axis=-1)
        min_depth = z.min(axis=1)
        radius = pixel_margin + fx * (focal_m/(2*fstop)) * (
            1/min_depth + 1/focus) / (1-focal_m/focus)
        return np.c_[uv[:, :, 0].min(1)-radius, uv[:, :, 1].min(1)-radius,
                     uv[:, :, 0].max(1)+radius, uv[:, :, 1].max(1)+radius]

    boxes = bounds(triangles)
    if crossing:
        extra_boxes = []
        extra_ids = []
        for index, polygon in crossing:
            extra_boxes.append(bounds(polygon[None])[0])
            extra_ids.append(index)
        boxes = np.concatenate([boxes, np.asarray(extra_boxes)])
        ids = np.concatenate([ids, np.asarray(extra_ids, dtype=np.int64)])
    in_frame = ((boxes[:, 0] <= width) & (boxes[:, 2] >= 0) &
                (boxes[:, 1] <= height) & (boxes[:, 3] >= 0))
    return ids[in_frame], boxes[in_frame], len(crossing)


def tile_support(face_ids, boxes, world_min, world_max, tile):
    yi, xi = divmod(int(tile), 4)
    if not (0 <= yi < 3):
        raise ValueError("Invalid tile index")
    x, y = XS[xi], YS[yi]
    hit = ((boxes[:, 0] <= x+512) & (boxes[:, 2] >= x) &
           (boxes[:, 1] <= y+512) & (boxes[:, 3] >= y))
    selected = face_ids[hit]
    if not len(selected):
        return None, None, selected
    return float(world_min[selected].min()), float(world_max[selected].max()), selected


def write_csv(path, rows):
    keys = sorted({key for row in rows for key in row})
    with Path(path).open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def plan_split(inventory, geometry, poses, cuts, buffer, cache_path=None):
    vertices, faces = geometry["vertices"], geometry["faces"]
    world_min = vertices[faces, 0].min(axis=1)
    world_max = vertices[faces, 0].max(axis=1)
    source_groups = defaultdict(list)
    for row in inventory:
        source_groups[row["source_image"]].append(row)
    usage = {split: np.zeros(len(faces), dtype=bool) for split in SPLITS}
    result = []
    near_crossing_count = 0
    for i, (source, members) in enumerate(sorted(source_groups.items()), 1):
        pose = poses[source]
        matrix = np.array([[float(pose["m%d%d" % (a,b)]) for b in range(4)] for a in range(4)])
        point_x = float(pose["loc_x"])
        camera_split = region_for_interval(point_x, point_x, cuts, buffer)
        face_ids, boxes, near_crossing = project_bounds(vertices, faces, matrix)
        near_crossing_count += near_crossing
        for sample in sorted(members, key=lambda r: r["stem"]):
            low, high, selected = tile_support(face_ids, boxes, world_min, world_max, sample["tile"])
            support_region = region_for_interval(low, high, cuts, buffer) if low is not None else None
            reason = ""
            if sample["origin_max"] <= 1 and not sample["mask_positive"] and not sample["beam_mask_positive"]:
                reason = "near_black_empty_frame"
            elif camera_split is None:
                reason = "camera_in_boundary_buffer"
            elif low is None:
                reason = "no_projected_scene_support"
            elif support_region != camera_split:
                reason = "support_crosses_or_leaves_camera_region"
            keep = not reason
            if keep:
                usage[camera_split][selected] = True
            result.append(dict(old_split=sample["split"], stem=sample["stem"],
                camera_point=sample["camera_point"], source_image=source,
                view=sample["view"], tile=sample["tile"],
                new_split=camera_split if keep else "excluded", reason=reason,
                camera_world_x=point_x, support_min_x=low, support_max_x=high,
                support_faces=len(selected), origin_hash=sample["origin_hash"],
                mask_positive=sample["mask_positive"], beam_mask_positive=sample["beam_mask_positive"],
                crack_outside_beam=sample["crack_outside_beam"],
                **{kind+"_file_sha256": sample[kind+"_file_sha256"] for kind in MODALITIES}))
        if i % 50 == 0 or i == len(source_groups):
            print("GEOMETRY", i, "/", len(source_groups), flush=True)
    for a, b in (("train","val"),("train","test"),("val","test")):
        assert not np.any(usage[a] & usage[b]), "Shared conservative face support"
    if cache_path:
        np.savez_compressed(cache_path, **{split+"_face_ids": np.flatnonzero(usage[split]) for split in SPLITS})
    return result, near_crossing_count


def validate_plan(rows, original_count, cuts, buffer):
    assert len(rows) == original_count
    assert len({row["stem"] for row in rows}) == original_count
    membership = {key: defaultdict(set) for key in ("camera_point", "source_image", "origin_hash")}
    summaries = {}
    for split in SPLITS:
        selected = [r for r in rows if r["new_split"] == split]
        assert selected, "Empty dataset split"
        assert any(r["mask_positive"] > 0 for r in selected), "Split contains no positive image"
        assert any(r["mask_positive"] == 0 for r in selected), "Split contains no negative image"
        for row in selected:
            assert region_for_interval(row["support_min_x"], row["support_max_x"], cuts, buffer) == split
            for key in membership:
                membership[key][row[key]].add(split)
        fg = sum(r["mask_positive"] for r in selected)
        summaries[split] = dict(samples=len(selected),
            camera_points=len({r["camera_point"] for r in selected}),
            source_images=len({r["source_image"] for r in selected}),
            positive_images=sum(r["mask_positive"] > 0 for r in selected),
            empty_images=sum(r["mask_positive"] == 0 for r in selected),
            foreground_pixels=fg, foreground_fraction=fg/(len(selected)*512*512),
            crack_covered_fraction=1-sum(r["crack_outside_beam"] for r in selected)/fg,
            support_min_x=min(r["support_min_x"] for r in selected),
            support_max_x=max(r["support_max_x"] for r in selected))
    for key, groups in membership.items():
        assert all(len(splits) == 1 for splits in groups.values()), "Cross-split " + key
    return summaries


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--inventory", type=Path, required=True)
    parser.add_argument("--geometry", type=Path, required=True)
    parser.add_argument("--poses", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--analysis", type=Path, required=True)
    parser.add_argument("--cut-left", type=float, default=DEFAULT_CUTS[0])
    parser.add_argument("--cut-right", type=float, default=DEFAULT_CUTS[1])
    parser.add_argument("--buffer", type=float, default=1.0)
    parser.add_argument("--plan-only", action="store_true")
    args = parser.parse_args()
    args.analysis.mkdir(parents=True, exist_ok=True)
    if args.output.resolve() == args.source.resolve() or args.source.resolve() in args.output.resolve().parents:
        raise ValueError("New dataset must be outside the original dataset")
    if args.output.exists():
        raise FileExistsError("Refusing to replace an existing dataset: " + str(args.output))
    cuts = (args.cut_left, args.cut_right)
    if not cuts[0] < cuts[1] or args.buffer < 0:
        raise ValueError("Invalid geometric boundaries")
    inventory = json.loads(args.inventory.read_text(encoding="utf-8"))
    with args.poses.open(encoding="utf-8-sig", newline="") as handle:
        poses = {Path(r["image_name"]).stem: r for r in csv.DictReader(handle)}
    geometry = np.load(args.geometry)
    rows, crossing_count = plan_split(inventory, geometry, poses, cuts, args.buffer,
                                      args.analysis / "split_face_support.npz")
    summaries = validate_plan(rows, len(inventory), cuts, args.buffer)
    write_csv(args.analysis / "split_manifest.csv", rows)
    excluded = [r for r in rows if r["new_split"] == "excluded"]
    write_csv(args.analysis / "excluded_samples.csv", excluded)
    report = dict(status="planned", source=str(args.source.resolve()), output=str(args.output.resolve()),
        source_preserved=True, source_samples=len(inventory),
        retained_samples=len(rows)-len(excluded), excluded_samples=len(excluded),
        excluded_reasons=dict(Counter(r["reason"] for r in excluded)),
        splits=summaries, cuts_world_x=list(cuts), buffer_each_side=args.buffer,
        partition="val left / train middle / test right; camera-column midpoints fixed before scoring",
        geometric_method="all triangles incl. occluded; exact near-plane clip; projected AABB + DOF/AA margin",
        near_clipped_face_occurrences=crossing_count,
        intrinsics=dict(width=1920,height=1080,lens_mm=12,sensor_width_mm=17.3,
            sensor_fit="HORIZONTAL",pixel_aspect=[1,1],shift=[0,0],near=0.1,
            source_dof=True,fstop=2.8,focus_distance=30,extra_pixel_margin=2),
        source_hashes={"inventory":sha256(args.inventory),"geometry":sha256(args.geometry),
                       "camera_poses":sha256(args.poses),"splitter":sha256(Path(__file__))},
        invariants=dict(camera_point_overlap=0,source_image_overlap=0,rgb_pixel_duplicate_groups=0,
                        conservative_triangle_support_overlap=0,spatial_support_intervals_disjoint=True),
        limitations=["Conservative geometric support is not exact visibility or statistical independence.",
                     "One reconstructed scene and existing synthetic crack templates; not cross-scene real-domain evidence.",
                     "Existing trained checkpoints used the old split. Retrain from scratch on this new version."])
    (args.analysis/"split_report.json").write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps(report,ensure_ascii=False),flush=True)
    if args.plan_only:
        return
    args.output.mkdir(parents=True, exist_ok=False)
    for split in SPLITS:
        for kind in MODALITIES:
            (args.output/split/kind).mkdir(parents=True, exist_ok=False)
    jobs = [(r,kind) for r in rows if r["new_split"] in SPLITS for kind in MODALITIES]
    def copy(job):
        row, kind = job
        source = args.source/row["old_split"]/kind/(row["stem"]+".png")
        target = args.output/row["new_split"]/kind/source.name
        shutil.copy2(source,target)
        if sha256(target) != row[kind+"_file_sha256"] or sha256(source) != row[kind+"_file_sha256"]:
            raise RuntimeError("Source changed or copy corrupted: " + str(source))
        return target.stat().st_size
    total_bytes = 0
    with ThreadPoolExecutor(max_workers=4) as pool:
        for i, size in enumerate(pool.map(copy, jobs),1):
            total_bytes += size
            if i % 3000 == 0 or i == len(jobs):
                print("COPY_HASH_VERIFIED", i, "/", len(jobs),flush=True)
    for split in SPLITS:
        for kind in MODALITIES:
            assert len(list((args.output/split/kind).glob("*.png"))) == summaries[split]["samples"]
    for name in ("split_manifest.csv","excluded_samples.csv","split_face_support.npz"):
        shutil.copy2(args.analysis/name,args.output/name)
    report.update(status="verified", verified_file_copies=len(jobs), copied_bytes=total_bytes,
                  manifest_sha256=sha256(args.output/"split_manifest.csv"))
    for target in (args.analysis/"split_report.json",args.output/"split_report.json"):
        target.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf-8")
    print("NEW_DATASET_VERIFIED",str(args.output),flush=True)


if __name__ == "__main__":
    main()
