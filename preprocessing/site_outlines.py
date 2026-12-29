import json
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

import argparse
parser = argparse.ArgumentParser(description="Apply the archived site-specific beam outlines.")
parser.add_argument("--source", type=Path, required=True, help="Matching projection and segmentation outputs")
parser.add_argument("--output", type=Path, required=True, help="New output directory")
args = parser.parse_args()
SOURCE = args.source
OUT = args.output
if OUT.exists():
    raise FileExistsError(OUT)
from beam_ranges import raster_faces
from obj_bridge import export_labels

# (raster x for visible left edge, raster y, raster x for visible right edge).
# These were traced against source_projection.png (RGB), without label masks.
RIGHT_EDGE = [
    (1695,217,1710),(1699,234,1712),(1701,254,1715),(1701,278,1716),
    (1701,296,1715),(1697,315,1711),(1685,334,1701),(1673,350,1691),
    (1658,366,1677),(1640,384,1659),(1626,398,1644),(1611,415,1631),
    (1596,428,1617),(1583,444,1603),(1565,460,1589),(1550,480,1570),
    (1537,497,1558),(1523,521,1542),(1517,532,1534),
]
LEFT_SEGMENT = [(226,410,244),(226,436,242),(226,460,244),
                (226,477,244),(230,494,246),(231,499,242)]
strips = {"right_outer_beam": RIGHT_EDGE, "left_exposed_beam": LEFT_SEGMENT}

def make_strip(shape, row):
    polygon = [(xl,y) for xl,y,xr in row] + [(xr,y) for xl,y,xr in reversed(row)]
    out = np.zeros(shape, np.uint8)
    cv2.fillPoly(out, [np.array(polygon, np.int32)], 1)
    return out

def rgb_overlay(rgb, old, new):
    image = rgb.copy()
    image[old] = image[old]*.66 + np.array([0,166,204])*.34
    image[new] = image[new]*.4 + np.array([247,159,37])*.60
    return image

data = np.load(SOURCE / "beam_range_labels.npz")
report = json.loads((SOURCE / "report.json").read_text(encoding="utf-8"))
rgb = np.array(Image.open(SOURCE / "source_projection.png").convert("RGB"))
shape = rgb.shape[:2]
v, f = data["vertices"], data["faces"]
old = data["beam_expanded"]
beam = data["beam_base"]
plane_data = report["slope_plane"]
step = report["raster_step_model_units"]
uv = (v - np.array(report["projection_origin"])) @ np.array(report["projection_basis"])
origin = uv.min(axis=0) - step*4
xy = np.rint((uv-origin)/step).astype(np.int32)
assert tuple((xy.max(axis=0)+5)[::-1]) == shape
face_centers = v[f[:,:3]].mean(axis=1)
p = np.rint((uv[f[:,:3]].mean(axis=1)-origin)/step).astype(np.int32)
plane_normal = np.array(plane_data["normal"])
face_normals = np.cross(v[f[:,1]]-v[f[:,0]], v[f[:,2]]-v[f[:,0]])
signed = (face_centers - np.array(plane_data["point"])) @ plane_normal
alignment = np.abs(face_normals @ plane_normal) / np.maximum(np.linalg.norm(face_normals,axis=1),1e-12)
mask = np.zeros(len(f),bool)
results = {}
for name,row in strips.items():
    footprint = make_strip(shape,row)
    inside = footprint[shape[0]-1-p[:,1], p[:,0]]>0
    # Confirm the candidate is part of the visible surface, including a beam
    # side that departs from the plane, while excluding back-facing mesh slivers.
    bounded = inside & (np.abs(signed) <= 2.0) & (alignment >= .25)
    for tag,subset in [("inside",inside), ("new_search",bounded & ~old)]:
        values=signed[subset]
        print(name,tag,len(values),"signed",np.percentile(values,[0,5,25,50,75,95,100]).round(3).tolist(),
              "alignment",np.percentile(alignment[subset],[0,10,25,50,75,90,100]).round(3).tolist(),flush=True)
    results[name] = {"traced_strip":row,"candidate_faces":int(bounded.sum()),"new_beam_faces":int((bounded&~beam).sum()),
                     "new_search_faces":int((bounded&~old).sum())}
    mask |= bounded

new_beam = beam | mask
fixed = old | mask
added = fixed & ~old
assert np.all(fixed[old]) and added.any()
np.savez_compressed(OUT / "corrected_beam_geometry.npz", vertices=v, faces=f, original_search=old,
                    beam_semantic=new_beam, corrected_search=fixed, added=added)
palette = np.array([[0,0,0],[255,255,255]])
for directory,revised in [("beam_search_corrected",fixed),("beam_semantic_corrected",new_beam),("beam_additions_only",added)]:
    dest=OUT/directory
    dest.mkdir(exist_ok=True)
    cls=revised.astype(np.uint8)
    export_labels(dest,v,f,cls,cls.astype(np.int32)+1,palette)
old_raster=np.flipud(raster_faces(f,xy,old,shape)).astype(bool)
added_raster=np.flipud(raster_faces(f,xy,added,shape)).astype(bool)
corrected_raster=np.flipud(raster_faces(f,xy,fixed,shape)).astype(bool)
Image.fromarray(corrected_raster.astype(np.uint8)*255).save(OUT/"corrected_search_projection.png")
Image.fromarray(rgb_overlay(rgb,old_raster,added_raster)).save(OUT/"corrected_search_overlay.png")
Image.fromarray(rgb_overlay(rgb,old_raster,added_raster)[191:555,1450:1747]).resize((594,728)).save(OUT/"right_edge_detail.png")
meta = {"method":"visual trace on RGB mesh projection with original search union",
        "uses_crack_labels":False,"uses_predicted_cracks":False,"source":str(SOURCE),
        "faces":len(f),"original_semantic_faces":int(beam.sum()),"corrected_semantic_faces":int(new_beam.sum()),
        "original_search_faces":int(old.sum()),"corrected_search_faces":int(fixed.sum()),
        "added_search_faces":int(added.sum()),"added_search_width_scope":"visible traced strips",
        "max_absolute_slope_distance_model_units":2.0,"minimum_absolute_normal_alignment":.25,
        "strips":results}
(OUT/"geometry_report.json").write_text(json.dumps(meta,indent=2),encoding="utf-8")
print({k:x for k,x in meta.items() if k not in ("strips",)},flush=True)
