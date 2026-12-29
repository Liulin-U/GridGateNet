"""OBJ bridge: preserve numeric coordinates; sample UV colors without recentering."""
import json
from pathlib import Path

import numpy as np
from PIL import Image


def _path(text, parent):
    p = Path(text.strip().strip('"').replace("\\", "/"))
    return p if p.is_absolute() else parent / p


def read_materials(path):
    result = {}
    current = None
    for line in path.read_text(encoding="utf-8-sig", errors="strict").splitlines():
        bits = line.strip().split(maxsplit=1)
        if len(bits) != 2 or bits[0].startswith("#"):
            continue
        key, value = bits
        if key == "newmtl":
            current = result.setdefault(value, {})
        elif current is not None and key == "Kd":
            current["kd"] = np.asarray(value.split(), float)[:3]
        elif current is not None and key == "map_Kd":
            if value.startswith("-"):
                raise ValueError("MTL map_Kd options unsupported; bake UV transforms before export: " + value)
            current["texture"] = _path(value, path.parent)
    return result


def read_obj(path):
    """Return mesh arrays with split UV/material seams and source-face provenance.

    Supports triangles/quads, negative OBJ indices, per-vertex RGB, map_Kd.
    Larger polygons are rejected rather than incorrectly fan-triangulated.
    """
    path = Path(path)
    vertices, vertex_colors, texcoords, polygons = [], [], [], []
    materials = {}
    libraries = []
    material = None
    object_id, local_face = -1, 0

    def index(token, count):
        value = int(token)
        ix = value - 1 if value > 0 else count + value
        if value == 0 or not 0 <= ix < count:
            raise ValueError("Invalid OBJ index: " + token)
        return ix

    for line_no, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        bits = line.strip().split(maxsplit=1)
        if len(bits) != 2 or bits[0].startswith("#"):
            continue
        key, value = bits
        if key == "v":
            a = list(map(float, value.split()))
            if len(a) not in (3, 4, 6):
                raise ValueError("Unsupported OBJ vertex format at line %d" % line_no)
            vertices.append(a[:3])
            vertex_colors.append(a[3:6] if len(a) == 6 else None)
        elif key == "vt":
            texcoords.append(list(map(float, value.split()))[:2])
        elif key == "mtllib":
            # Blender emits one library; accepting a whole path supports spaces.
            mtl = _path(value, path.parent)
            if not mtl.is_file():
                raise FileNotFoundError("Missing MTL: " + str(mtl))
            materials.update(read_materials(mtl))
            libraries.append(mtl)
        elif key == "usemtl":
            material = value
        elif key == "o":
            object_id += 1
            local_face = 0
        elif key == "f":
            corners = []
            for token in value.split():
                parts = token.split("/")
                vi = index(parts[0], len(vertices))
                ti = index(parts[1], len(texcoords)) if len(parts) > 1 and parts[1] else None
                corners.append((vi, ti))
            if len(corners) not in (3, 4):
                raise ValueError("Triangulate OBJ on export; polygon at line %d has %d corners" %
                                 (line_no, len(corners)))
            if object_id < 0:
                object_id = 0
            polygons.append((corners, material, object_id, local_face))
            local_face += 1
    if not polygons:
        raise ValueError("OBJ contains no mesh faces")

    images, dependencies = {}, [path]
    remap, v, colors, faces, objects, source_faces, source_vertices = {}, [], [], [], [], [], []
    textured_corners, colored_corners = 0, 0
    for corners, mat_name, oi, fi in polygons:
        face = []
        mat = materials.get(mat_name, {})
        texture = mat.get("texture")
        for vi, ti in corners:
            identity = (vi, ti, mat_name)
            if identity not in remap:
                rgb = vertex_colors[vi]
                if texture is not None:
                    if ti is None:
                        raise ValueError("Textured face lacks UVs: " + str(mat_name))
                    if texture not in images:
                        if not texture.is_file():
                            raise FileNotFoundError("Missing original RGB texture: " + str(texture))
                        with Image.open(texture) as im:
                            images[texture] = np.asarray(im.convert("RGB"))
                        dependencies.append(texture)
                    im = images[texture]
                    uv = np.asarray(texcoords[ti], float)
                    # Repeat UVs; exact 1 stays on the upper boundary.
                    uv = np.where((uv >= 0) & (uv <= 1), uv, uv - np.floor(uv))
                    x = int(round(uv[0] * (im.shape[1] - 1)))
                    y = int(round((1 - uv[1]) * (im.shape[0] - 1)))
                    color = im[y, x].astype(float) * mat.get("kd", np.ones(3))
                    textured_corners += 1
                elif rgb is not None:
                    if not np.isfinite(rgb).all() or min(rgb) < 0 or max(rgb) > 1:
                        raise ValueError("OBJ vertex RGB must be normalized to [0, 1]")
                    color = np.asarray(rgb) * 255.0
                    colored_corners += 1
                else:
                    raise ValueError("OBJ needs original RGB map_Kd+UV or vertex colors; "
                                     "flat/segmentation materials are not valid inputs: " + str(mat_name))
                remap[identity] = len(v)
                v.append(vertices[vi])
                source_vertices.append(vi)
                colors.append(np.clip(np.rint(color), 0, 255))
            face.append(remap[identity])
        if len(face) == 3:
            face.append(face[-1])
        faces.append(face)
        objects.append(oi)
        source_faces.append(fi)
    v = np.asarray(v, np.float64)
    if not np.isfinite(v).all():
        raise ValueError("Non-finite coordinates in OBJ")
    info = dict(format="OBJ", coordinate_policy="unchanged OBJ coordinates; no axis/unit conversion",
                source_vertex_count=len(vertices), source_face_count=len(faces),
                split_vertex_count=len(v), textured_vertices=textured_corners,
                colored_vertices=colored_corners,
                source_vertex_index=source_vertices,
                material_files=[str(p) for p in libraries],
                texture_files=[str(p) for p in dependencies[1:]])
    return (v, np.asarray(faces, np.int32), np.asarray(colors, np.uint8),
            np.asarray(objects, np.int32), np.asarray(source_faces, np.int32), info)


def export_labels(out, v, f, classes, ids, palette):
    """Full geometry for both outputs: non-beam faces remain as occluders."""
    out = Path(out)
    for stem, binary in (("segmented_scene", False), ("beam_mask_scene", True)):
        with (out / (stem + ".mtl")).open("w", encoding="utf-8") as handle:
            for cls in sorted(set(classes.tolist())):
                rgb = ([1., 1., 1.] if cls == 1 else [0., 0., 0.]) if binary else palette[cls] / 255.
                handle.write("newmtl class_%d\nKd %.9g %.9g %.9g\nKa 0 0 0\nKs 0 0 0\nd 1\nillum 1\n\n" %
                             (cls, *rgb))
        with (out / (stem + ".obj")).open("w", encoding="utf-8") as handle:
            handle.write("# Numeric coordinates unchanged from source; import Y forward, Z up for Blender export helper.\n")
            handle.write("mtllib %s.mtl\n" % stem)
            for point in v:
                handle.write("v %.17g %.17g %.17g\n" % tuple(point))
            previous = None
            for face, cls, instance in zip(f, classes, ids):
                pair = (int(instance), int(cls))
                if pair != previous:
                    handle.write("g instance_%03d_class_%d\nusemtl class_%d\n" % (*pair, cls))
                    previous = pair
                indices = face[:3] if face[2] == face[3] else face
                handle.write("f " + " ".join(str(int(i) + 1) for i in indices) + "\n")
    # Independent parse of exported coordinates/topology, without requiring colors.
    vv, ff = [], []
    with (out / "beam_mask_scene.obj").open(encoding="utf-8") as handle:
        for line in handle:
            if line.startswith("v "):
                vv.append(list(map(float, line.split()[1:])))
            elif line.startswith("f "):
                a = [int(x) - 1 for x in line.split()[1:]]
                ff.append(a + [a[-1]] if len(a) == 3 else a)
    error = float(np.max(np.abs(np.asarray(vv) - v)))
    topology_ok = np.array_equal(np.asarray(ff), f)
    if error != 0 or not topology_ok:
        raise RuntimeError("OBJ roundtrip validation failed")
    validation = dict(vertices=len(v), faces=len(f), max_coordinate_error=error,
                      face_order_and_indices_equal=bool(topology_ok),
                      non_beam_faces_preserved=True)
    (out / "obj_validation.json").write_text(json.dumps(validation, indent=2), encoding="utf-8")
    return validation
