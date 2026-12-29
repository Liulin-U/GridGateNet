"""Independent beam/search-region labels. Expansion never changes source geometry."""
import json
import math
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

DIRECTIONS = ('up', 'down', 'left', 'right')


def radii_from_distances(distances, step):
    if not np.isfinite(step) or step <= 0:
        raise ValueError('Projection step must be finite and positive')
    radii = {}
    for name in DIRECTIONS:
        distance = float(distances[name])
        if not np.isfinite(distance) or distance < 0:
            raise ValueError('Expansion distances must be finite and nonnegative')
        radius = int(math.ceil(distance / step))
        if radius > 256:
            raise ValueError('Each expansion must be <= 256 slope pixels; reduce ' + name)
        radii[name] = radius
    return radii


def directional_dilate(seed, radii):
    """Raster rows increase along slope UP; saved preview is flipped vertically."""
    u, d, l, r = (radii[k] for k in DIRECTIONS)
    # OpenCV uses input(x + kernel_offset - anchor), hence anchor=(right, up).
    kernel = np.ones((u + d + 1, l + r + 1), np.uint8)
    return cv2.dilate(seed.astype(np.uint8), kernel, anchor=(r, u),
                      borderType=cv2.BORDER_CONSTANT, borderValue=0)


def raster_faces(faces, xy, selected, shape):
    raster = np.zeros(shape, np.uint8)
    for face in faces[selected]:
        cv2.fillConvexPoly(raster, xy[face[:3]], 1)
        if face[2] != face[3]:
            cv2.fillConvexPoly(raster, xy[face[[0, 2, 3]]], 1)
    return raster


def expand(faces, classes, xy, px, shape, residual, plane_tolerance, step,
           up=0.3, down=0.3, left=0.3, right=0.3):
    distances = dict(up=up, down=down, left=left, right=right)
    radii = radii_from_distances(distances, step)
    if not np.isfinite(plane_tolerance) or plane_tolerance < 0:
        raise ValueError('Plane tolerance must be finite and nonnegative')
    base = classes == 1
    seed = raster_faces(faces, xy, base, shape)
    eligible = np.isfinite(residual) & (residual <= plane_tolerance)
    target = directional_dilate(seed, radii)
    expanded = base.copy()
    # All zero is an exact no-op, including overlapping non-beam surfaces.
    if any(radii.values()) and base.any():
        expanded |= eligible & (target[px[:, 1], px[:, 0]] > 0)
    bands = {}
    for direction in DIRECTIONS:
        one = {k: radii[k] if k == direction else 0 for k in DIRECTIONS}
        band = np.zeros(len(faces), bool)
        if one[direction] and base.any():
            projected = directional_dilate(seed, one)
            band = ~base & eligible & (projected[px[:, 1], px[:, 0]] > 0)
        bands[direction] = band
    added = expanded & ~base
    corners = added & ~np.logical_or.reduce(list(bands.values()))
    final = raster_faces(faces, xy, expanded, shape)
    added_projection = raster_faces(faces, xy, added, shape)
    stats = dict(requested_distances_model_units=distances, radius_projection_pixels=radii,
                 effective_distances_model_units={k: radii[k]*float(step) for k in DIRECTIONS},
                 raster_step_model_units=float(step), base_faces=int(base.sum()),
                 expanded_faces=int(expanded.sum()), added_faces=int(added.sum()),
                 base_subset_of_expanded=bool(np.all(expanded[base])),
                 directional_added_faces={k: int(v.sum()) for k, v in bands.items()},
                 diagonal_corner_added_faces=int(corners.sum()),
                 added_source_classes={str(c): int(((classes == c) & added).sum()) for c in np.unique(classes[added])},
                 plane_distance_tolerance=float(plane_tolerance),
                 normal_filter=False, corridor_filter=False,
                 face_selection='Face-center inside rectangular dilated projection, plus all original beam faces',
                 warning='Search region, not beam ground truth. Cannot guarantee crack coverage; no crack labels used.')
    labels = dict(beam_base=base, beam_expanded=expanded, expansion_only=added,
                  expansion_corner=corners, **{'extension_'+k: v for k, v in bands.items()})
    rasters = dict(base=seed, target=target, expanded=final, expansion_only=added_projection)
    return labels, rasters, stats


def export_ranges(out, v, f, classes, xy, px, shape, residual, plane_tolerance,
                  step, basis, center, palette, source_projection, **distances):
    from obj_bridge import export_labels
    out = Path(out)
    labels, rasters, stats = expand(f, classes, xy, px, shape, residual,
                                   plane_tolerance, step, **distances)
    stats['direction_frame'] = {
        'description': 'Directions refer to the saved slope preview, not an arbitrary camera view.',
        'origin_world': np.asarray(center).tolist(),
        'right_world_unit_vector': np.asarray(basis)[:, 0].tolist(),
        'up_world_unit_vector': np.asarray(basis)[:, 1].tolist(),
    }
    stats['outputs'] = dict(base='beam_mask_scene.obj',
        expanded='beam_expanded/beam_mask_scene.obj',
        expansion_only='beam_expansion_only/beam_mask_scene.obj')
    area = np.linalg.norm(np.cross(v[f[:,1]]-v[f[:,0]],v[f[:,2]]-v[f[:,0]]),axis=1)/2
    quads = f[:,2] != f[:,3]
    area[quads] += np.linalg.norm(np.cross(v[f[quads,2]]-v[f[quads,0]],v[f[quads,3]]-v[f[quads,0]]),axis=1)/2
    stats['bounds'] = {}
    for label in ('beam_base','beam_expanded','expansion_only'):
        selected = labels[label]
        if selected.any():
            points = v[np.unique(f[selected])]
            uv = (points-center)@basis
            stats['bounds'][label] = dict(world_min=points.min(0).tolist(),world_max=points.max(0).tolist(),
                slope_left=float(uv[:,0].min()),slope_right=float(uv[:,0].max()),
                slope_down=float(uv[:,1].min()),slope_up=float(uv[:,1].max()),
                surface_area_model_units_squared=float(area[selected].sum()))
        else:
            stats['bounds'][label] = None
    np.savez_compressed(out/'beam_range_labels.npz', vertices=v, faces=f, **labels)
    for name, raster in rasters.items():
        Image.fromarray(np.flipud(raster*255)).save(out/('beam_range_'+name+'.png'))
    for direction in DIRECTIONS:
        projection = raster_faces(f, xy, labels['extension_'+direction], shape)
        Image.fromarray(np.flipud(projection*255)).save(out/('beam_extension_'+direction+'.png'))
    overlay = (source_projection.astype(float)*0.40).astype(np.uint8)
    overlay[rasters['expanded'] > 0] = [36, 188, 214]
    overlay[rasters['base'] > 0] = [244, 183, 64]
    overlay = np.flipud(overlay).copy()
    cv2.putText(overlay, 'UP ^   LEFT < > RIGHT   v DOWN', (12, 25), cv2.FONT_HERSHEY_SIMPLEX, .6, (255,255,255), 1)
    cv2.putText(overlay, 'GOLD: beam   CYAN: expanded search region', (12, 50), cv2.FONT_HERSHEY_SIMPLEX, .6, (255,255,255), 1)
    Image.fromarray(overlay).save(out/'beam_range_overlay.png')
    stats['geometry_validation'] = {}
    for directory, label in [('beam_expanded','beam_expanded'), ('beam_expansion_only','expansion_only')]:
        folder = out/directory
        folder.mkdir(exist_ok=False)
        binary_classes = labels[label].astype(np.uint8)
        # Distinct search labels never overwrite semantic face_labels/instances.
        ids = binary_classes.astype(np.int32)+1
        stats['geometry_validation'][directory] = export_labels(folder,v,f,binary_classes,ids,palette)
    (out/'beam_range_report.json').write_text(json.dumps(stats,ensure_ascii=False,indent=2),encoding='utf-8')
    return stats
