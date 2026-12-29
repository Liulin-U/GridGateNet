"""Bounded beam-label repair in the slope projection; never changes geometry."""
import cv2
import numpy as np
from scipy.spatial import cKDTree


def refine(v, f, classes, ids, uv, xy, px, corridor, residual, alignment,
           plane_tolerance, step, close_radius=4, dilate_radius=1, min_alignment=0.35):
    if not (0 <= close_radius <= 32 and 0 <= dilate_radius <= 16):
        raise ValueError('close radius must be 0..32; dilate radius must be 0..16')
    if not 0 <= min_alignment <= 1:
        raise ValueError('min_alignment must be in [0,1]')
    raw = classes == 1
    seed = np.zeros(corridor.shape, np.uint8)
    for face in f[raw]:
        cv2.fillConvexPoly(seed, xy[face[:3]], 1)
        if face[2] != face[3]:
            cv2.fillConvexPoly(seed, xy[face[[0, 2, 3]]], 1)
    target = seed.copy()
    def kernel(radius):
        return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2*radius+1, 2*radius+1))
    if close_radius:
        target = cv2.morphologyEx(target, cv2.MORPH_CLOSE, kernel(close_radius))
    if dilate_radius:
        target = cv2.dilate(target, kernel(dilate_radius))
    allowed = (corridor > 0).astype(np.uint8)
    if dilate_radius:
        allowed = cv2.dilate(allowed, kernel(dilate_radius))
    target &= allowed
    target |= seed
    add = np.zeros(len(f), bool)
    if raw.any() and (close_radius or dilate_radius):
        # No growth into lower-region/drainage labels or far/off-plane surfaces.
        add = ((target[px[:, 1], px[:, 0]] > 0) & ~raw &
               np.isin(classes, [0, 2, 3]) &
               (residual <= plane_tolerance) & (alignment >= min_alignment))
    result_cls, result_ids = classes.copy(), ids.copy()
    if add.any():
        centers = uv[f[:, :3]].mean(1)
        nearest = cKDTree(centers[raw]).query(centers[add])[1]
        result_cls[add] = 1
        result_ids[add] = ids[raw][nearest]
    result = np.zeros_like(seed)
    for face in f[result_cls == 1]:
        cv2.fillConvexPoly(result, xy[face[:3]], 1)
        if face[2] != face[3]:
            cv2.fillConvexPoly(result, xy[face[[0, 2, 3]]], 1)
    area = np.linalg.norm(np.cross(v[f[:, 1]]-v[f[:, 0]], v[f[:, 2]]-v[f[:, 0]]), axis=1)/2
    quads = f[:, 2] != f[:, 3]
    area[quads] += np.linalg.norm(np.cross(v[f[quads, 2]]-v[f[quads, 0]], v[f[quads, 3]]-v[f[quads, 0]]), axis=1)/2
    stats = dict(close_radius_px=close_radius, dilate_radius_px=dilate_radius,
                 raster_step_model_units=float(step), close_radius_model_units=close_radius*float(step),
                 dilate_radius_model_units=dilate_radius*float(step), minimum_added_face_normal_alignment=min_alignment,
                 raw_beam_faces=int(raw.sum()), added_beam_faces=int(add.sum()),
                 refined_beam_faces=int((result_cls == 1).sum()),
                 added_surface_area=float(area[add].sum()), raw_surface_area=float(area[raw].sum()),
                 raw_projection_components=int(cv2.connectedComponents(seed, connectivity=8)[0]-1),
                 refined_projection_components=int(cv2.connectedComponents(result, connectivity=8)[0]-1),
                 note='Candidate repair only; projection pixels are not camera pixels. Accuracy requires annotation.')
    return result_cls, result_ids, seed, result, stats
