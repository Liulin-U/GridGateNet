# Preprocessing utilities

The evaluation uses the frozen image tiles, crack labels and final test beam masks supplied in the release. These scripts document upstream processing for users with their own scene data. They are optional and are not part of the inference environment.

| Entry point | Inputs and purpose |
|---|---|
| `generate_masks.py` | Compare paired original and edited texture files and write crack labels. Inspect `--help` for naming and threshold options. |
| `auto_segment.py` | Extract beam geometry from a compatible textured mesh. It uses `obj_bridge.py`, `beam_refinement.py` and `beam_ranges.py`. |
| `site_outlines.py` | Reproduce the study-specific adjustment to the visible beam outline on the RGB projection. It expects the original matching `beam_range_labels.npz`, `report.json` and `source_projection.png` in its source directory. |
| `render_beam_masks.py` | Replay recorded camera poses in Blender. It uses the bundled Blender import and mask preparation helpers. |
| `reorganize_spatial_dataset.py` | Partition rendered tiles using the input inventory, geometric support and camera poses. The release manifest already contains the retained split assignments. |

The scene-specific outline coordinates were traced on the projected RGB mesh. They do not use crack labels or predicted cracks. They apply only to that projection. Do not reuse these coordinates on a different site. Treat the final masks as an independently supplied geometric input when interpreting the filtering results.

The geometry utilities require a separate environment with NumPy, SciPy, OpenCV, Pillow and rhino3dm. Run Blender scripts inside Blender using a working copy of the scene. Original scene and projection files are excluded from this distribution. The upstream operations have not been re-run from the original UAV photographs as part of this verification.
