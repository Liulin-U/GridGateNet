# Dataset and split manifest

The archive contains 6,584 rendered RGB tiles from one reconstructed highway slope. Crack labels describe virtual cracks placed on beam textures. The spatial split tests new parts of this slope. It does not measure performance on field-observed cracks or on a different slope.

Extract the three dataset ZIP files in the repository root. They create `dataset/train`, `dataset/val` and `dataset/test`. The test archive also contains `dataset/split_manifest.csv` for all three splits. Extracting the test archive alone is sufficient for the input data in the held-out evaluation.

| Split | Tiles | With cracks | Crack-free | Crack pixels | Camera positions | Source views |
|:---|---:|---:|---:|---:|---:|---:|
| train | 4,577 | 2,520 | 2,057 | 935,799 | 110 | 440 |
| val | 949 | 362 | 587 | 118,274 | 34 | 113 |
| test | 1,058 | 365 | 693 | 122,460 | 36 | 116 |

Each retained tile has a 512 × 512 RGB PNG under `images/` and an equally sized grayscale crack mask under `labels/`. Filenames are identical across the two directories. The 1,058 test tiles also have matching grayscale PNGs under `beam_masks/`. White denotes a crack in the label and the permitted region in the beam mask. Black denotes background. Both masks use 8-bit intensities of 0 and 255. A pixel is positive if its intensity exceeds 127. Use only RGB as the network input. Apply the beam mask after thresholding predicted probabilities at 0.5 (inclusive). The complete crack labels remain unchanged during evaluation.

The test beam masks cover all 122,460 labeled crack pixels. Of the 693 crack-free tiles, 199 have empty beam masks. They remain in the test set. Each test image, crack label and beam mask was verified against the per-tile evaluation hashes. The export also checked that camera positions, original rendered views and supporting mesh faces do not overlap across partitions. The manifest lists the number of supporting faces and their X bounds. The manifest alone does not contain individual face IDs.

### Manifest columns

- `stem` is the unique tile identifier without its PNG extension. `split` is one of `train`, `val`, or `test`.
- `image`, `label` and `beam_mask` are file paths relative to the repository root.
- `camera_point`, `source_image`, `view` and `tile` identify the camera position, source view, viewing direction and crop index.
- `camera_world_x` is the camera's X coordinate in the local model frame. `support_faces` counts the supporting mesh faces. `support_min_x` and `support_max_x` bound their extent along the partition axis.
- `crack_pixels` and `beam_pixels` count positive pixels after mask thresholding.
- `image_sha256`, `label_sha256` and `beam_mask_sha256` are SHA-256 checksums of the stored PNG bytes. All beam-related fields are blank outside the test split.


### Partition verification

The file [results/split_face_support.npz](results/split_face_support.npz) stores disjoint arrays of mesh face IDs under the keys train_face_ids, val_face_ids and test_face_ids. These arrays contain local integer identifiers. Coordinates of the 3D mesh vertices are not included. Of 8,100 candidate tiles, 68 near-black empty frames and 1,448 tiles whose geometric support crossed or left the assigned camera region were excluded.
