# Experimental results

These tables describe one training run for each of eight models. The same GridGateNet run appears in both model comparisons. All measurements use the held-out split of one reconstructed slope with virtual cracks. They do not establish accuracy on separate field sites.

Run `python verify_results.py` from the repository root to recompute the reported performance metrics from the archived pixel counts. The check uses only the Python standard library. It also checks whether the validation histories reproduce the selected epochs. It does not train a model, load weights or require the image dataset.

## Files

| File | Rows | Contents |
|---|---:|---|
| `training_curves.csv` | 800 | Epoch-level training and validation records for eight models. |
| `checkpoint_selection.csv` | 8 | Epoch selected by maximizing validation Dice on tiles containing cracks and the corresponding logged score. |
| `test_counts.csv` | 8,464 | One row per model and test tile, before beam filtering. |
| `beam_filtering.csv` | 1,058 | Paired GridGateNet counts before and after the final beam-mask filter. |
| `table3.csv` | 4 | Manuscript reference values for the ablation experiment. |
| `table4.csv` | 5 | Manuscript reference values for the model comparison. |
| `table5.csv` | 6 | Manuscript reference values for the beam-filtering experiment. |
| `figure18.csv` | 3 | Reference group sizes, false-alarm counts and removed false-positive pixels. |

## Identifiers and fields

- `model` is the implementation ID. The `configuration` and `model_label` fields give the corresponding labels in Tables 3 and 4. A `tile_id` is the filename without its extension. For example, `plane_capture_0093_left_3` refers to the RGB tile, crack label and beam mask sharing that basename.
- `train_loss` and `val_loss` are the logged objective values. `learning_rate` is the logged optimizer rate. Epochs are numbered from 1 through 100. Validation scores in the curves and checkpoint files are fractions, not percentages. The checkpoint criterion uses `val_positive_dice` on tiles with cracks. The `val_dice` curve includes all validation tiles. Empty labels paired with empty predictions score 1 on that curve. Small differences can arise between the logged validation scores and a separate full-precision evaluation of saved weights.
- `val_iou` is the mean validation IoU, `val_positive_recall` is mean recall on tiles with cracks, and `val_empty_fp_rate` is the false alarm rate on crack-free validation tiles. `val_pixel_precision` and `val_pixel_recall` aggregate validation pixels.
- `tp`, `fp`, `fn` and `tn` are integer counts of true-positive, false-positive, false-negative and true-negative pixels. They sum to 262,144 for each 512 × 512 tile. `beam_pixels` counts pixels inside the beam mask. `raw_` indicates the network prediction at the 0.5 threshold. `filtered_` indicates its intersection with the beam mask. The reference label always covers the whole tile.

## How the metrics are computed

Mean Dice and mean IoU are averages of tile scores over the 365 test tiles containing cracks. Pooled Dice, IoU, precision and recall use counts summed over all 1,058 test tiles. The false alarm rate is the fraction of 693 crack-free test tiles containing one or more false-positive pixels. Table scores are percentages. Table 5 differences in these scores are percentage points. Empty cells in Figure 18 indicate that the plot does not report the number of tiles with false-positive pixels for the crack-containing group.

The tabulated parameter counts and the 517 detected crack components in Table 5 require model definitions and spatial masks respectively. Aggregate confusion counts do not contain that information. The counts-only verifier checks the remaining performance metrics.

## Figure 17(a)

The illustrated tile `plane_capture_0093_left_3` has 19 false-positive pixels before filtering and none afterward. The 275 false-positive pixels cited in the manuscript belong to `plane_capture_0028_down_6`, which also has none after filtering. The per-tile files preserve both observations separately. The discrepancy does not change the pooled results.

## Re-evaluation report

[reproduction.json](reproduction.json) was produced by a local eight-model evaluation with the saved checkpoints. Run `python verify_results.py --report results/reproduction.json` to audit this saved report. For a fresh evaluation, follow the main README. The reported durations depend on system load and are not a benchmark of inference speed.
