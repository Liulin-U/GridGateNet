# GridGateNet

**Automated crack detection in slope frame beams using 3D reconstruction from UAV imagery and deep learning**

The repository and its release assets provide the rendered dataset, code, eight trained models and evaluation records for crack segmentation on highway slope frame beams. The scene comes from a single reconstructed slope. The cracks are virtual. The spatial holdout measures transfer to other parts of the same slope. Field validation on naturally occurring cracks is outside this benchmark.

GridGateNet takes an RGB image as its only input. At evaluation time the network predicts a crack probability for each pixel. We threshold the probabilities at 0.5, then intersect the binary prediction with a fixed beam mask. Both stages are scored against the same complete crack label.

## Choose a starting point

| Goal | Files to obtain | Command from the repository root |
|---|---|---|
| Check the archived metrics without PyTorch | Repository only | `python verify_results.py` |
| Run the main model on the 1,058 test tiles | Test and weights ZIP files | `python reproduce.py` |
| Repeat the full comparison | Test and weights ZIP files, plus the reference masks for a pixel-by-pixel comparison | `python reproduce.py --model all` |
| Verify all 6,584 input pairs or train a model | All three dataset ZIP files | `python verify_dataset.py` or `python train.py --config configs/GridGateNet.yaml` |

The large ZIP files are distributed as **GitHub Release assets**. They are separate from the source archive. See [dataset definitions](DATASET.md), [experimental records](results/README.md) and the [local verification report](results/reproduction.json).

## 1. Environment

The reference run used 64-bit Windows, Python 3.10.19, PyTorch 2.5.1 with CUDA 12.1, torchvision 0.20.1 and an NVIDIA GeForce RTX 3090. Create a new Python 3.10 environment. Run all commands from the folder containing this README.

```bash
python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r requirements.txt
```

For a CPU installation, use the CPU wheels from [PyTorch](https://pytorch.org/get-started/previous-versions/) and run `python reproduce.py --device cpu`. The CPU path is slower. Different GPU algorithms, hardware or library builds can shift probabilities close to the decision threshold. The exact-match check reports these differences. The provided weights do not require downloading a pretrained backbone.

## 2. Install the assets

Download the required assets from the release matching this source version. Place the ZIP files together in a directory, for example `../Release_assets`. Their names and SHA-256 checksums are recorded in [SHA256SUMS](SHA256SUMS).

| Asset | Contents |
|---|---|
| `GridGateNet_Dataset_test.zip` | 1,058 RGB tiles, crack labels, final beam masks and the complete split manifest |
| `GridGateNet_Dataset_train.zip` | 4,577 RGB and label pairs |
| `GridGateNet_Dataset_val.zip` | 949 RGB and label pairs |
| `GridGateNet_Weights.zip` | Eight validation-selected checkpoints, one per model |
| `GridGateNet_Reference_Masks.zip` | 1,058 raw and 1,058 filtered GridGateNet predictions for independent pixel comparison |

For the main test, use the first command. For a complete installation, use the second command instead.

```bash
python install_assets.py ../Release_assets
python install_assets.py ../Release_assets --full --reference
```

The installer checks each archive before extracting it. It leaves identical files in place and stops if an existing file differs. The resulting folders are `dataset/`, `weights/` and, if selected, `reference_masks/`. You can also unzip the archives directly in the repository root. Keep all directory names unchanged. The [weight manifest](weights_manifest.csv) gives the checkpoint epoch, size, distributed file checksum and source checkpoint checksum. The distributed files contain only the epoch and the complete model state dictionary. Optimizer, scheduler, random state and workstation metadata are omitted.

## 3. Reproduce the paper

### Audit the input data and archived results

```bash
python verify_dataset.py
python verify_results.py
```

The first command requires the complete dataset. It checks filenames, checksums, dimensions, labels, counts, beam coverage and separation of camera positions, rendered views and supported mesh faces across splits. The second uses standard Python only. It checks the logged best epochs, confusion counts and reported metrics against Tables 3–5 and Figure 18. Parameter counts and detected crack components require inference.

### Run all eight models and compare the results

```bash
python reproduce.py --model all --device cuda --out outputs/all
python verify_results.py --report outputs/all/report.json
```

For a single model use `python reproduce.py --model GridGateNet --save-masks`. Other model IDs are listed in [weights_manifest.csv](weights_manifest.csv). Results are written to `outputs/retest/` by default. Each run saves a CSV per model and a JSON summary. Use a separate output directory for each new run.

The evaluator loads each checkpoint strictly, uses the supplied RGB tiles in evaluation mode and compares TP, FP, FN and TN on every test tile to [the archived counts](results/test_counts.csv). It also checks the filtered GridGateNet counts. If the reference mask archive is installed, both sets of predictions are compared pixel by pixel. Reference predictions are used only for comparison. They are never given to the network. A mismatch produces a nonzero exit code and an example list in the report.

### Run on another image

```bash
python infer.py --config configs/GridGateNet.yaml --model GridGateNet --checkpoint weights/GridGateNet.pth --input dataset/test/images/plane_capture_0144_right_4.png --output outputs/example --no-preview
```

For paired evaluation on images with matching ground truth and beam masks, use a new output directory.

```bash
python evaluate_paired.py --model GridGateNet --checkpoint weights/GridGateNet.pth --input dataset/test/images --gt-mask-dir dataset/test/labels --beam-mask dataset/test/beam_masks --output outputs/paired --save-masks
```

### Train from scratch

```bash
python train.py --config configs/GridGateNet.yaml
python test.py --config configs/GridGateNet.yaml --model GridGateNet
```

Choose a different file in `configs/` for each baseline or ablation. Each configuration trains one model for 100 epochs. Keep a fresh run directory for a new experiment. The training program writes checkpoints and logs to `runs/paper/<model>/`. The training evaluation command uses the newly trained weights. To compare against the published experiments use `reproduce.py`, which loads the distributed weights. The best checkpoint maximizes validation Dice over crack-containing tiles. The test set is held out during model selection.

## Evaluation protocol

- Each tile contains 512 × 512 pixels. Inference uses a 512-pixel window, 256-pixel overlap, Hann blending and one window per batch. Each test tile fills a single window.
- Predictions use sigmoid probabilities greater than or equal to 0.5. Label and beam-mask pixels are positive at intensities above 127. Beam filtering happens after thresholding.
- Mean Dice and mean IoU average scores over 365 crack-containing tiles. Pooled scores use all 1,058 test tiles. The false alarm rate is the proportion of 693 crack-free tiles containing at least one predicted crack pixel.
- A crack component is an eight-connected region of the ground truth within one tile. A component is counted as detected when at least half of its labeled pixels are predicted as cracks. The 533 components are tile-level observations. The same physical feature can appear in multiple views.
- The reference evaluation uses deterministic cuDNN convolutions with benchmarking off, cuDNN TF32 allowed and CUDA matrix-multiplication TF32 disabled. The project settings are applied by the evaluation script before loading the networks.

## Expected results

| GridGateNet metric | Before filtering | After filtering |
|---|---:|---:|
| False-positive pixels | 17,627 | 15,577 |
| True-positive pixels | 108,917 | 108,917 |
| Detected components | 517 of 533 | 517 of 533 |
| Crack-free tiles with false alarms | 101 of 693 | 75 of 693 |
| False alarm rate | 14.57% | 10.82% |
| Pooled precision | 86.07% | 87.49% |
| Pooled recall | 88.94% | 88.94% |
| Pooled IoU | 77.75% | 78.90% |

Before filtering, mean Dice on crack-containing tiles was 90.03% and pooled Dice was 87.48%. The beam masks covered all 122,460 labeled crack pixels on this test split. Filtering removed 2,050 false-positive pixels. The same retention is not guaranteed when a beam mask misses part of a beam.

## Scope of the release

The [preprocessing utilities](preprocessing/README.md) document selected upstream operations. The supported reproduction starts with the distributed tiles. The original UAV photographs, site mesh, Blender project and intermediate scene files are not distributed here. The released beam masks are fixed inputs to the postprocessing experiment.

The local verification repeated inference on all eight saved models and checked the archived 100-epoch histories. A short training run also tested checkpoint writing, loading and evaluation. Full 100-epoch retraining of all eight models was not part of this verification.

## Attribution and reuse

Please cite the accompanying study when reporting results with these data. The authors retain their rights to the code and data. This release does not specify a license for reuse. Third-party packages remain subject to their respective licenses.
