# Nine Colab notebooks: original experiment, corrected data separation

**Version 2 replaces the accidental unseen-person WISDM study.** It keeps the original phone HAR task, accelerometer/gyroscope fusion, CNN–Transformer design, training additions and 100-epoch maximum. There are no runtime caps. The split is now subject-dependent and temporally blocked within each participant/activity recording, with no shared raw samples across train/validation/test windows.

| Person | Open in Colab | Configuration |
|---|---|---|
| Faryal | [Notebook 01](https://colab.research.google.com/github/faruuu-19/Multi-Scale-CNN-Transformer-Fusion-with-Gyroscope-Integration-for-Human-Activity-Recognition/blob/codex/har-mac-gpu-revision/revision_training/colab_cuda/01_WISDM_baseline.ipynb) | Paper-specified baseline, adapted to 18 classes |
| Faryal | [Notebook 02](https://colab.research.google.com/github/faruuu-19/Multi-Scale-CNN-Transformer-Fusion-with-Gyroscope-Integration-for-Human-Activity-Recognition/blob/codex/har-mac-gpu-revision/revision_training/colab_cuda/02_WISDM_full_accel.ipynb) | Full v2, accelerometer only |
| Faryal | [Notebook 03](https://colab.research.google.com/github/faruuu-19/Multi-Scale-CNN-Transformer-Fusion-with-Gyroscope-Integration-for-Human-Activity-Recognition/blob/codex/har-mac-gpu-revision/revision_training/colab_cuda/03_WISDM_full_accel_gyro.ipynb) | Full v2, accelerometer + gyroscope |
| Amna | [Notebook 04](https://colab.research.google.com/github/faruuu-19/Multi-Scale-CNN-Transformer-Fusion-with-Gyroscope-Integration-for-Human-Activity-Recognition/blob/codex/har-mac-gpu-revision/revision_training/colab_cuda/04_WISDM_no_CNN.ipynb) | Ablation: no CNN |
| Amna | [Notebook 05](https://colab.research.google.com/github/faruuu-19/Multi-Scale-CNN-Transformer-Fusion-with-Gyroscope-Integration-for-Human-Activity-Recognition/blob/codex/har-mac-gpu-revision/revision_training/colab_cuda/05_WISDM_single_scale.ipynb) | Ablation: one convolution scale |
| Amna | [Notebook 06](https://colab.research.google.com/github/faruuu-19/Multi-Scale-CNN-Transformer-Fusion-with-Gyroscope-Integration-for-Human-Activity-Recognition/blob/codex/har-mac-gpu-revision/revision_training/colab_cuda/06_WISDM_no_outer_skip.ipynb) | Ablation: no extra outer skip |
| Faryal 2 | [Notebook 07](https://colab.research.google.com/github/faruuu-19/Multi-Scale-CNN-Transformer-Fusion-with-Gyroscope-Integration-for-Human-Activity-Recognition/blob/codex/har-mac-gpu-revision/revision_training/colab_cuda/07_WISDM_no_SE.ipynb) | Ablation: no SE |
| Faryal 2 | [Notebook 08](https://colab.research.google.com/github/faruuu-19/Multi-Scale-CNN-Transformer-Fusion-with-Gyroscope-Integration-for-Human-Activity-Recognition/blob/codex/har-mac-gpu-revision/revision_training/colab_cuda/08_WISDM_mean_pool.ipynb) | Ablation: mean pooling |
| Faryal 2 | [Notebook 09](https://colab.research.google.com/github/faruuu-19/Multi-Scale-CNN-Transformer-Fusion-with-Gyroscope-Integration-for-Human-Activity-Recognition/blob/codex/har-mac-gpu-revision/revision_training/colab_cuda/09_UCI_HAR_full.ipynb) | UCI-HAR: separate full-model training |

## What is preserved

- Full v2 multi-scale kernels 3/7/15, two CNN layers per branch, width 128, three Transformer layers, extra outer skips, SE, temporal attention pooling, and optional gyroscope input.
- Original full-pipeline training: AdamW, LR maximum 3e-4, OneCycleLR, smoothing 0.1, original augmentation, batch 128, up to 100 epochs and patience 15. All matched WISDM configurations share the same recipe and examples. Three seeds per configuration: 27 fits total.
- Corrected paper-stated baseline dimensions, exact parameter counts, explicit model configurations, checkpoints, predictions, and paired comparison summaries.

## What changes to remove shared-sample leakage

For each participant’s chronological activity recording, assign raw rows to 64% training, 16% validation and 20% test. This keeps an 80/20 training/validation division inside the first 80% development portion. Generate the original 200-sample, stride-50 single-label windows, discarding any that cross a partition boundary. Overlap within a partition is retained; overlap across partitions is prohibited. Fit channel normalization on training windows only.

**Scope:** participants and recording sessions are intentionally shared. This is within-person, within-recording evaluation; it cannot support unseen-person or unseen-session generalization. Nearby windows remain correlated even without shared raw samples. Describe this limitation and use participant-aware analysis, not independent-window significance tests.

All models use the same sensor-aligned examples. No new gap-filtering threshold is applied; timestamp gaps and dropped boundary windows are audited. Actual window proportions differ from nominal raw-row percentages because split-crossing windows are discarded.

UCI-HAR keeps its official subject-disjoint test partition. A validation-subject subset is created only from official training subjects. This is separate training, not transfer learning. Its protocol differs from WISDM and is reported separately.

## Run and save

1. Open a fresh notebook from this index; old saved Colab copies do not update automatically.
2. Choose a Colab GPU, run setup and mount your own Drive. Prepared data download from the NEW GitHub release.
Before launching all jobs, you may run notebook 01 with SEEDS=[42] at the full settings as a setup check. Restore [42,43,44] afterward; completed seed 42 is retained. Final reporting still requires all seeds.
3. Train the three seeds. New outputs go to `MyDrive/HAR_original_scope_v2/studies/original_scope_v2_e100_b128/`.
4. Old `HAR_revision_colab` results and data are preserved. They cannot be used as checkpoints or scores for this revised split. Fresh fitting is required; completed fits in the new study can resume normally.
5. Keep final test evaluation off until the planned comparisons/settings are fixed, then enable it and evaluate the saved checkpoints.
6. Combine each person’s three output directories under one study root. Run `python collect_results.py --root PATH_TO_STUDY` for all 27 runs.

This is a retrospective protocol correction after validation-only investigation of earlier runs, not a preregistered experiment. Report the revised split honestly and replace every old score/table/plot with results from the same new protocol. Do not promise or reuse 96.81%; new accuracy must be measured.

## Reviewer items

| Concern | Notebook support |
|---|---|
| Unmatched headline numbers | Compare the new local baseline and proposed models on the same split; report percentage-point differences |
| Conflicting main and ablation numbers | One runner/config schema and common manifests; component removals compare with full3, fusion with full3 versus full6 |
| Validation versus test | Separate roles; only validation selects checkpoints; test stage defaults off |
| Overlap and split ambiguity | Raw roles assigned first; zero cross-partition timestamp intersection checked; subject-dependent scope explicit |
| Unsupported component claims | Collector returns signed per-seed deltas; report gains or losses as observed |
| Citations | Manuscript bibliography still needs its own audit |
| Seeds/std/significance | Three seeds and sample std; predictions saved for later participant-aware significance analysis |
| Transfer claim | UCI is clearly separate training |
| Parameter counts | Exact counts saved with the number of output classes |

## Baseline and validation

The baseline uses the original paper’s stated width 128, two encoders/four heads, SE reduction 16 and tanh pooling hidden width 64. FFN width 512 and dropout 0.1 are disclosed assumptions; 18 outputs and the common training recipe are study adaptations. Exact reproduction of the published baseline score is not claimed.

All nine embed the same runner SHA256 `2cfed32c7c9f2400849934acce1ae0213e28166ef11641bcdbc02505dedc3f0a`. Local tests cover block boundaries, shared endpoints, source/version consistency, all model forward/backward passes, scaler provenance and resumed training. Real prepared data are checked for dimensions, classes and sample separation. Full Colab CUDA training has not been run here; each notebook starts with a GPU smoke check.

Dataset caches: [release and CC BY 4.0 attribution](https://github.com/faruuu-19/Multi-Scale-CNN-Transformer-Fusion-with-Gyroscope-Integration-for-Human-Activity-Recognition/releases/tag/har-original-scope-v2). WISDM: Gary Weiss, DOI https://doi.org/10.24432/C5HK59. UCI HAR: Reyes-Ortiz et al., DOI https://doi.org/10.24432/C54S4K.
