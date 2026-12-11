# Nine independent Colab CUDA notebooks

**Full study: 9 configurations × 3 seeds = 27 training runs.** Each notebook keeps the original maximum of 100 epochs, batch size 32, and early stopping patience 15. No time cap, reduced epoch budget, or one-seed pilot is applied.

Each person runs their three notebooks sequentially on their own Colab GPU allowance. The jobs are independent; do not repeat someone else’s notebook. Distribution is equal by notebook count, not guaranteed equal runtime.

| Person | Notebook | Configuration |
|---|---|---|
| Faryal | [Open 01 in Colab](https://colab.research.google.com/github/faruuu-19/Multi-Scale-CNN-Transformer-Fusion-with-Gyroscope-Integration-for-Human-Activity-Recognition/blob/codex/har-mac-gpu-revision/revision_training/colab_cuda/01_WISDM_baseline.ipynb) | Paper-specified baseline, adapted to 18 classes |
| Faryal | [Open 02 in Colab](https://colab.research.google.com/github/faruuu-19/Multi-Scale-CNN-Transformer-Fusion-with-Gyroscope-Integration-for-Human-Activity-Recognition/blob/codex/har-mac-gpu-revision/revision_training/colab_cuda/02_WISDM_full_accel.ipynb) | Full v2, accelerometer only |
| Faryal | [Open 03 in Colab](https://colab.research.google.com/github/faruuu-19/Multi-Scale-CNN-Transformer-Fusion-with-Gyroscope-Integration-for-Human-Activity-Recognition/blob/codex/har-mac-gpu-revision/revision_training/colab_cuda/03_WISDM_full_accel_gyro.ipynb) | Full v2, accelerometer + gyroscope |
| Amna | [Open 04 in Colab](https://colab.research.google.com/github/faruuu-19/Multi-Scale-CNN-Transformer-Fusion-with-Gyroscope-Integration-for-Human-Activity-Recognition/blob/codex/har-mac-gpu-revision/revision_training/colab_cuda/04_WISDM_no_CNN.ipynb) | Ablation: no CNN |
| Amna | [Open 05 in Colab](https://colab.research.google.com/github/faruuu-19/Multi-Scale-CNN-Transformer-Fusion-with-Gyroscope-Integration-for-Human-Activity-Recognition/blob/codex/har-mac-gpu-revision/revision_training/colab_cuda/05_WISDM_single_scale.ipynb) | Ablation: one convolution scale |
| Amna | [Open 06 in Colab](https://colab.research.google.com/github/faruuu-19/Multi-Scale-CNN-Transformer-Fusion-with-Gyroscope-Integration-for-Human-Activity-Recognition/blob/codex/har-mac-gpu-revision/revision_training/colab_cuda/06_WISDM_no_outer_skip.ipynb) | Ablation: no extra outer skip |
| Faryal 2 | [Open 07 in Colab](https://colab.research.google.com/github/faruuu-19/Multi-Scale-CNN-Transformer-Fusion-with-Gyroscope-Integration-for-Human-Activity-Recognition/blob/codex/har-mac-gpu-revision/revision_training/colab_cuda/07_WISDM_no_SE.ipynb) | Ablation: no SE |
| Faryal 2 | [Open 08 in Colab](https://colab.research.google.com/github/faruuu-19/Multi-Scale-CNN-Transformer-Fusion-with-Gyroscope-Integration-for-Human-Activity-Recognition/blob/codex/har-mac-gpu-revision/revision_training/colab_cuda/08_WISDM_mean_pool.ipynb) | Ablation: mean pooling |
| Faryal 2 | [Open 09 in Colab](https://colab.research.google.com/github/faruuu-19/Multi-Scale-CNN-Transformer-Fusion-with-Gyroscope-Integration-for-Human-Activity-Recognition/blob/codex/har-mac-gpu-revision/revision_training/colab_cuda/09_UCI_HAR_full.ipynb) | UCI-HAR: separate full-model training |

## Running

1. Open an assigned notebook and select **Runtime → Change runtime type → GPU**.
2. Run setup cells and authorize your own Google Drive. The runner is embedded; no clone or separate Python file is required.
3. The verified prepared WISDM/UCI cache downloads from the repository’s release instead of the slow UCI server. A compressed copy is reused from Drive; arrays are read from local Colab storage.
4. Run the CUDA smoke/data checks, then the training cell. All three seeds run sequentially; checkpoints persist after every complete epoch. Rerun the cell after interruption using identical settings.
5. Leave final test evaluation off until all planned experiments and choices are frozen. Then enable `RUN_FINAL_TEST` and run the test stage; no retraining is required for completed seeds.
6. Each person sends their three notebook result directories from `MyDrive/HAR_revision_colab/studies/full_e100_b32_split42/`. Combine the nine directories in a single folder and use `collect_results.py`.

If a runtime is replaced, start setup cells again to restore the embedded runner and local data, then resume. Google Drive saves the checkpoints; it does not override Colab session limits. The runner records Torch and device metadata and rejects conflicting resume configurations. If a version changes, restart the affected seed under a new study path. Do not edit away a mismatch check.

If GPU memory is insufficient at batch size 32, agree on a smaller batch size **for all matched runs before starting**, and use the new study directory automatically derived from that setting. Don’t lower epochs merely to match a deadline.

## Results and interpretation

Per seed: `best.pt`, `last.pt`, `config.json`, `environment.json`, `history.json`, `train_complete.json`; after final test: `test_metrics.json`, `test_predictions.csv`, per-class report and confusion-matrix plot. Each notebook also saves validation curves, per-run test CSV, and a test mean/std summary.

The collector requires all 27 runs by default and checks duplicate jobs, matching preprocessing per dataset, approved runner-version hashes/common training settings, and final test availability. It produces a combined seed table, accuracy/macro-F1 mean ± sample standard deviation, and paired per-seed differences. It does **not** declare statistical significance.

Notebook 01 now matches the explicitly stated baseline architecture and adapts its output to 18 classes. Unspecified FFN/dropout choices and the common training protocol are disclosed in [BASELINE_VERIFICATION.md](BASELINE_VERIFICATION.md); exact reproduction of the published score is not claimed. Use `full3` as the component-removal reference and `full6` versus `full3` for fusion. UCI-HAR is separate training, not transfer learning.

## Reproducibility and validation

Corrected baseline runner SHA256: `92eb8b20d8a297b349c3346efc3f5fec6a8804d4bb764e7f3764d57aebd59d0e`. Notebooks 02–09 retain `a382657a94cd7956329aa636c7c600e61ff7f135a4c92fbcc2159af455de9aa0` for checkpoint compatibility; their models and training are unchanged. Approved version pairs are explicitly listed in runner_compatibility.json. All defaults use split seed 42 and seeds 42, 43, 44. Prepared data are identical across WISDM models and channels.

CPU tests and real-dataset preprocessing/batch checks passed. The notebooks’ code cells are parsed and their configuration/source consistency is checked locally. Full Colab CUDA execution and the 27 accuracy experiments have not been run here; the included smoke cell checks the assigned GPU before training.

## Dataset credits

Prepared caches and checksums: [GitHub release](https://github.com/faruuu-19/Multi-Scale-CNN-Transformer-Fusion-with-Gyroscope-Integration-for-Human-Activity-Recognition/releases/tag/har-revision-data-v1). WISDM: Gary Weiss (2019), DOI https://doi.org/10.24432/C5HK59. UCI HAR: Reyes-Ortiz et al. (2013), DOI https://doi.org/10.24432/C54S4K. Source datasets are CC BY 4.0; release notes document our preprocessing changes. No original-creator endorsement is implied.
