# HAR paper revision: run on a MacBook GPU

For the three-person Colab study, use **[nine independent CUDA notebooks](colab_cuda/README.md)**. Each notebook runs one configuration with three seeds and up to 100 epochs; three notebooks are assigned to each person. They use verified prepared-data release assets rather than downloading the original dataset ZIPs from UCI.

This package repairs the evaluation protocol in the paper's original notebooks. It includes a command-line Python runner and a notebook that calls the same runner. Existing notebooks are unchanged. **These files do not contain new experimental results.**

## Mac setup

Use a native Apple Silicon Python environment (M1/M2/M3/M4 or newer supported Mac). The script selects PyTorch's `mps` backend automatically when available; otherwise it selects CUDA or CPU. An Intel Mac does not automatically provide a usable PyTorch GPU. Check device availability first. Apple GPU execution has not been tested by the author of this package; the automated checks here ran on CPU.

From the repository root in Terminal:

```bash
cd revision_training
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -c "import torch; print('Torch:', torch.__version__); print('MPS available:', torch.backends.mps.is_available())"
python -m unittest -v test_revision.py
python -u train_revision.py --smoke --device mps
```

Python 3.11 or 3.12 is a practical starting point. Use an environment for which PyTorch provides a native macOS wheel. See the [official MPS setup guide](https://docs.pytorch.org/docs/stable/notes/mps.html) if `MPS available` is false.

The `--smoke` command checks the three central models' forward/backward passes and checkpoint saving/loading on the selected GPU without downloading data. Run it before a long study. It reports no accuracy result.

For a notebook interface, run `jupyter lab HAR_Mac_GPU.ipynb` from this directory. It uses the same script, not a second implementation.

## Recommended run order

### 1. Prepare and audit data

```bash
python -u train_revision.py --stage prepare --device mps
```

This downloads WISDM from UCI (about 300 MB compressed) into `data/`, checks sensor joins and continuity, and writes a fixed subject manifest. Leave several GB free for raw files, prepared arrays, and checkpoints. Keep `data/` and `revision_results/` on persistent storage.

WISDM uses 35 training subjects, 8 validation subjects, and 8 test subjects with split seed 42. Subjects are assigned **before** windowing. Windows are 200 samples long with stride 50. Windows cannot cross subject boundaries, activity transitions, or timestamp gaps greater than three times the subject's median positive interval. This conservative rule is recorded in the manifest and changes the historical window counts. Accelerometer and gyroscope readings use exact subject/activity/timestamp joins, as in the original full pipeline. Duplicate conflicting timestamps fail with an explanation rather than creating a many-to-many join. Audit alignment counts and gap thresholds before committing to the final protocol; exact matching can discard sensor readings.

All 3-channel and 6-channel experiments use the same aligned windows. The scaler uses unique aligned raw training rows, rather than validation/test data or repeatedly counted overlapping windows. Official activity codes are retained to avoid incorrect activity names. Read the source dataset's `activity_key.txt` when interpreting results.

### 2. Train the central comparisons

```bash
python -u train_revision.py --stage train --device mps --suite core --seeds 42 43 44 --resume
```

This runs nine fits: the corrected paper-specified baseline, full v2 with three channels, and full v2 with six channels, each with three seeds. Defaults are batch size 32, at most 100 epochs, and early stopping with patience 15 on validation accuracy. Identical augmentation and optimizer settings are used across models to compare architectures. **The baseline matches the stated architectural dimensions, with disclosed assumptions and an 18-class adaptation; exact reproduction of the published score is not claimed.** See [the baseline audit](colab_cuda/BASELINE_VERIFICATION.md). Old baseline checkpoints must be rerun; Colab notebook 01 uses a new output directory.

The full six-channel v2 has 874,010 parameters for 18 classes and 872,462 for six classes, matching the saved original notebook counts. This runner keeps standard Transformer internal residual paths. `no_outer_skip` removes only the extra outer skip. It retains the original v2 design's absence of explicit positional encoding. It does not add an untested architectural novelty.

Every completed epoch saves `last.pt`; interrupted runs resume from the last complete epoch. Stop with Ctrl+C and rerun the **same** command with `--resume`. A partially completed epoch is repeated. The script rejects changed run configurations under the same output directory. Do not change epochs, batch size, code, or device when resuming; use a new `--output` directory for a different experiment. Exact bitwise reproducibility across devices and PyTorch versions is not promised.

For limited GPU memory, start the whole study with `--batch-size 16`. Keep the same batch size across matched comparisons. If an MPS operation is unsupported, first consult the error; `PYTORCH_ENABLE_MPS_FALLBACK=1 python ...` enables CPU fallback for supported fallback cases, but can be much slower. Do not mix devices mid-run. The script uses float32 and single-process loading for compatibility rather than CUDA-only optimizations.

### 3. Complete the ablations before inspecting test results

```bash
python -u train_revision.py --stage train --device mps --suite full --seeds 42 43 44 --resume
```

This skips completed core runs and adds no CNN, one CNN scale, no additional outer skip, no SE, and mean pooling: 24 WISDM fits in total for three seeds. Compare these five removals with `full3`; compare gyroscope fusion as `full6` versus `full3`. A single training seed can check throughput but cannot supply mean ± standard deviation.

### 4. Evaluate frozen checkpoints

After fixing the protocol and completing all planned training, run:

```bash
python -u train_revision.py --stage test --device mps --suite full --seeds 42 43 44
```

Use `--suite core` here if only the nine core fits were performed. Training never evaluates the test partition. Test evaluation loads the best validation checkpoint; existing saved test metrics are kept. Do not tune the architecture, subject split, or hyperparameters after inspecting test results. If you do, disclose it and obtain a fresh evaluation protocol. `--stage all` is available, but separate train/test stages make this boundary clearer.

### 5. Corrected UCI-HAR experiment

```bash
python -u train_revision.py --dataset uci --stage train --device mps --seeds 42 43 44 --resume
python -u train_revision.py --dataset uci --stage test --device mps --seeds 42 43 44
```

The default UCI experiment runs only `full6`. Four of the official training subjects form validation; the remaining official training subjects form training. The official subject-disjoint test split stays separate. Six channels are `body_acc` and `body_gyro`, matching the original UCI notebook (WISDM uses raw phone acceleration). Training on UCI-HAR is an additional dataset experiment, **not transfer learning from WISDM**.

## Files to send back

Zip `revision_results/` after completion. Include:

- `summary_test.csv`: accuracy and macro-F1 mean and sample standard deviation, as fractions (multiply by 100 for percentages). A one-run standard deviation is blank, not zero.
- `per_run_test.csv`: every seed's test metrics.
- `prepared/*/manifest.json` and `scaler.npz`: exact subject IDs, class/window counts, preprocessing and source hashes. The UCI scaler uses training-subject windows only.
- `runs/.../config.json`, `environment.json`, `history.json`, `train_complete.json`, `test_metrics.json`, and `test_predictions.csv`.
- `best.pt` and `last.pt` if storage permits; these can be large. Load only your own trusted checkpoint files.

The predictions include subject IDs so later uncertainty analysis can respect subject clustering. This package reports seed variability on a fixed subject split; it does not claim statistical significance or represent all possible subject splits. Final paper tables and figures must be generated from these new outputs, not the historical scores.

Downloads and preparation inspect labels for class coverage, but model fitting/selection uses only train/validation. Prepared test arrays exist on disk; they are not loaded by the training loop. Source-file and prepared-array hashes are recorded. Cached arrays are checked on reuse; delete a prepared cache deliberately if replacing its raw source data.

## Other devices

Use `--device cuda` on an NVIDIA machine or Colab and `--device cpu` for CPU execution. `--device auto` chooses CUDA, then MPS, then CPU. Defaults are intentionally conservative; no hardware speed claim is made.

## Validation performed

Run `python -m unittest -v test_revision.py`. The tests cover every architecture's forward/backward pass, exact v2 parameter counts, subject-disjoint partitioning, discontinuity-safe windows, conflicting sensor keys, interrupted-training resume, and train/test isolation with synthetic data. These checks are not dataset accuracy experiments and do not establish MPS compatibility on a real Mac.

Real dataset preparation was also exercised on CPU using the defaults. WISDM produced 33,192 training, 8,191 validation, and 8,851 test windows; UCI-HAR produced 5,800 training, 1,552 validation, and 2,947 official test windows. Subject provenance and class coverage were checked for all three partitions. These are preprocessing counts, not model accuracy results. The conservative timestamp-continuity rule reduces WISDM window counts relative to the old notebooks. Missing activities for individual subjects after exact sensor alignment are recorded in the audit; every partition must still cover all classes.

## Sources

- Original implementations: the six notebooks in this repository.
- [WISDM dataset](https://archive.ics.uci.edu/dataset/507/wisdm+smartphone+and+smartwatch+activity+and+biometrics+dataset), Gary Weiss, 2019, DOI 10.24432/C5HK59; CC BY 4.0.
- [UCI HAR dataset](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones), Anguita et al.; cite its original study in the paper.
- [PyTorch MPS documentation](https://docs.pytorch.org/docs/stable/notes/mps.html).
