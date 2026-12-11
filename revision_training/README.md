# HAR paper revision: original experiment, corrected data separation

Use the **[nine Colab CUDA notebooks](colab_cuda/README.md)** for the current study. Each embeds its runner, fetches its verified prepared data, and saves results in your own Google Drive. Faryal runs 01–03, Amna 04–06, and Faryal 2 runs 07–09. There are three seeds per notebook, up to 100 epochs each, with no deadline cap.

The original WISDM task is retained: phone-based recognition over 18 activity classes using accelerometer/gyroscope fusion and the original full CNN–Transformer architecture/training pipeline. Evaluation is **within people and recordings**, using disjoint raw time blocks. It is not a claim about recognizing entirely new people or new recording sessions.

Raw rows in each participant/activity recording are divided chronologically into 64% train, 16% validation, 20% test. The first 80% therefore has an 80/20 train/validation subdivision. Generate the original 200-sample windows at stride 50 and drop every window crossing a role or activity boundary. Fit normalization on training windows only. Shared participants are intentional; shared raw samples between partitions are prohibited and checked.

Exact duplicate sensor records are removed before a one-to-one timestamp join, so copies of one physical reading cannot cross partitions or multiply through the sensor merge. Conflicting values at the same subject/timestamp fail for inspection. This source audit found 133,923 exact duplicate rows across the two sensor streams; duplicate removal and boundary purging explain why retained counts differ from the original random-window pipeline.

Actual WISDM window counts: **31,804 train / 5,727 validation / 7,845 test**, covering all 51 participants in each role. Counts are outputs of fixed raw-block rules, not targets selected by accuracy. The old 96.81% must not be reused: new scores must be measured under this corrected protocol.

The earlier unseen-person study and its checkpoints remain preserved under their old paths and repository history. Do not combine them with this study or reuse their trained weights. This new protocol was specified after validation-only diagnostics of earlier runs; it is a retrospective correction, not a preregistered experiment. Fresh fitting is required for the new partitions.

## Training settings

The original full-v2 recipe is restored: batch 128, AdamW with weight decay 1e-4, OneCycleLR maximum 3e-4 and 10% warmup, label smoothing 0.1, original noise/scaling/time-reversal augmentation, clipping at norm 1.0, max 100 epochs and validation-accuracy early-stopping patience 15. All controlled WISDM comparisons use the same examples and recipe. The baseline matches the paper’s stated architecture with disclosed assumptions; see [baseline verification](colab_cuda/BASELINE_VERIFICATION.md).

Before launching the whole study, you may run notebook 01 with `SEEDS=[42]` at the full settings and inspect its validation curves. Then restore `[42,43,44]`; the completed seed is retained and the other seeds continue. This is a setup check, not a reduced final seed count or epoch budget. The final collector still requires all 27 fits.

Training accuracy, validation accuracy, both loss definitions and learning rate are saved every epoch. Epoch-level recovery checkpoints support interrupted runs. No model is selected using test scores. Prediction files include subject IDs and raw timestamp bounds; final metrics reference the prediction and checkpoint checksums. The collector recomputes metrics from saved predictions and verifies that paired models evaluated exactly the same examples.

Mean and sample standard deviation are reported across three seeds. Participant-aware statistical significance is a separate post-training analysis; overlapping windows are not independent observations. Citations and manuscript wording still require the corresponding paper revisions.

## UCI-HAR

UCI-HAR remains a separate six-class, six-channel experiment. The official subject-disjoint test set is preserved. Validation subjects are taken only from the official training subjects. Counts are **5,800 train / 1,552 validation / 2,947 test**. Its protocol is reported separately from WISDM; it is not transfer learning.

## Command-line use

```bash
python -m pip install -r requirements.txt
python train_revision.py --smoke --device cuda
python train_revision.py --stage train --device cuda --suite core --resume
python train_revision.py --stage train --device cuda --suite full --resume
```

These commands prepare data from the original raw ZIPs if no matching prepared cache is supplied. The Colab notebooks use the faster GitHub release instead. Pass `--prepared-dir` for its extracted cache directory and `--output` for persistent results. `--device auto` also supports Apple MPS and CPU. This CLI defaults to the same batch 128 and within-person WISDM protocol.

After all planned experiments/settings are frozen, evaluate saved validation-selected checkpoints:

```bash
python train_revision.py --stage test --device cuda --suite full
python train_revision.py --dataset uci --stage train --device cuda --resume
python train_revision.py --dataset uci --stage test --device cuda
```

Do not change settings within an existing results directory. Old code/data versions are rejected rather than resumed. The old Mac notebook is an archived interface; use this CLI or the current Colab notebooks for the revised study.

## Validation

```bash
python -m unittest discover -s revision_training -p 'test_*.py' -v
python -m unittest discover -s revision_training/colab_cuda -p 'test_colab_package.py' -v
```

Run from the repository root after installation. `test_prepared_data.py` additionally checks local real-data caches when present; otherwise those optional checks skip. The Colab prepare stage independently verifies shipped cache checksums, dimensions, class coverage and actual sample separation. CPU tests do not replace checking CUDA with the notebook smoke cell or completing the scientific experiments.

## Data attribution

Prepared data: [original-scope v2 release](https://github.com/faruuu-19/Multi-Scale-CNN-Transformer-Fusion-with-Gyroscope-Integration-for-Human-Activity-Recognition/releases/tag/har-original-scope-v2). Gary Weiss (2019), WISDM, DOI https://doi.org/10.24432/C5HK59; Reyes-Ortiz et al. (2013), UCI HAR, DOI https://doi.org/10.24432/C54S4K. Both sources are CC BY 4.0. Alignment, raw-block partitioning, boundary-window removal and normalization-statistic generation are our documented transformations; original creators do not endorse this code or paper.
