"""Leakage-safe CUDA evaluation of SETransformer and MS-CNN-SETransformer on UCI-HAR.

Runs, in one command:
  * explicit subject-disjoint train/validation/test partitioning;
  * SETransformer and the gyroscope-enabled multi-scale model, with paired seeds;
  * per-seed accuracy/macro-F1 and mean +/- sample standard deviation;
  * paired differences and, with --paired-test, an exact paired permutation test;
  * clean, Gaussian-noise, missing-channel, and window-size robustness evaluations;
  * optional independently collected six-channel data as an additional held-out test.

The downloaded UCI-HAR train/test files already use disjoint subjects. This script
never randomly mixes the official train and test windows. Held-out subjects are
selected once for robustness; no model is re-tuned per distortion.

Before using any work, run --check-only. Typical full run, on Linux or Windows:
    python har_validation.py --output-dir results

With an independently collected dataset:
    python har_validation.py --own-data path/to/own_har_dataset.npz --output-dir results

Own-data NPZ contract: X (N, 128, 6), y (N,), subjects (N,). Channel order is
body accelerometer xyz followed by body gyroscope xyz, in UCI-HAR physical units;
labels 0..5 are walking, upstairs, downstairs, sitting, standing, laying. Every
own-data subject must be disjoint from all 30 UCI-HAR subjects, and no own-data
window can be used for training, validation, model selection, or normalization.

Requirements: numpy, scikit-learn, and a CUDA-enabled PyTorch installation.
This script saves metrics and predictions but never invents results. No raw sensor
recordings are collected by this code: primary-data collection remains a separate,
optional human data-collection task. Obtain informed consent before collecting.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import platform
import random
import sys
import time
import urllib.request
import zipfile
from contextlib import nullcontext
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

# Make third-party imports fail with a useful installation command, rather than
# silently changing the requested experiment or pretending that CPU is CUDA.
try:
    import torch
    from sklearn.metrics import accuracy_score, f1_score
    from sklearn.preprocessing import StandardScaler
    from torch import nn
    from torch.utils.data import DataLoader, Dataset
except ImportError as exc:  # pragma: no cover - depends on the execution machine
    raise SystemExit(
        f"Missing dependency: {exc.name}. Install CUDA-enabled PyTorch, then "
        "run: python -m pip install numpy scikit-learn"
    ) from exc


DATA_URL = (
    "https://archive.ics.uci.edu/ml/machine-learning-databases/00240/"
    "UCI%20HAR%20Dataset.zip"
)
ACTIVITIES = (
    "walking",
    "walking_upstairs",
    "walking_downstairs",
    "sitting",
    "standing",
    "laying",
)
CHANNELS = (
    "body_acc_x",
    "body_acc_y",
    "body_acc_z",
    "body_gyro_x",
    "body_gyro_y",
    "body_gyro_z",
)
DEFAULT_VAL_SUBJECTS = (2, 4, 9, 10)  # Selected once from official train subjects.
DEFAULT_SEEDS = (42, 43, 44, 45, 46)
WINDOW_SIZES = (128, 96, 64, 32)  # Each takes centered samples, never resamples.


@dataclass(frozen=True)
class ExperimentConfig:
    epochs: int = 100
    patience: int = 15
    batch_size: int = 128
    learning_rate: float = 3e-4
    weight_decay: float = 1e-4
    num_workers: int = 2
    d_model: int = 128
    nhead: int = 4
    layers: int = 3
    baseline_layers: int = 2
    dropout: float = 0.2
    noise_levels: tuple[float, ...] = (0.05, 0.10, 0.20)


@dataclass(frozen=True)
class FitResult:
    seed: int
    model: str
    epochs_ran: int
    best_epoch: int
    validation_accuracy: float
    validation_macro_f1: float
    final_test_accuracy: float
    final_test_macro_f1: float
    train_subjects: tuple[int, ...]
    validation_subjects: tuple[int, ...]
    test_subjects: tuple[int, ...]
    training_batch_norm_rows_seen: int


@dataclass(frozen=True)
class RobustnessScore:
    seed: int
    model: str
    condition: str
    accuracy: float
    macro_f1: float
    n_samples: int


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, default=Path("data"), help="Download/cache directory.")
    parser.add_argument("--output-dir", type=Path, default=Path("results"), help="New/empty results directory.")
    parser.add_argument("--seeds", type=int, nargs="+", default=list(DEFAULT_SEEDS))
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--device", default="cuda", help="Use cuda (default), e.g. cuda:0. No silent CPU fallback.")
    parser.add_argument("--allow-cpu", action="store_true", help="Explicitly permit a slow CPU smoke/debug run.")
    parser.add_argument("--deterministic", action="store_true", help="Prefer deterministic CUDA kernels; may reduce speed.")
    parser.add_argument("--no-augment", action="store_true", help="Disable the noise/scale augmentation used during training.")
    parser.add_argument("--noise-levels", type=float, nargs="+", default=list(ExperimentConfig.noise_levels))
    parser.add_argument("--window-sizes", type=int, nargs="+", default=list(WINDOW_SIZES))
    parser.add_argument("--skip-robustness", action="store_true", help="Only baseline comparisons and clean multi-seed metrics.")
    parser.add_argument("--own-data", type=Path, help="Optional independent labeled NPZ; see module docstring.")
    parser.add_argument("--paired-test", action="store_true", help="Exact paired permutation test on per-seed score differences.")
    parser.add_argument("--check-only", action="store_true", help="Validate data, CUDA, splits, and model shapes; do not train.")
    parser.add_argument("--force", action="store_true", help="Permit writing into an existing results directory.")
    return parser.parse_args()


def require_gpu(device_text: str, allow_cpu: bool) -> torch.device:
    device = torch.device(device_text)
    if device.type != "cuda":
        if not allow_cpu:
            raise SystemExit("Refusing non-CUDA execution. Remove --device or use --allow-cpu for a debug run.")
        return device
    if not torch.cuda.is_available():
        raise SystemExit(
            f"PyTorch {torch.__version__} has no usable CUDA device. Install the CUDA "
            "build matching your driver https://pytorch.org/get-started/locally/; "
            "or explicitly use --allow-cpu for a smoke test (not a substitute for CUDA results)."
        )
    try:
        torch.zeros(1, device=device)
    except (RuntimeError, AssertionError) as exc:
        raise SystemExit(f"CUDA device {device} could not be initialized: {exc}") from exc
    print(f"CUDA: {torch.cuda.get_device_name(device)} | PyTorch: {torch.__version__} | CUDA runtime: {torch.version.cuda}")
    return device


def prepare_output(path: Path, force: bool) -> None:
    if path.exists() and any(path.iterdir()) and not force:
        raise SystemExit(f"Output directory {path} is not empty. Choose a new directory or use --force.")
    path.mkdir(parents=True, exist_ok=True)
    for subdir in ("checkpoints", "predictions"):
        (path / subdir).mkdir(exist_ok=True)


def download_ucihar(data_dir: Path) -> Path:
    """Download once, solely to extract the original public subject partitions."""
    root = data_dir / "UCI HAR Dataset"
    if root.is_dir():
        return root
    data_dir.mkdir(parents=True, exist_ok=True)
    archive = data_dir / "UCI_HAR.zip"
    print(f"Downloading UCI-HAR to {archive} ...")
    with urllib.request.urlopen(DATA_URL, timeout=180) as response, archive.open("wb") as output:
        while chunk := response.read(1024 * 1024):
            output.write(chunk)
    with zipfile.ZipFile(archive) as bundle:
        names = set(bundle.namelist())
        expected = {f"UCI HAR Dataset/{split}/subject_{split}.txt" for split in ("train", "test")}
        if not expected.issubset(names):
            raise RuntimeError("Downloaded archive does not contain official UCI-HAR subject partitions.")
        extraction_root = data_dir.resolve()
        for name in names:
            target = (data_dir / name).resolve()
            if not target.is_relative_to(extraction_root) or Path(name).is_absolute():
                raise RuntimeError("Archive contains an unsafe extraction path.")
        bundle.extractall(data_dir)
    return root


def read_split(root: Path, split: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    inertial = root / split / "Inertial Signals"
    names = [
        *(f"body_acc_{axis}_{split}.txt" for axis in "xyz"),
        *(f"body_gyro_{axis}_{split}.txt" for axis in "xyz"),
    ]
    arrays = [np.loadtxt(inertial / name, dtype=np.float32) for name in names]
    x = np.stack(arrays, axis=-1)
    y = np.loadtxt(root / split / f"y_{split}.txt", dtype=np.int64) - 1
    subjects = np.loadtxt(root / split / f"subject_{split}.txt", dtype=np.int64)
    if x.ndim != 3 or x.shape[1:] != (128, 6) or not (len(x) == len(y) == len(subjects)):
        raise ValueError(f"Unexpected UCI-HAR {split} shapes: {x.shape}, {y.shape}, {subjects.shape}")
    if not np.isfinite(x).all():
        raise ValueError(f"Non-finite sensor values in official {split} data.")
    return x, y, subjects


def load_ucihar(root: Path) -> dict[str, np.ndarray]:
    train_x, train_y, train_subjects = read_split(root, "train")
    test_x, test_y, test_subjects = read_split(root, "test")
    if set(train_subjects) & set(test_subjects):
        raise ValueError("Official subject-disjoint partition check failed.")
    if set(train_y) != set(range(6)) or set(test_y) != set(range(6)):
        raise ValueError("All six activities must occur in both official splits.")
    print(f"Official train: {train_x.shape}, {len(set(train_subjects))} subjects")
    print(f"Official test:  {test_x.shape}, {len(set(test_subjects))} subjects")
    return {"train_x": train_x, "train_y": train_y, "train_subjects": train_subjects,
            "test_x": test_x, "test_y": test_y, "test_subjects": test_subjects}


def select_by_subjects(x: np.ndarray, y: np.ndarray, subjects: np.ndarray, chosen: Iterable[int]) -> tuple[np.ndarray, ...]:
    chosen = tuple(chosen)
    mask = np.isin(subjects, chosen)
    if chosen and set(subjects[mask]) != set(chosen):
        raise ValueError("A requested subject is absent.")
    return x[mask], y[mask], subjects[mask]


def train_validation_split(
    x: np.ndarray,
    y: np.ndarray,
    subjects: np.ndarray,
    val_subjects: Sequence[int],
) -> tuple[tuple[np.ndarray, ...], tuple[np.ndarray, ...]]:
    available = set(int(v) for v in subjects)
    if not set(val_subjects).issubset(available):
        raise ValueError("Validation subjects must be a frozen subset of official training subjects.")
    train_subjects = tuple(sorted(available - set(val_subjects)))
    if not train_subjects or not val_subjects or set(train_subjects) & set(val_subjects):
        raise ValueError("Training and validation subject sets must be nonempty and disjoint.")
    train = select_by_subjects(x, y, subjects, train_subjects)
    val = select_by_subjects(x, y, subjects, val_subjects)
    for part, values in (("train", train[1]), ("validation", val[1])):
        if set(values) != set(range(6)):
            raise ValueError(f"Every activity must be represented in {part} subjects.")
    return train, val


class TrainingNormalizer:
    """Reuse the notebook's flattened scaler, fit on training subjects ONLY."""

    def __init__(self):
        self.scaler = StandardScaler()

    def fit(self, x: np.ndarray) -> "TrainingNormalizer":
        if x.ndim != 3 or x.shape[2] != 6:
            raise ValueError("Scaler expects (N, T, 6) training windows.")
        self.scaler.fit(x.reshape(-1, 6))
        return self

    def transform(self, x: np.ndarray) -> np.ndarray:
        if x.ndim != 3 or x.shape[2] != 6:
            raise ValueError("Scaler expects (N, T, 6) sensor windows.")
        n, t, c = x.shape
        return self.scaler.transform(x.reshape(-1, c)).reshape(n, t, c).astype(np.float32)

    def serializable(self) -> dict:
        return {"center": self.scaler.mean_.tolist(), "scale": self.scaler.scale_.tolist()}


class SensorDataset(Dataset):
    def __init__(self, x: np.ndarray, y: np.ndarray, augment: bool):
        self.x = torch.from_numpy(np.ascontiguousarray(x))
        self.y = torch.from_numpy(np.asarray(y, dtype=np.int64))
        self.augment = augment

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        x = self.x[index].clone()
        if self.augment:
            # No temporal reversal: reversing a movement can change its label.
            x = x + 0.05 * torch.randn_like(x)
            x = x * (0.9 + 0.2 * torch.rand((), dtype=x.dtype))
        return x, self.y[index]


def make_loader(x: np.ndarray, y: np.ndarray, config: ExperimentConfig, device: torch.device, train: bool) -> DataLoader:
    generator = torch.Generator()
    if train:
        generator.manual_seed(7181)  # A fresh seed per fit is applied within fit_model.
    return DataLoader(
        SensorDataset(x, y, augment=train),
        batch_size=config.batch_size,
        shuffle=train,
        num_workers=config.num_workers,
        pin_memory=device.type == "cuda",
        persistent_workers=config.num_workers > 0,
        generator=generator,
    )


class SEBlock(nn.Module):
    def __init__(self, width: int, reduction: int = 16):
        super().__init__()
        self.excitation = nn.Sequential(
            nn.Linear(width, max(width // reduction, 4)),
            nn.ReLU(),
            nn.Linear(max(width // reduction, 4), width),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.excitation(x.mean(dim=1)).unsqueeze(1)


class TemporalAttentionPool(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.weights = nn.Linear(width, 64, bias=False)
        self.score = nn.Linear(64, 1, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        alpha = torch.softmax(self.score(torch.tanh(self.weights(x))), dim=1)
        return (x * alpha).sum(dim=1)


class SETransformer(nn.Module):
    """Independent baseline: raw xyz projection -> Transformer -> SE -> pool."""

    def __init__(self, config: ExperimentConfig):
        super().__init__()
        self.input_projection = nn.Linear(3, config.d_model)
        layer = nn.TransformerEncoderLayer(
            d_model=config.d_model,
            nhead=config.nhead,
            dim_feedforward=config.d_model * 4,
            dropout=0.1,
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(layer, num_layers=config.baseline_layers, enable_nested_tensor=False)
        self.se = SEBlock(config.d_model)
        self.pool = TemporalAttentionPool(config.d_model)
        self.classifier = nn.Linear(config.d_model, 6)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.input_projection(x[..., :3])
        x = self.transformer(x)
        return self.classifier(self.pool(self.se(x)))


class ResidualTransformerBlock(nn.Module):
    def __init__(self, config: ExperimentConfig):
        super().__init__()
        self.attention = nn.TransformerEncoderLayer(
            d_model=config.d_model,
            nhead=config.nhead,
            dim_feedforward=config.d_model * 4,
            dropout=0.0,
            batch_first=True,
            norm_first=True,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # norm_first=True in PyTorch already supplies pre-normalization and
        # residual paths. Do not add an extra norm/residual around this block.
        return self.attention(x)


class MultiScaleCNN(nn.Module):
    def __init__(self, config: ExperimentConfig):
        super().__init__()
        width = config.d_model

        def branch(kernel_size: int) -> nn.Sequential:
            return nn.Sequential(
                nn.Conv1d(6, width // 2, kernel_size, padding=kernel_size // 2),
                nn.BatchNorm1d(width // 2), nn.GELU(),
                nn.Conv1d(width // 2, width, kernel_size, padding=kernel_size // 2),
                nn.BatchNorm1d(width), nn.GELU(),
            )

        self.branches = nn.ModuleList([branch(k) for k in (3, 7, 15)])
        self.fusion = nn.Sequential(nn.Conv1d(3 * width, width, 1), nn.BatchNorm1d(width), nn.GELU())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.transpose(1, 2)
        return self.fusion(torch.cat([branch(x) for branch in self.branches], dim=1)).transpose(1, 2)


class MultiScaleSETransformer(nn.Module):
    """Proposed six-channel gyroscope-fused model."""

    def __init__(self, config: ExperimentConfig):
        super().__init__()
        self.cnn = MultiScaleCNN(config)
        self.blocks = nn.Sequential(*(ResidualTransformerBlock(config) for _ in range(config.layers)))
        self.se = SEBlock(config.d_model)
        self.pool = TemporalAttentionPool(config.d_model)
        self.classifier = nn.Sequential(nn.Dropout(config.dropout), nn.Linear(config.d_model, 6))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.pool(self.se(self.blocks(self.cnn(x)))))


def build_model(name: str, config: ExperimentConfig) -> nn.Module:
    if name == "setransformer":
        return SETransformer(config)
    if name == "ms_cnn_se_transformer":
        return MultiScaleSETransformer(config)
    raise ValueError(f"Unknown model: {name}")


def set_seed(seed: int, deterministic: bool) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = not deterministic
    torch.backends.cudnn.deterministic = deterministic
    if deterministic:
        torch.use_deterministic_algorithms(True, warn_only=True)


def use_amp(device: torch.device) -> bool:
    """Do not assume T4 supports bfloat16; derive the choice from the device."""
    return device.type == "cuda" and torch.cuda.is_bf16_supported()


def autocast_context(device: torch.device):
    return torch.autocast(device_type="cuda", dtype=torch.bfloat16) if use_amp(device) else nullcontext()


@torch.no_grad()
def predict(model: nn.Module, x: np.ndarray, config: ExperimentConfig, device: torch.device) -> np.ndarray:
    model.eval()
    predictions = []
    for start in range(0, len(x), config.batch_size):
        batch = torch.from_numpy(x[start:start + config.batch_size]).to(device, non_blocking=True)
        with autocast_context(device):
            predictions.append(model(batch).argmax(dim=1).cpu().numpy())
    return np.concatenate(predictions) if predictions else np.empty(0, dtype=np.int64)


def scores(y: np.ndarray, predictions: np.ndarray) -> tuple[float, float]:
    return float(accuracy_score(y, predictions)), float(f1_score(y, predictions, average="macro", zero_division=0))


def fit_model(
    name: str,
    seed: int,
    train: tuple[np.ndarray, ...],
    val: tuple[np.ndarray, ...],
    test: tuple[np.ndarray, np.ndarray],
    config: ExperimentConfig,
    device: torch.device,
    output_dir: Path,
    deterministic: bool,
    augment: bool,
) -> tuple[FitResult, nn.Module]:
    set_seed(seed, deterministic)
    train_x, train_y, train_subjects = train
    val_x, val_y, val_subjects = val
    train_loader = make_loader(train_x, train_y, config, device, train=augment)
    val_loader = make_loader(val_x, val_y, config, device, train=False)
    # DataLoader initializes its generator in its constructor; re-seeding here
    # makes every model's shuffling order paired under the same experiment seed.
    train_loader.generator.manual_seed(seed)
    if train_loader.num_workers > 0:
        # Materialize persistent workers now so they inherit seed+worker_id.
        # Re-seeding after their first fetch would not reset the loader iterator.
        next(iter(train_loader))
    model = build_model(name, config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=config.learning_rate,
        epochs=config.epochs,
        steps_per_epoch=len(train_loader),
        pct_start=0.1,
        anneal_strategy="cos",
    )
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    best_state = None
    best_epoch = 0
    best_val_accuracy = -math.inf
    best_val_f1 = -math.inf
    stale_epochs = 0
    started = time.monotonic()
    for epoch in range(config.epochs):
        model.train()
        for batch_x, batch_y in train_loader:
            batch_x = batch_x.to(device, non_blocking=True)
            batch_y = batch_y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with autocast_context(device):
                loss = criterion(model(batch_x), batch_y)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
        val_accuracy, val_f1 = scores(val_y, predict(model, val_x, config, device))
        if val_accuracy > best_val_accuracy:
            best_val_accuracy = val_accuracy
            best_val_f1 = val_f1
            best_epoch = epoch + 1
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            stale_epochs = 0
        else:
            stale_epochs += 1
        if (epoch + 1) % 10 == 0:
            print(f"  {name} seed={seed} epoch={epoch + 1:3d} val_acc={val_accuracy:.4f} best={best_val_accuracy:.4f}", flush=True)
        if stale_epochs >= config.patience:
            break
    if best_state is None:
        raise RuntimeError("Training produced no checkpoint.")
    model.load_state_dict(best_state)
    torch.save({"model": name, "seed": seed, "epoch": best_epoch,
                "state_dict": best_state, "config": asdict(config)}, output_dir / "checkpoints" / f"{name}_{seed}.pt")
    test_accuracy, test_f1 = scores(test[1], predict(model, test[0], config, device))
    params = sum(parameter.numel() for parameter in model.parameters())
    result = FitResult(
        seed=seed, model=name, epochs_ran=epoch + 1, best_epoch=best_epoch,
        validation_accuracy=best_val_accuracy, validation_macro_f1=best_val_f1,
        final_test_accuracy=test_accuracy, final_test_macro_f1=test_f1,
        train_subjects=tuple(sorted(int(v) for v in train_subjects)),
        validation_subjects=tuple(sorted(int(v) for v in val_subjects)),
        test_subjects=tuple(sorted(int(v) for v in test[2])),
        training_batch_norm_rows_seen=(epoch + 1) * len(train_loader),
    )
    print(f"  DONE {name} seed={seed}: test={test_accuracy:.4f}, macro-F1={test_f1:.4f}, "
          f"params={params:,}, fit={time.monotonic() - started:.1f}s", flush=True)
    del train_loader, val_loader, optimizer, scheduler
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return result, model


def leakage_report(data: dict[str, np.ndarray], val_subjects: Sequence[int]) -> dict:
    train_subjects = tuple(sorted(set(int(s) for s in data["train_subjects"]) - set(val_subjects)))
    test_subjects = tuple(sorted(int(s) for s in data["test_subjects"]))
    return {
        "official_train_and_test_subject_intersection": sorted(set(train_subjects) & set(test_subjects)),
        "validation_and_test_subject_intersection": sorted(set(val_subjects) & set(test_subjects)),
        "train_and_validation_subject_intersection": sorted(set(train_subjects) & set(val_subjects)),
        "official_windows_are_prewindowed": True,
        "overlapping_windows_randomly_split_by_this_script": False,
        "official_training_windows_used_for_fit": len(data["train_x"]) - int(np.isin(data["train_subjects"], val_subjects).sum()),
        "official_test_windows_used_for_training_or_checkpoint_selection": 0,
        "normalization": "StandardScaler fitted only on disjoint official-training subjects; identical transform reused for all evaluations.",
        "previous_pipeline_flattened_standard_scaler_reproduced": True,
        "note": (
            "The UCI-HAR dataset contains adjacent 50%-overlapping windows within a subject. "
            "Subject-disjoint partitioning prevents those from crossing train/test boundaries. "
            "This audit verifies identifiers and partition usage; it cannot establish whether an "
            "external source has duplicate recordings. The earlier WISDM random 75%-overlap split "
            "was not safe and its accuracy should not be treated as leak-free."
        ),
    }


def center_window(x: np.ndarray, size: int) -> np.ndarray:
    if size not in (32, 64, 96, 128):
        raise ValueError("Window size must be one of 32, 64, 96, 128.")
    start = (x.shape[1] - size) // 2
    return np.ascontiguousarray(x[:, start:start + size, :])


def saved_predict(model: nn.Module, x: np.ndarray, path: Path, config: ExperimentConfig, device: torch.device) -> np.ndarray:
    predictions = predict(model, x, config, device)
    np.save(path, predictions)
    return predictions


def robustness_evaluate(
    model_name: str,
    model: nn.Module,
    seed: int,
    test: tuple[np.ndarray, np.ndarray],
    own: tuple[np.ndarray, np.ndarray] | None,
    config: ExperimentConfig,
    device: torch.device,
    normalizer: TrainingNormalizer,
    output_dir: Path,
    noise_levels: Sequence[float] = ExperimentConfig.noise_levels,
    window_sizes: Sequence[int] = WINDOW_SIZES,
) -> list[RobustnessScore]:
    """Evaluate one frozen seed under every preregistered condition."""
    rows = []
    targets = [("official_test", test)]
    if own is not None:
        targets.append(("own_data", own))
    for target_name, (raw_x, y) in targets:
        clean_x = raw_x
        rng = np.random.default_rng(seed + 100000)  # Same corruption across models/datasets.
        for sigma in noise_levels:
            if sigma <= 0:
                raise ValueError("Noise levels must be positive.")
            noisy_x = clean_x + rng.normal(0.0, sigma, size=clean_x.shape).astype(np.float32)
            rows.append(score_robust_condition(model_name, model, seed, f"{target_name}:noise_{sigma:g}",
                                               noisy_x, y, config, device, output_dir))
        for removed in CHANNELS:
            index = CHANNELS.index(removed)
            zeroed_x = clean_x.copy()
            zeroed_x[..., index] = 0.0
            rows.append(score_robust_condition(model_name, model, seed, f"{target_name}:missing_{removed}",
                                               zeroed_x, y, config, device, output_dir))
        triplet_missing_x = clean_x.copy()
        triplet_missing_x[..., 3:] = 0.0
        rows.append(score_robust_condition(model_name, model, seed, f"{target_name}:missing_gyro_all",
                                           triplet_missing_x, y, config, device, output_dir))
        for window in window_sizes:
            cropped_x = normalizer.transform(center_window(raw_x, window))
            rows.append(score_robust_condition(model_name, model, seed, f"{target_name}:window_{window}",
                                               cropped_x, y, config, device, output_dir))
    return rows


def score_robust_condition(
    model_name: str,
    model: nn.Module,
    seed: int,
    condition: str,
    x: np.ndarray,
    y: np.ndarray,
    config: ExperimentConfig,
    device: torch.device,
    output_dir: Path,
) -> RobustnessScore:
    filename = f"{model_name}_{seed}_{condition.replace(':', '_')}.npy"
    predictions = saved_predict(model, x, output_dir / "predictions" / filename, config, device)
    accuracy, macro_f1 = scores(y, predictions)
    return RobustnessScore(seed, model_name, condition, accuracy, macro_f1, len(y))


def load_own_data(path: Path, official_subjects: set[int], normalizer: TrainingNormalizer) -> tuple[np.ndarray, np.ndarray, list[int]]:
    with np.load(path, allow_pickle=False) as bundle:
        if not {"X", "y", "subjects"}.issubset(bundle.files):
            raise ValueError("Own-data NPZ must contain X, y, and subjects arrays.")
        raw_x = bundle["X"].astype(np.float32)
        y = bundle["y"].astype(np.int64)
        subjects = bundle["subjects"]
    if raw_x.ndim != 3 or raw_x.shape[1:] != (128, 6):
        raise ValueError("Own-data X must have shape (N, 128, 6), with UCI-HAR channel order and units.")
    if len(raw_x) != len(y) or len(raw_x) != len(subjects) or len(raw_x) == 0:
        raise ValueError("Own-data X, y, subjects must have the same nonzero first dimension.")
    if not np.isfinite(raw_x).all() or not set(y).issubset(set(range(6))):
        raise ValueError("Own-data has non-finite X values or invalid labels.")
    try:
        own_subjects = set(int(value) for value in subjects)
    except (ValueError, TypeError) as exc:
        raise ValueError("Use integer subject identifiers that cannot collide with official IDs 1..30.") from exc
    if own_subjects & official_subjects:
        raise ValueError("Own-data subject identifiers must be disjoint from UCI-HAR IDs 1..30 (e.g. start at 1001).")
    if len(own_subjects) < 2:
        raise ValueError("Own-data evaluation must include at least two independently recorded subjects.")
    # y and subject IDs are used for input validation only. Raw window
    # fingerprints can detect exact duplicates against the official partitions;
    # identifiers alone cannot prove two collections are truly independent.
    own_subjects_report = sorted(own_subjects)
    del subjects
    cleaned = normalizer.transform(raw_x)
    return cleaned, y, own_subjects_report


def append_csv(path: Path, rows: Iterable[dict], fieldnames: Sequence[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def aggregate_results(fit_rows: list[FitResult], robustness_rows: list[RobustnessScore], seeds: Sequence[int], paired_test: bool) -> tuple[list[dict], list[dict], list[dict]]:
    summary = []
    for model_name in ("setransformer", "ms_cnn_se_transformer"):
        for metric in ("final_test_accuracy", "final_test_macro_f1"):
            values = np.array([getattr(row, metric) for row in fit_rows if row.model == model_name], dtype=float)
            summary.append({
                "model": model_name, "metric": metric, "n_seeds": len(values),
                "mean": values.mean(), "sample_std": values.std(ddof=1) if len(values) > 1 else None,
                "values": ";".join(f"{value:.8f}" for value in values),
                "seeds": ";".join(str(seed) for seed in seeds),
            })
    comparisons = []
    for metric in ("final_test_accuracy", "final_test_macro_f1"):
        baseline = np.array([getattr(row, metric) for row in fit_rows if row.model == "setransformer"])
        proposed = np.array([getattr(row, metric) for row in fit_rows if row.model == "ms_cnn_se_transformer"])
        differences = proposed - baseline
        comparison = {
            "metric": metric,
            "mean_paired_difference_proposed_minus_baseline": differences.mean(),
            "paired_difference_sample_std": differences.std(ddof=1) if len(differences) > 1 else None,
            "paired_permutation_test_performed": paired_test,
            "paired_permutation_p_value": None,
            "statistical_caution": "Five seeds are pilot-level evidence; use more seeds before strong significance claims.",
        }
        if paired_test:
            if not np.any(differences):
                comparison["paired_permutation_p_value"] = 1.0
            else:
                p_value = exact_paired_permutation_pvalue(differences)
                comparison["paired_permutation_p_value"] = p_value
        comparisons.append(comparison)
    robustness_summary = []
    conditions = sorted(set(row.condition for row in robustness_rows))
    for condition in conditions:
        for model_name in ("setransformer", "ms_cnn_se_transformer"):
            values = np.array([row.accuracy for row in robustness_rows if row.condition == condition and row.model == model_name])
            robustness_summary.append({
                "condition": condition, "model": model_name, "n_seeds": len(values),
                "mean_accuracy": values.mean(), "sample_std_accuracy": values.std(ddof=1) if len(values) > 1 else None,
            })
    return summary, comparisons, robustness_summary


def exact_paired_permutation_pvalue(differences: np.ndarray) -> float:
    """Two-sided exact sign-flip permutation test, with no normal approximation."""
    if len(differences) > 20:
        raise ValueError("Use a resampling test implementation for more than 20 seeds.")
    observed = abs(differences.mean())
    signs = np.array([[1.0 if (mask >> i) & 1 else -1.0 for i in range(len(differences))]
                      for mask in range(1 << len(differences))])
    permuted = np.abs((signs * differences).mean(axis=1))
    return float(np.mean(permuted >= observed - 1e-15))


def main() -> int:
    args = parse_args()
    if len(set(args.seeds)) != len(args.seeds) or not args.seeds or any(seed < 0 for seed in args.seeds):
        raise SystemExit("Seeds must be unique nonnegative integers.")
    if args.epochs < 1 or args.patience < 1 or args.batch_size < 1 or args.learning_rate <= 0 or args.num_workers < 0:
        raise SystemExit("Epochs/patience/batch size must be positive; learning rate > 0; workers >= 0.")
    for window in args.window_sizes:
        if window not in WINDOW_SIZES:
            raise SystemExit(f"Unsupported window {window}; supported: {WINDOW_SIZES}")
    if not args.noise_levels or any(sigma <= 0 for sigma in args.noise_levels):
        raise SystemExit("Noise levels must be positive standard deviations in normalized units.")
    if args.skip_robustness and args.own_data:
        raise SystemExit("--own-data requires robustness evaluation; remove --skip-robustness.")
    device = require_gpu(args.device, args.allow_cpu)
    prepare_output(args.output_dir, args.force)
    config = ExperimentConfig(
        epochs=args.epochs, patience=args.patience, batch_size=args.batch_size,
        learning_rate=args.learning_rate, num_workers=args.num_workers,
    )
    data = load_ucihar(download_ucihar(args.data_dir))
    train, val = train_validation_split(data["train_x"], data["train_y"], data["train_subjects"], DEFAULT_VAL_SUBJECTS)
    normalizer = TrainingNormalizer().fit(train[0])
    train = (normalizer.transform(train[0]), train[1], train[2])
    val = (normalizer.transform(val[0]), val[1], val[2])
    official_test = (data["test_x"], data["test_y"], data["test_subjects"])
    normalized_test = (normalizer.transform(official_test[0]), official_test[1], official_test[2])
    official_subjects = set(int(s) for s in np.concatenate((data["train_subjects"], data["test_subjects"])))
    own_result = load_own_data(args.own_data, official_subjects, normalizer) if args.own_data else None
    own = None if own_result is None else own_result[:2]
    audit = leakage_report(data, DEFAULT_VAL_SUBJECTS)
    audit.update({
        "seeds": args.seeds, "validation_subjects_frozen": list(DEFAULT_VAL_SUBJECTS),
        "train_subject_count": len(set(train[2])), "test_subject_count": len(official_test[2]),
        "normalizer_training_only_fit": normalizer.serializable(),
        "own_data_subjects": None if own_result is None else own_result[2],
        "own_data_path": None if args.own_data is None else str(args.own_data.resolve()),
        "data_collection_performed_by_this_script": False,
        "primary_data_requirement": "Unknown: obtain instructor's decision. Optional own-data evaluation does not itself collect data.",
    })
    with (args.output_dir / "data_leakage_audit.json").open("w", encoding="utf-8") as output:
        json.dump(audit, output, indent=2)
    with (args.output_dir / "run_config.json").open("w", encoding="utf-8") as output:
        json.dump({"config": asdict(config), "args": {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
                   "python": sys.version, "platform": platform.platform(), "torch": torch.__version__,
                   "numpy": np.__version__, "cuda_runtime": torch.version.cuda, "bf16_autocast": use_amp(device)}, output, indent=2)
    for name in ("setransformer", "ms_cnn_se_transformer"):
        model = build_model(name, config).to(device)
        with torch.no_grad():
            prediction = model(torch.from_numpy(val[0][:2]).to(device))
        if prediction.shape != (2, 6) or not torch.isfinite(prediction).all():
            raise RuntimeError(f"Smoke-test failed for {name}.")
        print(f"Model check: {name}, parameters={sum(p.numel() for p in model.parameters()):,}")
        del model, prediction
    print("Data check passed: all train/validation/test subject intersections are empty.")
    if args.check_only:
        print("--check-only complete: CUDA/models/data verified; no experimental result claimed.")
        return 0
    fit_rows = []
    robustness_rows = []
    for seed in args.seeds:
        for model_name in ("setransformer", "ms_cnn_se_transformer"):
            print(f"\nSTART {model_name}, seed={seed}", flush=True)
            result, model = fit_model(model_name, seed, train, val, normalized_test,
                                      config, device, args.output_dir, args.deterministic, not args.no_augment)
            fit_rows.append(result)
            clean_condition_name = "official_test:clean"
            clean_accuracy, clean_f1 = scores(official_test[1], saved_predict(
                model, normalized_test[0], args.output_dir / "predictions" / f"{model_name}_{seed}_{clean_condition_name.replace(':', '_')}.npy",
                config, device))
            robustness_rows.append(RobustnessScore(seed, model_name, clean_condition_name, clean_accuracy, clean_f1, len(official_test[1])))
            if own is not None:
                clean_accuracy, clean_f1 = scores(own[1], saved_predict(
                    model, own[0], args.output_dir / "predictions" / f"{model_name}_{seed}_own_data_clean.npy", config, device))
                robustness_rows.append(RobustnessScore(seed, model_name, "own_data:clean", clean_accuracy, clean_f1, len(own[1])))
            append_csv(args.output_dir / "per_seed_metrics.csv", (asdict(row) for row in fit_rows), list(asdict(fit_rows[0])))
            if not args.skip_robustness:
                robustness_rows.extend(robustness_evaluate(model_name, model, seed, normalized_test, own, config, device, normalizer, args.output_dir, args.noise_levels, args.window_sizes))
                append_csv(args.output_dir / "robustness_per_seed.csv", (asdict(row) for row in robustness_rows), list(asdict(robustness_rows[0])))
            del model
            if device.type == "cuda":
                torch.cuda.empty_cache()
    summary, comparisons, robustness_summary = aggregate_results(fit_rows, robustness_rows, args.seeds, args.paired_test)
    append_csv(args.output_dir / "statistical_summary.csv", summary, list(summary[0]))
    append_csv(args.output_dir / "baseline_comparison.csv", comparisons, list(comparisons[0]))
    if robustness_summary:
        append_csv(args.output_dir / "robustness_summary.csv", robustness_summary, list(robustness_summary[0]))
    print("\nRESULTS (mean +/- sample SD across seeds)")
    for row in summary:
        standard_deviation = "NA" if row["sample_std"] is None else f"{row['sample_std'] * 100:.2f}"
        print(f"{row['model']:24s} {row['metric']:25s} {row['mean'] * 100:.2f}% +/- "
              f"{standard_deviation} percentage points")
    print(f"\nSaved all metrics, audit, configuration, checkpoints, and predictions to {args.output_dir.resolve()}")
    return 0


if __name__ == "__main__":
    main()
