"""
MIT-BIH Arrhythmia Dataset — 1D CNN baseline (5-class ECG classification).

Place `mitbih_train.csv` and `mitbih_test.csv` in the same folder as this script,
or set DATA_DIR below.

Each row: columns 0..186 = signal (187 samples), column 187 = label (0..4).
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import classification_report, confusion_matrix
from torch.utils.data import DataLoader, TensorDataset

# -----------------------------------------------------------------------------
# Paths: CSV files (Kaggle-style MIT-BIH preprocessed splits)
# -----------------------------------------------------------------------------
REPO_ROOT = Path(__file__).resolve().parent
DATA_DIR = Path(os.environ.get("KAGGLE_CSV_DIR", str(REPO_ROOT / "data" / "kaggle"))).expanduser()
TRAIN_CSV = str(DATA_DIR / "mitbih_train.csv")
TEST_CSV = str(DATA_DIR / "mitbih_test.csv")

# Hyperparameters (fixed per requirements)
BATCH_SIZE = 64
LEARNING_RATE = 0.001
NUM_EPOCHS = 10
NUM_CLASSES = 5
RANDOM_SEED = 42


def set_seed(seed: int) -> None:
    """Reproducibility for PyTorch and NumPy."""
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_and_preprocess(train_path: str, test_path: str) -> tuple[TensorDataset, TensorDataset]:
    """
    Load CSV with pandas, split features / labels, reshape for Conv1d.

    Conv1d expects shape [batch, channels, sequence_length].
    Single-lead ECG → 1 channel; sequence length = 187.
    """
    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)

    # Last column is the integer label; all previous columns are the waveform
    X_train = train_df.iloc[:, :-1].values.astype(np.float32)
    y_train = train_df.iloc[:, -1].values.astype(np.int64)
    X_test = test_df.iloc[:, :-1].values.astype(np.float32)
    y_test = test_df.iloc[:, -1].values.astype(np.int64)

    # [N, 187] -> [N, 1, 187] : one channel, 187 time steps
    X_train = X_train.reshape(X_train.shape[0], 1, X_train.shape[1])
    X_test = X_test.reshape(X_test.shape[0], 1, X_test.shape[1])

    X_train_t = torch.from_numpy(X_train)
    y_train_t = torch.from_numpy(y_train)
    X_test_t = torch.from_numpy(X_test)
    y_test_t = torch.from_numpy(y_test)

    train_ds = TensorDataset(X_train_t, y_train_t)
    test_ds = TensorDataset(X_test_t, y_test_t)
    return train_ds, test_ds


class ECG1DCNN(nn.Module):
    """
    Minimal 1D CNN: Conv -> ReLU -> Pool, repeated, then a linear classifier.

    Shapes (187 samples): 187 -> pool -> 93 -> pool -> 46, with 64 channels.
    """

    def __init__(self, num_classes: int = 5) -> None:
        super().__init__()
        self.conv1 = nn.Conv1d(in_channels=1, out_channels=32, kernel_size=5, padding=2)
        self.pool1 = nn.MaxPool1d(kernel_size=2)
        self.conv2 = nn.Conv1d(in_channels=32, out_channels=64, kernel_size=5, padding=2)
        self.pool2 = nn.MaxPool1d(kernel_size=2)
        # After two pools: length 187 -> 93 -> 46 (floor division)
        self.fc = nn.Linear(64 * 46, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [batch, 1, 187]
        x = self.conv1(x)
        x = torch.relu(x)
        x = self.pool1(x)
        x = self.conv2(x)
        x = torch.relu(x)
        x = self.pool2(x)
        x = torch.flatten(x, start_dim=1)
        x = self.fc(x)
        return x


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> float:
    """Single training epoch; returns average loss."""
    model.train()
    running_loss = 0.0
    n_batches = 0
    for batch_x, batch_y in loader:
        batch_x = batch_x.to(device)
        batch_y = batch_y.to(device)

        optimizer.zero_grad()
        logits = model(batch_x)
        loss = criterion(logits, batch_y)
        loss.backward()
        optimizer.step()

        running_loss += loss.item()
        n_batches += 1
    return running_loss / max(n_batches, 1)


@torch.no_grad()
def evaluate_accuracy(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> tuple[float, np.ndarray, np.ndarray]:
    """Overall accuracy and stacked predictions / labels for sklearn metrics."""
    model.eval()
    correct = 0
    total = 0
    all_preds: list[np.ndarray] = []
    all_labels: list[np.ndarray] = []
    for batch_x, batch_y in loader:
        batch_x = batch_x.to(device)
        batch_y = batch_y.to(device)
        logits = model(batch_x)
        pred = logits.argmax(dim=1)
        correct += (pred == batch_y).sum().item()
        total += batch_y.size(0)
        all_preds.append(pred.cpu().numpy())
        all_labels.append(batch_y.cpu().numpy())
    acc = correct / max(total, 1)
    y_pred = np.concatenate(all_preds, axis=0)
    y_true = np.concatenate(all_labels, axis=0)
    return acc, y_true, y_pred


def main() -> None:
    set_seed(RANDOM_SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    if not os.path.isfile(TRAIN_CSV) or not os.path.isfile(TEST_CSV):
        raise FileNotFoundError(
            f"Expected CSV files:\n  {TRAIN_CSV}\n  {TEST_CSV}\n"
            "Download the MIT-BIH CSV splits from Kaggle and place them here."
        )

    train_ds, test_ds = load_and_preprocess(TRAIN_CSV, TEST_CSV)
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False)

    model = ECG1DCNN(num_classes=NUM_CLASSES).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    # Training: exactly 10 epochs, print train loss each epoch
    for epoch in range(1, NUM_EPOCHS + 1):
        train_loss = train_one_epoch(model, train_loader, criterion, optimizer, device)
        print(f"Epoch [{epoch}/{NUM_EPOCHS}]  Train Loss: {train_loss:.4f}")

    # Evaluation after 10 epochs: accuracy + confusion matrix + classification report
    test_acc, y_true, y_pred = evaluate_accuracy(model, test_loader, device)
    print(f"\nTest Accuracy (after {NUM_EPOCHS} epochs): {test_acc * 100:.2f}%")

    print("\n--- Confusion Matrix (rows=true, cols=predicted) ---")
    cm = confusion_matrix(y_true, y_pred, labels=list(range(NUM_CLASSES)))
    print(cm)

    print("\n--- Classification Report (per-class metrics; shows imbalance effects) ---")
    target_names = [f"class_{i}" for i in range(NUM_CLASSES)]
    print(
        classification_report(
            y_true,
            y_pred,
            labels=list(range(NUM_CLASSES)),
            target_names=target_names,
            digits=4,
        )
    )


if __name__ == "__main__":
    main()
