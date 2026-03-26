"""
MIT-BIH ECG classification from raw WFDB files (.dat/.hea/.atr) — 1D CNN baseline (AAMI 5-class).

- PhysioNet WFDB format: for each record ID in `RECORDS`, you need `NNN.dat`, `NNN.hea`, `NNN.atr`
- Uses ML-II lead only; extracts a 187-sample window centered at the annotation beat index (commonly used with 360 Hz data)
- AAMI 5-class mapping: N(0), S(1), V(2), F(3), Q(4)

Environment variables:
  MITDB_DIR: mitdb root directory that contains the WFDB `RECORDS` file (auto-discovered near the script if unset)
  MITBIH_DOWNLOAD=1: auto-download missing DS1/DS2 records from PhysioNet (slow, large download)
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import classification_report, confusion_matrix
from torch.utils.data import DataLoader, TensorDataset

try:
    import wfdb
except ImportError as e:
    raise SystemExit(
        "The `wfdb` package is required. Install with: pip install wfdb\n" + str(e)
    ) from e

from train_cnn_kaggle_csv import (
    BATCH_SIZE,
    ECG1DCNN,
    LEARNING_RATE,
    NUM_CLASSES,
    NUM_EPOCHS,
    evaluate_accuracy,
    set_seed,
    train_one_epoch,
)

RANDOM_SEED = 42

# Standard inter-patient split (DS1 train / DS2 test)
DS1 = [
    "101",
    "106",
    "108",
    "109",
    "112",
    "114",
    "115",
    "116",
    "118",
    "119",
    "122",
    "124",
    "201",
    "203",
    "205",
    "207",
    "208",
    "209",
    "215",
    "220",
    "223",
    "230",
]
DS2 = [
    "100",
    "103",
    "105",
    "111",
    "113",
    "117",
    "121",
    "123",
    "200",
    "202",
    "210",
    "212",
    "213",
    "214",
    "219",
    "221",
    "222",
    "228",
    "231",
    "232",
    "233",
    "234",
]

# 187 samples: 99 before R-peak + 87 after (inclusive) = 187
HALF_BEFORE = 99
HALF_AFTER = 87
WINDOW = HALF_BEFORE + HALF_AFTER + 1  # 187


def find_mitdb_root(start: Path) -> Path | None:
    """Find the mitdb root directory containing the `RECORDS` file."""
    if (start / "RECORDS").is_file():
        return start
    for cand in start.rglob("RECORDS"):
        if cand.is_file():
            return cand.parent
    for p in start.parents:
        if (p / "RECORDS").is_file():
            return p
    return None


def symbol_to_class(sym: str) -> int | None:
    """Map MIT-BIH annotation symbols to AAMI 5 classes. Returns None for unsupported symbols."""
    if sym in {"N", "L", "R", "e", "j"}:
        return 0
    if sym in {"A", "a", "J", "S"}:
        return 1
    if sym in {"V", "E"}:
        return 2
    if sym == "F":
        return 3
    if sym in {"/", "f", "Q", "P", "u", "t"}:
        return 4
    return None


def normalize_beat(seg: np.ndarray) -> np.ndarray:
    """Per-beat min-max normalization to [0, 1] (similar to common Kaggle preprocessing)."""
    seg = seg.astype(np.float64)
    mn, mx = seg.min(), seg.max()
    if mx - mn < 1e-8:
        return np.zeros_like(seg, dtype=np.float32)
    return ((seg - mn) / (mx - mn)).astype(np.float32)


def extract_beats_from_record(record_name: str, record_dir: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """
    Read ML-II from a single record and extract 187-sample windows centered at each annotated beat.
    Returns: X (N, 187), y (N,)
    """
    record_dir = Path(record_dir)
    # Local WFDB: if the path contains '.', wfdb may treat pn_dir as a PhysioNet URL.
    # Pass a full local base path (without extension) and do not set pn_dir.
    record_path = str(record_dir / record_name)
    rec = wfdb.rdrecord(record_path, channels=[0])
    sig = rec.p_signal[:, 0].astype(np.float64)
    ann = wfdb.rdann(record_path, "atr")

    xs: list[np.ndarray] = []
    ys: list[int] = []

    for pos, sym in zip(ann.sample, ann.symbol):
        cls = symbol_to_class(sym)
        if cls is None:
            continue
        start = int(pos) - HALF_BEFORE
        end = int(pos) + HALF_AFTER + 1
        if start < 0 or end > len(sig):
            continue
        seg = sig[start:end]
        if seg.shape[0] != WINDOW:
            continue
        xs.append(normalize_beat(seg))
        ys.append(cls)

    if not xs:
        return np.empty((0, WINDOW), dtype=np.float32), np.empty((0,), dtype=np.int64)
    return np.stack(xs, axis=0), np.asarray(ys, dtype=np.int64)


def list_record_ids_from_records_file(record_root: Path) -> list[str]:
    lines = (record_root / "RECORDS").read_text(encoding="utf-8", errors="ignore").splitlines()
    return [ln.strip() for ln in lines if ln.strip() and not ln.strip().startswith("#")]


def records_with_dat(record_root: Path, record_ids: list[str]) -> list[str]:
    return [r for r in record_ids if (record_root / f"{r}.dat").is_file()]


def maybe_download_missing(record_root: Path, wanted: list[str]) -> None:
    """Download missing records from PhysioNet only when MITBIH_DOWNLOAD=1 is set."""
    if os.environ.get("MITBIH_DOWNLOAD", "").strip() not in {"1", "true", "yes"}:
        return
    missing = [r for r in wanted if not (record_root / f"{r}.dat").is_file()]
    if not missing:
        return
    print(f"Downloading {len(missing)} record(s) from PhysioNet... (this may take a while)")
    wfdb.dl_database("mitdb", dl_dir=str(record_root), records=missing)


def build_datasets(
    record_root: Path,
) -> tuple[TensorDataset, TensorDataset]:
    record_ids = list_record_ids_from_records_file(record_root)
    have_dat = records_with_dat(record_root, record_ids)
    if not have_dat:
        raise FileNotFoundError(
            f"Missing signal files (.dat) under: {record_root}\n"
            "Download the full PhysioNet MIT-BIH Arrhythmia Database locally, or enable "
            "auto-download by setting MITBIH_DOWNLOAD=1."
        )

    want_ds = sorted(set(DS1 + DS2), key=int)
    maybe_download_missing(record_root, want_ds)
    have_dat = records_with_dat(record_root, record_ids)

    train_recs = [r for r in DS1 if r in have_dat]
    test_recs = [r for r in DS2 if r in have_dat]

    if not train_recs or not test_recs:
        print(
            "Warning: DS1/DS2 split cannot be enforced because one side is missing .dat files. "
            "Falling back to an 80/20 random split across the available records.",
            file=sys.stderr,
        )
        use = sorted(have_dat, key=int)
        rng = np.random.RandomState(RANDOM_SEED)
        rng.shuffle(use)
        n_train = max(1, int(0.8 * len(use)))
        train_recs, test_recs = use[:n_train], use[n_train:]
        if not test_recs:
            # If there's only one record, split at the beat level.
            X_all, y_all = np.empty((0, WINDOW), np.float32), np.empty((0,), np.int64)
            for r in use:
                x, y = extract_beats_from_record(r, record_root)
                X_all = np.vstack([X_all, x]) if X_all.size else x
                y_all = np.concatenate([y_all, y]) if y_all.size else y
            idx = np.arange(len(y_all))
            rng.shuffle(idx)
            n_tr = int(0.8 * len(idx))
            tr_i, te_i = idx[:n_tr], idx[n_tr:]
            X_tr, y_tr = X_all[tr_i], y_all[tr_i]
            X_te, y_te = X_all[te_i], y_all[te_i]
            X_tr = X_tr.reshape(-1, 1, WINDOW)
            X_te = X_te.reshape(-1, 1, WINDOW)
            return (
                TensorDataset(torch.from_numpy(X_tr), torch.from_numpy(y_tr)),
                TensorDataset(torch.from_numpy(X_te), torch.from_numpy(y_te)),
            )

    X_train, y_train = np.empty((0, WINDOW), np.float32), np.empty((0,), np.int64)
    X_test, y_test = np.empty((0, WINDOW), np.float32), np.empty((0,), np.int64)

    for r in train_recs:
        x, y = extract_beats_from_record(r, record_root)
        if len(y):
            X_train = np.vstack([X_train, x]) if X_train.size else x
            y_train = np.concatenate([y_train, y]) if y_train.size else y
    for r in test_recs:
        x, y = extract_beats_from_record(r, record_root)
        if len(y):
            X_test = np.vstack([X_test, x]) if X_test.size else x
            y_test = np.concatenate([y_test, y]) if y_test.size else y

    if len(y_train) == 0 or len(y_test) == 0:
        raise RuntimeError(
            "No beats were extracted for train or test. More records with .dat/.atr may be required. "
            "You can set MITBIH_DOWNLOAD=1 to download missing records."
        )

    X_train = X_train.reshape(-1, 1, WINDOW)
    X_test = X_test.reshape(-1, 1, WINDOW)
    return (
        TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train)),
        TensorDataset(torch.from_numpy(X_test), torch.from_numpy(y_test)),
    )


def main() -> None:
    set_seed(RANDOM_SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    script_dir = Path(__file__).resolve().parent
    env_root = os.environ.get("MITDB_DIR", "").strip()
    if env_root:
        record_root = Path(env_root)
    else:
        found = find_mitdb_root(script_dir)
        if found is None:
            raise FileNotFoundError(
                "Could not find a MIT-BIH (mitdb) directory containing the `RECORDS` file.\n"
                "Set the MITDB_DIR environment variable to the mitdb root path.\n"
                "Example (PowerShell):\n"
                "  $env:MITDB_DIR = (Resolve-Path './mit-bih-arrhythmia-database-1.0.0/mit-bih-arrhythmia-database-1.0.0').Path"
            )
        record_root = found

    record_root = record_root.resolve()
    print(f"MITDB root: {record_root}")

    train_ds, test_ds = build_datasets(record_root)
    print(f"Train samples: {len(train_ds)}, Test samples: {len(test_ds)}")

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False)

    model = ECG1DCNN(num_classes=NUM_CLASSES).to(device)
    criterion = torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    for epoch in range(1, NUM_EPOCHS + 1):
        train_loss = train_one_epoch(model, train_loader, criterion, optimizer, device)
        print(f"Epoch [{epoch}/{NUM_EPOCHS}]  Train Loss: {train_loss:.4f}")

    test_acc, y_true, y_pred = evaluate_accuracy(model, test_loader, device)
    print(f"\nTest Accuracy (after {NUM_EPOCHS} epochs): {test_acc * 100:.2f}%")

    print("\n--- Confusion Matrix (rows=true, cols=predicted) ---")
    cm = confusion_matrix(y_true, y_pred, labels=list(range(NUM_CLASSES)))
    print(cm)

    print("\n--- Classification Report ---")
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
