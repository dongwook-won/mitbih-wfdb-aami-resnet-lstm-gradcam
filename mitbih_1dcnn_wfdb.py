"""
MIT-BIH 원본 WFDB(.dat/.hea/.atr)만으로 5클래스 ECG 분류 — 1D CNN 베이스라인.

- PhysioNet 형식: `RECORDS` 목록의 기록 ID별로 `NNN.dat`, `NNN.hea`, `NNN.atr` 필요
- ML-II 리드만 사용, R-peak 기준 187샘플 윈도(360 Hz 기준 흔한 설정)
- AAMI 5클래스 매핑: N(0), S(1), V(2), F(3), Q(4) — Kaggle CSV와 동일한 심볼 묶음

환경변수:
  MITDB_DIR   : RECORDS 파일이 있는 mitdb 루트 폴더 (미설정 시 스크립트 기준 자동 탐색)
  MITBIH_DOWNLOAD=1 : .dat 없는 DS1/DS2 기록을 PhysioNet에서 자동 다운로드 (시간·용량 소요)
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
        "wfdb 패키지가 필요합니다. 설치: pip install wfdb\n" + str(e)
    ) from e

from mitbih_1dcnn_baseline import (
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

# 표준 inter-patient 분할 (DS1 학습 / DS2 테스트)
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

# 187 샘플: R-peak 앞 99 + 뒤 87 (포함) = 187
HALF_BEFORE = 99
HALF_AFTER = 87
WINDOW = HALF_BEFORE + HALF_AFTER + 1  # 187


def find_mitdb_root(start: Path) -> Path | None:
    """RECORDS 파일이 있는 mitdb 루트(스크립트 하위 또는 상위)."""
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
    """MIT-BIH atr 심볼 → 5클래스. 매핑 불가면 None (건너뜀)."""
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
    """박 단위 min-max [0, 1] (Kaggle 전처리와 유사한 스케일)."""
    seg = seg.astype(np.float64)
    mn, mx = seg.min(), seg.max()
    if mx - mn < 1e-8:
        return np.zeros_like(seg, dtype=np.float32)
    return ((seg - mn) / (mx - mn)).astype(np.float32)


def extract_beats_from_record(record_name: str, record_dir: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """
    한 기록에서 ML-II 신호를 읽고, atr 주석의 각 박에 대해 187샘플 윈도를 추출.
    반환: X (N, 187), y (N,)
    """
    record_dir = Path(record_dir)
    # 로컬 WFDB: 경로에 '.'가 있으면 pn_dir=... 가 PhysioNet URL로 오인될 수 있음 →
    # record_name에 디렉터리까지 합친 경로(확장자 없음)만 넘기고 pn_dir는 쓰지 않음.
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
    """MITBIH_DOWNLOAD=1 일 때만 PhysioNet에서 부족한 기록 다운로드."""
    if os.environ.get("MITBIH_DOWNLOAD", "").strip() not in {"1", "true", "yes"}:
        return
    missing = [r for r in wanted if not (record_root / f"{r}.dat").is_file()]
    if not missing:
        return
    print(f"PhysioNet에서 기록 {len(missing)}개 다운로드 중... (시간이 걸릴 수 있음)")
    wfdb.dl_database("mitdb", dl_dir=str(record_root), records=missing)


def build_datasets(
    record_root: Path,
) -> tuple[TensorDataset, TensorDataset]:
    record_ids = list_record_ids_from_records_file(record_root)
    have_dat = records_with_dat(record_root, record_ids)
    if not have_dat:
        raise FileNotFoundError(
            f"신호 파일(.dat)이 없습니다: {record_root}\n"
            "PhysioNet MIT-BIH Arrhythmia Database 전체를 받거나, "
            "환경변수 MITBIH_DOWNLOAD=1 로 자동 다운로드를 켜 보세요."
        )

    want_ds = sorted(set(DS1 + DS2), key=int)
    maybe_download_missing(record_root, want_ds)
    have_dat = records_with_dat(record_root, record_ids)

    train_recs = [r for r in DS1 if r in have_dat]
    test_recs = [r for r in DS2 if r in have_dat]

    if not train_recs or not test_recs:
        print(
            "경고: DS1/DS2 중 한쪽에 .dat가 없어 inter-patient 분할을 쓸 수 없습니다. "
            "가능한 모든 기록에서 박을 모은 뒤 80/20 무작위 분할합니다.",
            file=sys.stderr,
        )
        use = sorted(have_dat, key=int)
        rng = np.random.RandomState(RANDOM_SEED)
        rng.shuffle(use)
        n_train = max(1, int(0.8 * len(use)))
        train_recs, test_recs = use[:n_train], use[n_train:]
        if not test_recs:
            # 기록이 1개뿐이면 박 단위 분할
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
            "학습 또는 테스트 박이 0개입니다. .dat/.atr가 있는 기록이 더 필요합니다. "
            "MITBIH_DOWNLOAD=1 로 전체 기록을 받을 수 있습니다."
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
                "RECORDS 파일이 있는 MIT-BIH(mitdb) 폴더를 찾지 못했습니다.\n"
                "환경변수 MITDB_DIR 에 전체 경로를 지정하세요.\n"
                f"예: set MITDB_DIR={script_dir / 'mit-bih-arrhythmia-database-1.0.0' / 'mit-bih-arrhythmia-database-1.0.0'}"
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
