"""
MIT-BIH Arrhythmia (PhysioNet WFDB) — V2: 1D CNN + SMOTE + Class Weights

이 스크립트는 raw WFDB (.dat/.hea/.atr) 원본만 사용합니다.

동작 요약
1) RECORDS 목록의 기록들을 읽어 `.atr` 어노테이션의 beat 위치(=R-peak 위치로 사용)를 기준으로
   고정 윈도우 길이 WINDOW(기본 187)만큼 signal을 잘라 heartbeat 샘플을 만듭니다.
2) DS1(Train) / DS2(Test) 환자 단위 분할을 사용합니다.
3) 학습셋에서만 SMOTE를 적용해 클래스 불균형을 완화합니다.
   - SMOTE는 2D 입력이 필요하므로 (N, WINDOW)로 flatten 후 SMOTE → (N_res, WINDOW) 복원
   - 다시 1D CNN 입력 형태 (N_res, 1, WINDOW)로 reshape 합니다.
4) CrossEntropyLoss에 class weights를 넣어 minority class 오차를 더 강하게 penalize 합니다.
5) 10 epoch 학습 후 test accuracy, confusion matrix, classification report를 출력합니다.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from imblearn.over_sampling import SMOTE
from sklearn.metrics import classification_report, confusion_matrix
from torch.utils.data import DataLoader, TensorDataset

try:
    import wfdb
except ImportError as e:
    raise SystemExit(
        "wfdb 패키지가 필요합니다. 설치: pip install wfdb\n" + str(e)
    ) from e


# -----------------------------
# Config (요구사항 기반)
# -----------------------------
WINDOW_LEN = 187  # V1과 동일하게 187로 고정 (FC input shape가 안정적)
NUM_CLASSES = 5
BATCH_SIZE = 64
LEARNING_RATE = 0.001
NUM_EPOCHS = 10
RANDOM_SEED = 42


# 표준 inter-patient 분할 (MIT-BIH 관례: DS1=학습, DS2=테스트)
DS1 = [
    "101", "106", "108", "109", "112", "114", "115", "116", "118", "119", "122", "124",
    "201", "203", "205", "207", "208", "209", "215", "220", "223", "230",
]
DS2 = [
    "100", "103", "105", "111", "113", "117", "121", "123", "200", "202", "210", "212",
    "213", "214", "219", "221", "222", "228", "231", "232", "233", "234",
]


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def find_mitdb_root(start: Path) -> Path | None:
    """RECORDS 파일이 있는 mitdb 루트를 찾아 반환합니다."""
    if (start / "RECORDS").is_file():
        return start
    for cand in start.rglob("RECORDS"):
        if cand.is_file():
            return cand.parent
    for p in start.parents:
        if (p / "RECORDS").is_file():
            return p
    return None


def symbol_to_aami_class(sym: str) -> int | None:
    """
    MIT-BIH atr symbol -> AAMI 5-class mapping

    0: N (N, L, R, e, j)
    1: S (A, a, J, S)
    2: V (V, E)
    3: F (F)
    4: Q (/ , f, Q, P, u, t)
    """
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
    # unknown symbol: 건너뜀
    return None


def normalize_beat(seg: np.ndarray) -> np.ndarray:
    """각 heartbeat window을 min-max 정규화해 스케일 차이를 줄입니다."""
    seg = seg.astype(np.float64)
    mn, mx = seg.min(), seg.max()
    if mx - mn < 1e-8:
        return np.zeros_like(seg, dtype=np.float32)
    return ((seg - mn) / (mx - mn)).astype(np.float32)


def extract_beats_from_record(record_name: str, record_dir: Path) -> tuple[np.ndarray, np.ndarray]:
    """
    `.atr`의 beat 위치(=R-peak 위치로 사용)에 centering하여 고정 길이 WINDOW_LEN만큼 신호를 추출합니다.

    반환:
      X: (N, WINDOW_LEN) float32
      y: (N,) int64  (0..4)
    """
    half_before = WINDOW_LEN // 2
    half_after = WINDOW_LEN - half_before - 1

    record_path = str(record_dir / record_name)  # record_name에 디렉토리 포함

    rec = wfdb.rdrecord(record_path, channels=[0])  # 보통 0번 채널이 ML-II
    sig = rec.p_signal[:, 0].astype(np.float64)

    ann = wfdb.rdann(record_path, "atr")
    if len(ann.sample) == 0:
        return np.empty((0, WINDOW_LEN), dtype=np.float32), np.empty((0,), dtype=np.int64)

    xs: list[np.ndarray] = []
    ys: list[int] = []

    # ann.sample: beat 위치 인덱스
    for pos, sym in zip(ann.sample, ann.symbol):
        cls = symbol_to_aami_class(str(sym))
        if cls is None:
            continue
        start = int(pos) - half_before
        end = int(pos) + half_after + 1
        if start < 0 or end > len(sig):
            continue
        seg = sig[start:end]
        if seg.shape[0] != WINDOW_LEN:
            continue
        xs.append(normalize_beat(seg))
        ys.append(cls)

    if not xs:
        return np.empty((0, WINDOW_LEN), dtype=np.float32), np.empty((0,), dtype=np.int64)

    X = np.stack(xs, axis=0).astype(np.float32)  # (N, WINDOW_LEN)
    y = np.asarray(ys, dtype=np.int64)
    return X, y


def read_records_list(record_root: Path) -> list[str]:
    records_path = record_root / "RECORDS"
    lines = records_path.read_text(encoding="utf-8", errors="ignore").splitlines()
    out = []
    for ln in lines:
        ln = ln.strip()
        if not ln or ln.startswith("#"):
            continue
        out.append(ln)
    return out


def extract_split_beats(record_root: Path, split_records: list[str]) -> tuple[np.ndarray, np.ndarray]:
    X_all: list[np.ndarray] = []
    y_all: list[np.ndarray] = []

    for r in split_records:
        try:
            X, y = extract_beats_from_record(r, record_root)
        except FileNotFoundError:
            # 해당 기록의 파일이 로컬에 없으면 건너뜀
            continue
        except Exception as e:
            print(f"[경고] 기록 {r} 처리 중 오류: {e}", file=sys.stderr)
            continue
        if len(y) == 0:
            continue
        X_all.append(X)
        y_all.append(y)

    if not y_all:
        return np.empty((0, WINDOW_LEN), dtype=np.float32), np.empty((0,), dtype=np.int64)

    X_cat = np.concatenate(X_all, axis=0).astype(np.float32)
    y_cat = np.concatenate(y_all, axis=0).astype(np.int64)
    return X_cat, y_cat


class ECG1DCNN(nn.Module):
    """V1과 같은 직관적인 1D CNN 구조(Conv1d/ReLU/MaxPool/Linear)."""

    def __init__(self, num_classes: int = NUM_CLASSES, window_len: int = WINDOW_LEN) -> None:
        super().__init__()
        self.conv1 = nn.Conv1d(1, 32, kernel_size=5, padding=2)
        self.pool1 = nn.MaxPool1d(kernel_size=2)
        self.conv2 = nn.Conv1d(32, 64, kernel_size=5, padding=2)
        self.pool2 = nn.MaxPool1d(kernel_size=2)

        # FC input dim을 window_len으로부터 계산 (window_len 바뀌어도 안전)
        with torch.no_grad():
            dummy = torch.zeros(1, 1, window_len)
            feat = self._forward_features(dummy)
            in_features = feat.shape[1] * feat.shape[2]
        self.fc = nn.Linear(in_features, num_classes)

    def _forward_features(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv1(x)
        x = torch.relu(x)
        x = self.pool1(x)
        x = self.conv2(x)
        x = torch.relu(x)
        x = self.pool2(x)
        return x

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, 1, WINDOW_LEN)
        x = self._forward_features(x)
        x = torch.flatten(x, start_dim=1)
        x = self.fc(x)
        return x


def train_one_epoch(model: nn.Module, loader: DataLoader, criterion: nn.Module, optimizer: torch.optim.Optimizer, device: torch.device) -> float:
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
def evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> tuple[float, np.ndarray, np.ndarray]:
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

    script_dir = Path(__file__).resolve().parent

    mitdb_dir_env = os.environ.get("MITDB_DIR", "").strip()
    if mitdb_dir_env:
        record_root = Path(mitdb_dir_env)
    else:
        # 스크립트 주변에서 RECORDS를 찾아 mitdb 루트를 자동 탐색
        found = find_mitdb_root(script_dir)
        if found is None:
            raise FileNotFoundError(
                "RECORDS 파일을 찾지 못했습니다.\n"
                "환경변수 MITDB_DIR을 설정하거나, mit-bih-arrhythmia-database-1.0.0 폴더를 스크립트 근처에 두세요.\n"
                f"예: set MITDB_DIR={script_dir / 'mit-bih-arrhythmia-database-1.0.0' / 'mit-bih-arrhythmia-database-1.0.0'}"
            )
        record_root = found

    record_root = record_root.resolve()
    print(f"MITDB root: {record_root}")

    # RECORDS 목록으로부터 환자 단위 분할 기록 ID 세팅
    records_all = read_records_list(record_root)
    train_records = [r for r in DS1 if r in records_all]
    test_records = [r for r in DS2 if r in records_all]
    if not train_records or not test_records:
        raise RuntimeError(
            "DS1/DS2 분할을 위한 기록 ID가 RECORDS에 충분히 없습니다. "
            "로컬에 .dat/.hea가 더 있는지 확인하거나 MITDB_DIR을 올바르게 지정하세요."
        )

    # 추출 결과 캐시 (재실행 속도)
    cache_path = script_dir / f"mitbih_beats_cache_window{WINDOW_LEN}.npz"
    if cache_path.is_file():
        cache = np.load(cache_path, allow_pickle=False)
        X_train_raw = cache["X_train_raw"]
        y_train_raw = cache["y_train_raw"]
        X_test_raw = cache["X_test_raw"]
        y_test_raw = cache["y_test_raw"]
        print(f"Cache loaded: {cache_path.name}")
    else:
        print("WFDB에서 heartbeat 추출 중... (첫 실행은 시간이 걸릴 수 있음)")
        X_train_raw, y_train_raw = extract_split_beats(record_root, train_records)
        X_test_raw, y_test_raw = extract_split_beats(record_root, test_records)
        print(f"Train raw samples: {len(y_train_raw)}, Test raw samples: {len(y_test_raw)}")
        if len(y_train_raw) == 0 or len(y_test_raw) == 0:
            raise RuntimeError(
                "학습 또는 테스트 박이 0개입니다. "
                "로컬에 필요한 .dat/.hea/.atr 파일이 제대로 있는지 확인하세요."
            )
        np.savez_compressed(
            cache_path,
            X_train_raw=X_train_raw,
            y_train_raw=y_train_raw,
            X_test_raw=X_test_raw,
            y_test_raw=y_test_raw,
        )
        print(f"Cache saved: {cache_path.name}")

    # -----------------------------
    # 1) SMOTE (학습셋만)
    # -----------------------------
    # SMOTE는 2D 입력을 요구: (N, features)
    # 여기서는 features = WINDOW_LEN 이므로 X_train_raw 자체가 (N, WINDOW_LEN) 형태입니다.
    X_train_flat = X_train_raw  # (N_train, WINDOW_LEN)
    y_train = y_train_raw

    counts = np.bincount(y_train, minlength=NUM_CLASSES).astype(np.int64)
    min_count_pos = counts[counts > 0].min() if np.any(counts > 0) else 0
    if min_count_pos < 2:
        raise RuntimeError(
            "SMOTE를 적용하기 위해서는 각 클래스에 최소 2개 이상의 샘플이 필요합니다. "
            f"현재 학습셋 클래스 카운트: {counts}. "
            "로컬에 더 많은 기록이 있는지 확인하거나 WINDOW_LEN을 바꾸는 것을 고려하세요."
        )

    # k_neighbors는 minority class 샘플 수보다 작아야 안전합니다.
    k_neighbors = int(min(5, min_count_pos - 1))
    k_neighbors = max(k_neighbors, 1)
    print(f"SMOTE: k_neighbors={k_neighbors}, class counts(before)={counts.tolist()}")

    smote = SMOTE(random_state=RANDOM_SEED, k_neighbors=k_neighbors)
    X_train_smote, y_train_smote = smote.fit_resample(X_train_flat, y_train)

    counts_after = np.bincount(y_train_smote, minlength=NUM_CLASSES).astype(np.int64)
    print(f"SMOTE class counts(after)={counts_after.tolist()}")

    # -----------------------------
    # 2) Class Weights (가중 손실)
    # -----------------------------
    # 요구사항: 원본(또는 SMOTE 이후) 학습 분포 기반.
    # 여기서는 "원본 학습 분포" 기반으로 minority를 더 강하게 penalize 합니다.
    total = counts.sum()
    class_weights = np.zeros(NUM_CLASSES, dtype=np.float32)
    for c in range(NUM_CLASSES):
        if counts[c] > 0:
            class_weights[c] = total / (NUM_CLASSES * counts[c])
        else:
            class_weights[c] = 0.0
    class_weights_tensor = torch.tensor(class_weights, dtype=torch.float32, device=device)
    print(f"Class weights (from original train): {class_weights.tolist()}")

    # -----------------------------
    # 3) TensorDataset/DataLoader
    # -----------------------------
    # CNN 입력 형태: (batch, channels, sequence_length)
    # 여기서는 channel=1, sequence_length=WINDOW_LEN
    X_train_cnn = X_train_smote.reshape(-1, 1, WINDOW_LEN).astype(np.float32)
    y_train_cnn = y_train_smote.astype(np.int64)

    X_test_cnn = X_test_raw.reshape(-1, 1, WINDOW_LEN).astype(np.float32)
    y_test_cnn = y_test_raw.astype(np.int64)

    train_ds = TensorDataset(torch.from_numpy(X_train_cnn), torch.from_numpy(y_train_cnn))
    test_ds = TensorDataset(torch.from_numpy(X_test_cnn), torch.from_numpy(y_test_cnn))

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, drop_last=False)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False, drop_last=False)

    # -----------------------------
    # 4) Model / Optim / Loss
    # -----------------------------
    model = ECG1DCNN(num_classes=NUM_CLASSES, window_len=WINDOW_LEN).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights_tensor)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    # -----------------------------
    # 5) Training (10 epoch 고정)
    # -----------------------------
    for epoch in range(1, NUM_EPOCHS + 1):
        train_loss = train_one_epoch(model, train_loader, criterion, optimizer, device)
        print(f"Epoch [{epoch}/{NUM_EPOCHS}]  Train Loss: {train_loss:.4f}")

    # -----------------------------
    # 6) Evaluation (10 epoch 후)
    # -----------------------------
    test_acc, y_true, y_pred = evaluate(model, test_loader, device)
    print(f"\nTest Accuracy (after {NUM_EPOCHS} epochs): {test_acc * 100:.2f}%")

    # Confusion Matrix / Classification Report (요구사항: 클래스 불균형 영향 확인)
    print("\n--- Confusion Matrix (rows=true, cols=predicted) ---")
    cm = confusion_matrix(y_true, y_pred, labels=list(range(NUM_CLASSES)))
    print(cm)

    print("\n--- Classification Report ---")
    target_names = ["N", "S", "V", "F", "Q"]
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

