"""
MIT-BIH Arrhythmia (PhysioNet WFDB) — V4: ResNet-1D + LSTM + RR-interval feature

목표
- V3에서 관측된 "arrhythmia 과다 예측(precision 저하)"를 줄이기 위해
  1) morphology(심장 박 모양) 특징: ResNet-1D
  2) intra-beat/temporal dynamics: LSTM(ResNet feature sequence over time)
  3) inter-beat context(직전 박과의 간격): RR interval(이전 R-peak 대비 간격)을 명시적으로 주입
  을 결합합니다.

핵심 요구사항(중요)
- AAMI inter-patient split(DS1/DS2)을 반드시 patient record ID 기준으로 강제합니다.
  같은 환자(record)의 박이 train과 test에 섞이면 데이터 누수(leakage)가 발생할 수 있습니다.
- SMOTE를 사용하지 않습니다.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import classification_report, confusion_matrix
from torch.utils.data import DataLoader, TensorDataset

try:
    import wfdb
except ImportError as e:
    raise SystemExit("wfdb 패키지가 필요합니다. 설치: pip install wfdb\n" + str(e)) from e


# -----------------------------
# Config
# -----------------------------
WINDOW_LEN = 187
NUM_CLASSES = 5
BATCH_SIZE = 64
LEARNING_RATE = 0.001
NUM_EPOCHS = 10
RANDOM_SEED = 42

# AAMI DS1/DS2 (요구사항 고정)
DS1 = [
    101, 106, 108, 109, 112, 114, 115, 116, 118, 119, 122, 124,
    201, 203, 205, 207, 208, 209, 215, 220, 223, 230,
]
DS2 = [
    100, 103, 104, 105, 111, 113, 117, 121, 123,
    200, 202, 210, 212, 213, 214, 219, 221, 222, 228, 231, 232, 233, 234,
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
    """MIT-BIH atr symbol -> AAMI 5-class mapping."""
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
    """각 heartbeat window을 min-max 정규화해 스케일 차이를 줄입니다."""
    seg = seg.astype(np.float64)
    mn, mx = seg.min(), seg.max()
    if mx - mn < 1e-8:
        return np.zeros_like(seg, dtype=np.float32)
    return ((seg - mn) / (mx - mn)).astype(np.float32)


def read_records_list(record_root: Path) -> list[str]:
    lines = (record_root / "RECORDS").read_text(encoding="utf-8", errors="ignore").splitlines()
    out: list[str] = []
    for ln in lines:
        ln = ln.strip()
        if not ln or ln.startswith("#"):
            continue
        out.append(ln)
    return out


def extract_beats_with_rr(record_name: str, record_root: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    record의 atr beat들을 바탕으로:
    - 각 beat: R-peak 위치(atr sample) 중심으로 WINDOW_LEN 고정 윈도우를 잘라 morphology 입력 생성
    - 각 beat의 RR interval: 직전 beat(R-peak)와의 거리(샘플 수 -> 초)

    반환:
      X: (N, WINDOW_LEN) float32
      y: (N,) int64  (0..4)
      rr: (N,) float32  (RR interval in seconds)
    """
    half_before = WINDOW_LEN // 2
    half_after = WINDOW_LEN - half_before - 1

    record_path = str(record_root / record_name)  # 확장자 없는 base + 디렉터리 포함

    rec = wfdb.rdrecord(record_path, channels=[0])
    sig = rec.p_signal[:, 0].astype(np.float64)

    ann = wfdb.rdann(record_path, "atr")
    positions = np.asarray(ann.sample, dtype=np.int64)
    symbols = list(ann.symbol)

    if len(positions) < 2:
        return (
            np.empty((0, WINDOW_LEN), dtype=np.float32),
            np.empty((0,), dtype=np.int64),
            np.empty((0,), dtype=np.float32),
        )

    # sampling rate (여기서 초 단위 RR을 만들기 위해 사용)
    # wfdb record의 fs는 보통 float(또는 리스트)로 존재합니다.
    try:
        fs = float(rec.fs)  # type: ignore[arg-type]
    except Exception:
        fs = 360.0  # fallback: MIT-BIH는 흔히 360Hz로 알려져 있음

    xs: list[np.ndarray] = []
    ys: list[int] = []
    rr_list: list[float] = []

    # RR은 "현재 beat i"와 "직전 beat i-1" 간 간격
    for i in range(1, len(positions)):
        pos = int(positions[i])
        prev_pos = int(positions[i - 1])
        rr_samples = pos - prev_pos
        if rr_samples <= 0:
            continue

        cls = symbol_to_aami_class(str(symbols[i]))
        if cls is None:
            continue

        start = pos - half_before
        end = pos + half_after + 1
        if start < 0 or end > len(sig):
            continue
        seg = sig[start:end]
        if seg.shape[0] != WINDOW_LEN:
            continue

        xs.append(normalize_beat(seg))
        ys.append(cls)
        rr_list.append(rr_samples / fs)  # seconds

    if not xs:
        return (
            np.empty((0, WINDOW_LEN), dtype=np.float32),
            np.empty((0,), dtype=np.int64),
            np.empty((0,), dtype=np.float32),
        )

    X = np.stack(xs, axis=0).astype(np.float32)
    y = np.asarray(ys, dtype=np.int64)
    rr = np.asarray(rr_list, dtype=np.float32)
    return X, y, rr


def extract_split(record_root: Path, split_records: list[int]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    records_all = set(read_records_list(record_root))
    split_names = [str(x) for x in split_records if str(x) in records_all]
    if not split_names:
        return (
            np.empty((0, WINDOW_LEN), dtype=np.float32),
            np.empty((0,), dtype=np.int64),
            np.empty((0,), dtype=np.float32),
        )

    X_all: list[np.ndarray] = []
    y_all: list[np.ndarray] = []
    rr_all: list[np.ndarray] = []

    for r in split_names:
        try:
            X, y, rr = extract_beats_with_rr(r, record_root)
        except FileNotFoundError:
            continue
        except Exception as e:
            print(f"[경고] 기록 {r} 처리 중 오류: {e}", file=sys.stderr)
            continue
        if len(y) == 0:
            continue
        X_all.append(X)
        y_all.append(y)
        rr_all.append(rr)

    if not y_all:
        return (
            np.empty((0, WINDOW_LEN), dtype=np.float32),
            np.empty((0,), dtype=np.int64),
            np.empty((0,), dtype=np.float32),
        )

    X_cat = np.concatenate(X_all, axis=0).astype(np.float32)
    y_cat = np.concatenate(y_all, axis=0).astype(np.int64)
    rr_cat = np.concatenate(rr_all, axis=0).astype(np.float32)
    return X_cat, y_cat, rr_cat


# -----------------------------
# ResNet-1D backbone (sequence output)
# -----------------------------
class ResidualBlock1D(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int = 5, stride: int = 1) -> None:
        super().__init__()
        padding = kernel_size // 2

        self.conv1 = nn.Conv1d(in_channels, out_channels, kernel_size=kernel_size, stride=stride, padding=padding, bias=False)
        self.bn1 = nn.BatchNorm1d(out_channels)
        self.conv2 = nn.Conv1d(out_channels, out_channels, kernel_size=kernel_size, stride=1, padding=padding, bias=False)
        self.bn2 = nn.BatchNorm1d(out_channels)
        self.relu = nn.ReLU(inplace=True)

        if in_channels != out_channels or stride != 1:
            self.skip = nn.Sequential(
                nn.Conv1d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm1d(out_channels),
            )
        else:
            self.skip = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = self.skip(x)

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)

        out = out + identity
        out = self.relu(out)
        return out


class ResNet1DBackbone(nn.Module):
    """
    ResNet-1D를 LSTM에 넣기 위해 'global pooling' 없이
    feature map의 시간축 길이(T')를 유지합니다.
    출력: (B, C, T')
    """

    def __init__(self, channels: int = 32) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(1, channels, kernel_size=7, padding=3, bias=False),
            nn.BatchNorm1d(channels),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=2),
        )
        self.layer1 = ResidualBlock1D(channels, channels, kernel_size=5, stride=1)
        self.layer2 = ResidualBlock1D(channels, channels, kernel_size=5, stride=1)
        self.layer3 = ResidualBlock1D(channels, channels, kernel_size=5, stride=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        return x


class CNN_LSTM_RR(nn.Module):
    """
    구성:
      ResNet-1D backbone -> (B,C,T') feature sequence
      LSTM: (B,T',C)로 변환 후 intra-beat temporal dynamics 학습
      RR interval: 스칼라 입력을 작은 FC로 변환 후 LSTM representation과 concat
      classifier: concat -> FC -> 5 classes

    RR interval은 V3에서의 false-positive를 줄이는 데 기여합니다.
    같은 형태학적 패턴이라도, 직전 박과의 간격(RR)이 비정상적인 rhythm이면
    모델이 더 신중하게(또는 반대로 확실하게) 분류할 수 있습니다.
    """

    def __init__(self, num_classes: int = NUM_CLASSES, channels: int = 32, lstm_hidden: int = 64) -> None:
        super().__init__()
        self.backbone = ResNet1DBackbone(channels=channels)
        self.lstm = nn.LSTM(
            input_size=channels,
            hidden_size=lstm_hidden,
            num_layers=1,
            batch_first=True,
            bidirectional=False,
        )

        self.rr_fc = nn.Sequential(
            nn.Linear(1, 16),
            nn.ReLU(inplace=True),
        )

        self.classifier = nn.Sequential(
            nn.Dropout(p=0.2),
            nn.Linear(lstm_hidden + 16, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.2),
            nn.Linear(64, num_classes),
        )

    def forward(self, x: torch.Tensor, rr: torch.Tensor) -> torch.Tensor:
        # x: (B,1,L) -> (B,C,T')
        feat = self.backbone(x)
        # (B,C,T') -> (B,T',C)
        feat_seq = feat.transpose(1, 2)

        # LSTM returns: output (B,T',hidden), h_n (num_layers,B,hidden)
        out_seq, (h_n, _) = self.lstm(feat_seq)
        # 마지막 hidden state 사용 (out_seq[:, -1, :] 와 동일한 의미)
        seq_repr = h_n[-1]  # (B, hidden)

        rr_embed = self.rr_fc(rr)  # rr: (B,1) -> (B,16)
        fused = torch.cat([seq_repr, rr_embed], dim=1)  # (B, hidden+16)
        logits = self.classifier(fused)
        return logits


# -----------------------------
# Train / Eval
# -----------------------------
def train_one_epoch(model: nn.Module, loader: DataLoader, criterion: nn.Module, optimizer: torch.optim.Optimizer, device: torch.device) -> float:
    model.train()
    running_loss = 0.0
    n_batches = 0

    for batch_x, batch_rr, batch_y in loader:
        batch_x = batch_x.to(device)
        batch_rr = batch_rr.to(device)
        batch_y = batch_y.to(device)

        optimizer.zero_grad()
        logits = model(batch_x, batch_rr)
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

    for batch_x, batch_rr, batch_y in loader:
        batch_x = batch_x.to(device)
        batch_rr = batch_rr.to(device)
        batch_y = batch_y.to(device)

        logits = model(batch_x, batch_rr)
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
        found = find_mitdb_root(script_dir)
        if found is None:
            raise FileNotFoundError(
                "RECORDS 파일을 찾지 못했습니다.\n"
                "환경변수 MITDB_DIR 또는 mit-bih-arrhythmia-database-1.0.0 폴더 위치를 확인하세요.\n"
                f"예: set MITDB_DIR={script_dir / 'mit-bih-arrhythmia-database-1.0.0' / 'mit-bih-arrhythmia-database-1.0.0'}"
            )
        record_root = found

    record_root = record_root.resolve()
    print(f"MITDB root: {record_root}")

    # -----------------------------
    # Extract + cache
    # -----------------------------
    cache_path = script_dir / f"mitbih_v4_cache_ds_window{WINDOW_LEN}.npz"
    if cache_path.is_file():
        cache = np.load(cache_path, allow_pickle=False)
        X_train_raw = cache["X_train_raw"]
        y_train_raw = cache["y_train_raw"]
        rr_train_raw = cache["rr_train_raw"]
        X_test_raw = cache["X_test_raw"]
        y_test_raw = cache["y_test_raw"]
        rr_test_raw = cache["rr_test_raw"]
        print(f"Cache loaded: {cache_path.name}")
    else:
        print("WFDB에서 heartbeat(+RR) 추출 중... (첫 실행은 시간이 걸릴 수 있음)")
        X_train_raw, y_train_raw, rr_train_raw = extract_split(record_root, DS1)
        X_test_raw, y_test_raw, rr_test_raw = extract_split(record_root, DS2)
        print(f"Train samples: {len(y_train_raw)}, Test samples: {len(y_test_raw)}")
        if len(y_train_raw) == 0 or len(y_test_raw) == 0:
            raise RuntimeError(
                "학습 또는 테스트 박이 0개입니다. "
                "DS1/DS2에 해당하는 record(.dat/.hea/.atr)가 로컬에 제대로 존재하는지 확인하세요."
            )

        np.savez_compressed(
            cache_path,
            X_train_raw=X_train_raw,
            y_train_raw=y_train_raw,
            rr_train_raw=rr_train_raw,
            X_test_raw=X_test_raw,
            y_test_raw=y_test_raw,
            rr_test_raw=rr_test_raw,
        )
        print(f"Cache saved: {cache_path.name}")

    # -----------------------------
    # Class weights from original train distribution
    # -----------------------------
    counts = np.bincount(y_train_raw, minlength=NUM_CLASSES).astype(np.int64)
    total = counts.sum()
    class_weights = np.zeros(NUM_CLASSES, dtype=np.float32)
    for c in range(NUM_CLASSES):
        if counts[c] > 0:
            class_weights[c] = total / (NUM_CLASSES * counts[c])
        else:
            class_weights[c] = 0.0

    print(f"Train class counts: {counts.tolist()}")
    print(f"Class weights: {class_weights.tolist()}")
    class_weights_tensor = torch.tensor(class_weights, dtype=torch.float32, device=device)

    # -----------------------------
    # RR feature scaling (train mean/std 기준)
    # -----------------------------
    rr_mean = float(rr_train_raw.mean()) if len(rr_train_raw) else 0.0
    rr_std = float(rr_train_raw.std()) if len(rr_train_raw) else 1.0
    rr_std = rr_std if rr_std > 1e-8 else 1.0

    rr_train_norm = ((rr_train_raw - rr_mean) / rr_std).astype(np.float32)
    rr_test_norm = ((rr_test_raw - rr_mean) / rr_std).astype(np.float32)

    # -----------------------------
    # TensorDataset / DataLoader
    # -----------------------------
    X_train_cnn = X_train_raw.reshape(-1, 1, WINDOW_LEN).astype(np.float32)
    y_train_cnn = y_train_raw.astype(np.int64)
    rr_train = rr_train_norm.reshape(-1, 1).astype(np.float32)  # (N,1)

    X_test_cnn = X_test_raw.reshape(-1, 1, WINDOW_LEN).astype(np.float32)
    y_test_cnn = y_test_raw.astype(np.int64)
    rr_test = rr_test_norm.reshape(-1, 1).astype(np.float32)

    train_ds = TensorDataset(
        torch.from_numpy(X_train_cnn),
        torch.from_numpy(rr_train),
        torch.from_numpy(y_train_cnn),
    )
    test_ds = TensorDataset(
        torch.from_numpy(X_test_cnn),
        torch.from_numpy(rr_test),
        torch.from_numpy(y_test_cnn),
    )

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, drop_last=False)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False, drop_last=False)

    # -----------------------------
    # Model / Loss / Optim
    # -----------------------------
    model = CNN_LSTM_RR(num_classes=NUM_CLASSES, channels=32, lstm_hidden=64).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights_tensor)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    # -----------------------------
    # Train 10 epochs
    # -----------------------------
    for epoch in range(1, NUM_EPOCHS + 1):
        train_loss = train_one_epoch(model, train_loader, criterion, optimizer, device)
        print(f"Epoch [{epoch}/{NUM_EPOCHS}]  Train Loss: {train_loss:.4f}")

    # -----------------------------
    # Evaluate
    # -----------------------------
    test_acc, y_true, y_pred = evaluate(model, test_loader, device)
    print(f"\nTest Accuracy (after {NUM_EPOCHS} epochs): {test_acc * 100:.2f}%")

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

