"""
Tái lập mô hình MiniLM-CNN-LSTM (Qazi et al., MDPI Technologies 2026)
Dành cho Google Colab (GPU T4 / L4).

Cách chạy trên Google Colab:
1. Upload file kaggle.json (hoặc tải thủ công 2 dataset Kaggle vào thư mục ./data/):
   - https://www.kaggle.com/datasets/taruntiwarihp/phishing-site-urls
   - https://www.kaggle.com/datasets/sid321axn/malicious-urls-dataset
2. Cài thư viện:
   !pip install -q transformers torch scikit-learn pandas numpy tqdm
3. Chạy script:
   !python minilm_cnn_lstm_repro.py --data_dir ./data --mode url_cv
   (Hoặc thử chế độ tách theo tên miền Table 8: --mode domain_cv)
"""

import argparse
import os
import re
from urllib.parse import urlparse

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.preprocessing import MinMaxScaler
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer

MODEL_NAME = "microsoft/MiniLM-L12-H384-uncased"
MAX_LEN = 32
BATCH_SIZE = 128
EPOCHS = 20
PATIENCE = 2
LR = 1e-5
SEED = 42


def set_seed(seed: int = SEED) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# ---------------------------------------------------------------------------
# 1. Trích xuất 7 đặc trưng thủ công (Mục 3.6 của bài báo)
# ---------------------------------------------------------------------------
IP_PATTERN = re.compile(
    r"(?:^|://)(?:\d{1,3}\.){3}\d{1,3}(?:[:/]|$)|"
    r"(?:^|://)0x[0-9a-fA-F]+",
    re.IGNORECASE,
)


def extract_7_lexical_features(url: str) -> list[float]:
    url_str = str(url).strip()
    url_len = len(url_str)
    num_dots = url_str.count(".")
    has_ip = 1.0 if IP_PATTERN.search(url_str) else 0.0
    num_slashes = url_str.count("/")
    num_at = url_str.count("@")
    num_eq = url_str.count("=")
    query = urlparse(url_str if "://" in url_str else f"http://{url_str}").query
    num_params = len([p for p in query.split("&") if p]) if query else 0
    return [
        float(url_len),
        float(num_dots),
        has_ip,
        float(num_slashes),
        float(num_at),
        float(num_eq),
        float(num_params),
    ]


def extract_domain(url: str) -> str:
    url_str = str(url).strip()
    parsed = urlparse(url_str if "://" in url_str else f"http://{url_str}")
    host = parsed.netloc.split(":")[0].lower()
    parts = host.split(".")
    return ".".join(parts[-2:]) if len(parts) >= 2 else host


# ---------------------------------------------------------------------------
# 2. Nạp và hợp nhất 2 tập dữ liệu Kaggle (Mục 3.10)
# ---------------------------------------------------------------------------
def load_and_merge_datasets(data_dir: str) -> pd.DataFrame:
    phish_path = os.path.join(data_dir, "phishing_site_urls.csv")
    mal_path = os.path.join(data_dir, "malicious_phish.csv")

    dfs = []
    if os.path.exists(phish_path):
        df1 = pd.read_csv(phish_path)
        df1.columns = [c.strip().lower() for c in df1.columns]
        # Phishing Site URLs: columns [url, label] ('good'/'bad')
        df1 = df1.rename(columns={"url": "url", "label": "raw_label"})
        df1["label"] = df1["raw_label"].astype(str).str.lower().map(
            lambda x: 0 if x in ("good", "benign", "0") else 1
        )
        dfs.append(df1[["url", "label"]])

    if os.path.exists(mal_path):
        df2 = pd.read_csv(mal_path)
        df2.columns = [c.strip().lower() for c in df2.columns]
        # Malicious URLs: columns [url, type] ('benign'/'defacement'/'phishing'/'malware')
        df2 = df2.rename(columns={"url": "url", "type": "raw_label"})
        df2["label"] = df2["raw_label"].astype(str).str.lower().map(
            lambda x: 0 if x in ("benign", "good", "0") else 1
        )
        dfs.append(df2[["url", "label"]])

    if not dfs:
        raise FileNotFoundError(
            f"Không tìm thấy phishing_site_urls.csv hoặc malicious_phish.csv trong {data_dir}"
        )

    df = pd.concat(dfs, ignore_index=True)
    df = df.dropna(subset=["url", "label"])
    df["url"] = df["url"].astype(str).str.strip()
    df = df[df["url"] != ""]
    df = df.drop_duplicates(subset=["url"]).reset_index(drop=True)
    df["label"] = df["label"].astype(int)

    print(f"Tổng số URL duy nhất sau làm sạch: {len(df):,}")
    print(df["label"].value_counts().rename({0: "Benign (0)", 1: "Malicious (1)"}))
    return df


# ---------------------------------------------------------------------------
# 3. Dataset & Kiến trúc MiniLM-CNN-LSTM (Bảng 2 & Phương trình 1-13)
# ---------------------------------------------------------------------------
class URLHybridDataset(Dataset):
    def __init__(self, urls: list[str], lex_feats: np.ndarray, labels: np.ndarray, tokenizer):
        self.urls = urls
        self.lex_feats = torch.tensor(lex_feats, dtype=torch.float32)
        self.labels = torch.tensor(labels, dtype=torch.float32)
        self.tokenizer = tokenizer

    def __len__(self) -> int:
        return len(self.urls)

    def __getitem__(self, idx: int):
        enc = self.tokenizer(
            self.urls[idx],
            truncation=True,
            padding="max_length",
            max_length=MAX_LEN,
            return_tensors="pt",
        )
        return (
            enc["input_ids"].squeeze(0),
            enc["attention_mask"].squeeze(0),
            self.lex_feats[idx],
            self.labels[idx],
        )


class MiniLMCNNLSTM(nn.Module):
    def __init__(self, model_name: str = MODEL_NAME, num_lex_features: int = 7):
        super().__init__()
        self.minilm = AutoModel.from_pretrained(model_name)
        hidden_dim = self.minilm.config.hidden_size  # 384

        # 1D-CNN: 256 filters, kernel_size=3, padding=1 -> MaxPool(2)
        self.conv1d = nn.Conv1d(
            in_channels=hidden_dim, out_channels=256, kernel_size=3, padding=1
        )
        self.relu = nn.ReLU()
        self.pool = nn.MaxPool1d(kernel_size=2)

        # LSTM: 128 units
        self.lstm = nn.LSTM(
            input_size=256, hidden_size=128, batch_first=True
        )

        # Fully Connected Head (128 + 7 = 135 -> 128 -> 1)
        self.fc1 = nn.Linear(128 + num_lex_features, 128)
        self.dropout = nn.Dropout(0.5)
        self.fc2 = nn.Linear(128, 1)

    def forward(self, input_ids, attention_mask, lex_feats):
        # Giữ toàn bộ chuỗi token embedding (batch, L=32, 384)
        outputs = self.minilm(input_ids=input_ids, attention_mask=attention_mask)
        seq_emb = outputs.last_hidden_state

        # Conv1d cần shape (batch, channels=384, seq_len=32)
        x = seq_emb.permute(0, 2, 1)
        x = self.relu(self.conv1d(x))
        x = self.pool(x)  # (batch, 256, 16)

        # LSTM cần shape (batch, seq_len=16, features=256)
        x = x.permute(0, 2, 1)
        _, (h_n, _) = self.lstm(x)
        h_last = h_n.squeeze(0)  # (batch, 128)

        # Nối với 7 đặc trưng thủ công
        z = torch.cat([h_last, lex_feats], dim=1)  # (batch, 135)
        h = self.dropout(self.relu(self.fc1(z)))
        logits = self.fc2(h).squeeze(1)
        return logits


# ---------------------------------------------------------------------------
# 4. Huấn luyện và Đánh giá 3-Fold Cross-Validation
# ---------------------------------------------------------------------------
def evaluate_model(model, loader, criterion, device):
    model.eval()
    total_loss = 0.0
    all_probs, all_labels = [], []

    with torch.no_grad():
        for input_ids, attn_mask, lex, labels in loader:
            input_ids = input_ids.to(device)
            attn_mask = attn_mask.to(device)
            lex = lex.to(device)
            labels = labels.to(device)

            logits = model(input_ids, attn_mask, lex)
            loss = criterion(logits, labels)
            total_loss += loss.item() * len(labels)

            probs = torch.sigmoid(logits).cpu().numpy()
            all_probs.extend(probs)
            all_labels.extend(labels.cpu().numpy())

    all_probs = np.array(all_probs)
    all_labels = np.array(all_labels)
    preds = (all_probs >= 0.5).astype(int)

    tn, fp, fn, tp = confusion_matrix(all_labels, preds).ravel()
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0

    return {
        "loss": total_loss / len(all_labels),
        "acc": accuracy_score(all_labels, preds),
        "prec": precision_score(all_labels, preds, zero_division=0),
        "rec": recall_score(all_labels, preds, zero_division=0),
        "f1": f1_score(all_labels, preds, zero_division=0),
        "fpr": fpr,
        "auc": roc_auc_score(all_labels, all_probs),
    }


def run_cv(df: pd.DataFrame, mode: str = "url_cv", sample_limit: int = 0) -> None:
    if sample_limit > 0 and sample_limit < len(df):
        df = df.sample(n=sample_limit, random_state=SEED).reset_index(drop=True)
        print(f"Chế độ chạy thử nghiệm nhanh với {len(df):,} mẫu.")

    urls = df["url"].tolist()
    labels = df["label"].values

    print("Đang trích xuất 7 đặc trưng thủ công...")
    lex_raw = np.array([extract_7_lexical_features(u) for u in tqdm(urls)])

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Thiết bị huấn luyện: {device}")

    if mode == "domain_cv":
        groups = [extract_domain(u) for u in urls]
        splitter = StratifiedGroupKFold(n_splits=3)
        splits = list(splitter.split(urls, labels, groups=groups))
        print("Chế độ đánh giá: 3-Fold Domain-level Group K-Fold (Table 8)")
    else:
        splitter = StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED)
        splits = list(splitter.split(urls, labels))
        print("Chế độ đánh giá: 3-Fold Stratified URL-level CV (Table 3 & 4)")

    fold_metrics = []
    for fold, (train_idx, val_idx) in enumerate(splits, start=1):
        print(f"\n========== FOLD {fold}/3 ==========")
        # Min-Max scaling fit riêng trên tập Train chống data leakage
        scaler = MinMaxScaler()
        lex_train = scaler.fit_transform(lex_raw[train_idx])
        lex_val = scaler.transform(lex_raw[val_idx])

        train_ds = URLHybridDataset(
            [urls[i] for i in train_idx], lex_train, labels[train_idx], tokenizer
        )
        val_ds = URLHybridDataset(
            [urls[i] for i in val_idx], lex_val, labels[val_idx], tokenizer
        )

        train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=2)
        val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=2)

        model = MiniLMCNNLSTM(MODEL_NAME).to(device)
        criterion = nn.BCEWithLogitsLoss()
        optimizer = torch.optim.AdamW(model.parameters(), lr=LR)

        best_val_loss = float("inf")
        best_metrics = None
        patience_cnt = 0

        for epoch in range(1, EPOCHS + 1):
            model.train()
            train_loss = 0.0
            for input_ids, attn_mask, lex, y in tqdm(
                train_loader, desc=f"Fold {fold} Epoch {epoch}", leave=False
            ):
                input_ids = input_ids.to(device)
                attn_mask = attn_mask.to(device)
                lex = lex.to(device)
                y = y.to(device)

                optimizer.zero_grad()
                logits = model(input_ids, attn_mask, lex)
                loss = criterion(logits, y)
                loss.backward()
                optimizer.step()
                train_loss += loss.item() * len(y)

            val_res = evaluate_model(model, val_loader, criterion, device)
            print(
                f"Epoch {epoch:02d} | Train Loss: {train_loss/len(train_idx):.4f} | "
                f"Val Loss: {val_res['loss']:.4f} | Acc: {val_res['acc']:.4f} | "
                f"F1: {val_res['f1']:.4f} | FPR: {val_res['fpr']:.4f} | AUC: {val_res['auc']:.4f}"
            )

            if val_res["loss"] < best_val_loss:
                best_val_loss = val_res["loss"]
                best_metrics = val_res
                patience_cnt = 0
                torch.save(model.state_dict(), f"minilm_cnn_lstm_fold{fold}.pt")
            else:
                patience_cnt += 1
                if patience_cnt >= PATIENCE:
                    print(f"Early stopping kích hoạt tại epoch {epoch}.")
                    break

        fold_metrics.append(best_metrics)

    print("\n========== TỔNG HỢP KẾT QUẢ 3-FOLD ==========")
    for k in ["acc", "prec", "rec", "f1", "fpr", "auc"]:
        vals = [m[k] for m in fold_metrics]
        print(f"{k.upper():>4}: {np.mean(vals)*100:.2f}% (± {np.std(vals)*100:.2f}%)")


if __name__ == "__main__":
    set_seed(SEED)
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, default="./data")
    parser.add_argument(
        "--mode", type=str, default="url_cv", choices=["url_cv", "domain_cv"]
    )
    parser.add_argument(
        "--sample_limit",
        type=int,
        default=0,
        help="Đặt > 0 (vd: 50000) để chạy test nhanh trước khi chạy toàn bộ 641k URL",
    )
    args = parser.parse_args()

    dataset_df = load_and_merge_datasets(args.data_dir)
    run_cv(dataset_df, mode=args.mode, sample_limit=args.sample_limit)
