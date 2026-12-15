"""
Tái lập hoàn chỉnh mô hình MiniLM-CNN-LSTM (Qazi et al., MDPI Technologies 2026)
Bao gồm:
1. Chế độ url_cv: 3-Fold Stratified URL-level CV (Bảng 3, 4, 5)
2. Chế độ domain_cv: 3-Fold Domain-level Group K-Fold (Bảng 8 - Domain Shift)
3. Chế độ ablation: 6 biến thể Nghiên cứu cắt bỏ (Bảng 7)
4. Chế độ baselines: Đối sánh TF-IDF+RF, CNN-LSTM, GRU, DistilBERT+CNN-LSTM, MiniLM-only (Bảng 6)
5. Tự động tính ECE (Expected Calibration Error), đo tốc độ suy luận (ms/URL),
   và xuất biểu đồ (Confusion Matrix, ROC Curve, Reliability Diagram) + bảng CSV.
"""

import argparse
import json
import os
import re
import time
from urllib.parse import urlparse

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.preprocessing import MinMaxScaler
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer

DEFAULT_MODEL = "microsoft/MiniLM-L12-H384-uncased"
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
# 1. Trích xuất 7 đặc trưng thủ công (Mục 3.6) & Tên miền gốc (Mục 4.10)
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
    try:
        query = urlparse(url_str if "://" in url_str else f"http://{url_str}").query
    except ValueError:
        query = url_str.split("?", 1)[1].split("#", 1)[0] if "?" in url_str else ""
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
    try:
        parsed = urlparse(url_str if "://" in url_str else f"http://{url_str}")
        host = parsed.netloc.split(":")[0].lower()
    except ValueError:
        no_scheme = url_str.split("://", 1)[-1]
        host = no_scheme.split("/", 1)[0].split("?", 1)[0].split(":", 1)[0].lower()
    parts = host.split(".")
    return ".".join(parts[-2:]) if len(parts) >= 2 else host


def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """Tính Expected Calibration Error (ECE) theo n_bins khoảng xác suất."""
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        if i == n_bins - 1:
            mask = (y_prob >= lo) & (y_prob <= hi)
        else:
            mask = (y_prob >= lo) & (y_prob < hi)
        if np.any(mask):
            acc_bin = np.mean(y_true[mask] == 1)
            conf_bin = np.mean(y_prob[mask])
            ece += (np.sum(mask) / n) * abs(acc_bin - conf_bin)
    return float(ece)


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
        df1 = df1.rename(columns={"url": "url", "label": "raw_label"})
        df1["label"] = (
            df1["raw_label"]
            .astype(str)
            .str.lower()
            .map(lambda x: 0 if x in ("good", "benign", "0") else 1)
        )
        dfs.append(df1[["url", "label"]])

    if os.path.exists(mal_path):
        df2 = pd.read_csv(mal_path)
        df2.columns = [c.strip().lower() for c in df2.columns]
        df2 = df2.rename(columns={"url": "url", "type": "raw_label"})
        df2["label"] = (
            df2["raw_label"]
            .astype(str)
            .str.lower()
            .map(lambda x: 0 if x in ("benign", "good", "0") else 1)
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
# 3. Dataset & Kiến trúc mô hình linh hoạt (hỗ trợ cả Full, Ablation, Baselines)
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


class HybridURLModel(nn.Module):
    """
    Hỗ trợ các biến thể kiến trúc:
    - 'full': Transformer + CNN + LSTM + 7 Lexical (MiniLM-CNN-LSTM)
    - 'no_lex': Transformer + CNN + LSTM
    - 'no_cnn': Transformer + LSTM + 7 Lexical
    - 'no_lstm': Transformer + CNN + MeanPool + 7 Lexical
    - 'gru': Transformer + CNN + GRU + 7 Lexical
    - 'transformer_only': Transformer ([CLS]) + Dense
    - 'non_transformer_cnn_lstm': Embedding tự học + CNN + LSTM + 7 Lexical
    - 'non_transformer_gru': Embedding tự học + GRU + 7 Lexical
    """

    def __init__(
        self,
        variant: str = "full",
        model_name: str = DEFAULT_MODEL,
        num_lex_features: int = 7,
        vocab_size: int = 30522,
    ):
        super().__init__()
        self.variant = variant
        self.use_transformer = variant not in ("non_transformer_cnn_lstm", "non_transformer_gru")
        self.use_cnn = variant in ("full", "no_lex", "no_lstm", "gru", "non_transformer_cnn_lstm")
        self.use_rnn = variant in (
            "full",
            "no_lex",
            "no_cnn",
            "gru",
            "non_transformer_cnn_lstm",
            "non_transformer_gru",
        )
        self.use_gru = variant in ("gru", "non_transformer_gru")
        self.use_lex = variant in ("full", "no_cnn", "no_lstm", "gru", "non_transformer_cnn_lstm", "non_transformer_gru")

        if self.use_transformer:
            self.backbone = AutoModel.from_pretrained(model_name)
            hidden_dim = self.backbone.config.hidden_size
        else:
            hidden_dim = 128
            self.token_emb = nn.Embedding(vocab_size, hidden_dim, padding_idx=0)

        in_rnn_dim = hidden_dim
        if self.use_cnn:
            self.conv1d = nn.Conv1d(in_channels=hidden_dim, out_channels=256, kernel_size=3, padding=1)
            self.relu = nn.ReLU()
            self.pool = nn.MaxPool1d(kernel_size=2)
            in_rnn_dim = 256
        else:
            self.relu = nn.ReLU()

        if self.use_rnn:
            rnn_cls = nn.GRU if self.use_gru else nn.LSTM
            self.rnn = rnn_cls(input_size=in_rnn_dim, hidden_size=128, batch_first=True)
            repr_dim = 128
        else:
            repr_dim = in_rnn_dim

        total_dim = repr_dim + (num_lex_features if self.use_lex else 0)
        self.fc1 = nn.Linear(total_dim, 128)
        self.dropout = nn.Dropout(0.5)
        self.fc2 = nn.Linear(128, 1)

    def forward(self, input_ids, attention_mask, lex_feats):
        if self.use_transformer:
            outputs = self.backbone(input_ids=input_ids, attention_mask=attention_mask)
            seq_emb = outputs.last_hidden_state
        else:
            seq_emb = self.token_emb(input_ids)

        if self.variant == "transformer_only":
            h_last = seq_emb[:, 0, :]  # [CLS]
        else:
            x = seq_emb
            if self.use_cnn:
                x = x.permute(0, 2, 1)
                x = self.pool(self.relu(self.conv1d(x)))
                x = x.permute(0, 2, 1)

            if self.use_rnn:
                if self.use_gru:
                    _, h_n = self.rnn(x)
                else:
                    _, (h_n, _) = self.rnn(x)
                h_last = h_n.squeeze(0)
            else:
                h_last = x.mean(dim=1)

        z = torch.cat([h_last, lex_feats], dim=1) if self.use_lex else h_last
        h = self.dropout(self.relu(self.fc1(z)))
        return self.fc2(h).squeeze(1)


# ---------------------------------------------------------------------------
# 4. Đánh giá, Đo độ trễ (ms/URL) và Vẽ biểu đồ
# ---------------------------------------------------------------------------
def evaluate_model(model, loader, criterion, device, measure_latency: bool = False):
    model.eval()
    total_loss = 0.0
    all_probs, all_labels = [], []
    total_time = 0.0
    total_samples = 0

    with torch.no_grad():
        for input_ids, attn_mask, lex, labels in loader:
            input_ids = input_ids.to(device)
            attn_mask = attn_mask.to(device)
            lex = lex.to(device)
            labels = labels.to(device)

            if measure_latency and device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            logits = model(input_ids, attn_mask, lex)
            if measure_latency and device.type == "cuda":
                torch.cuda.synchronize()
            total_time += time.perf_counter() - t0
            total_samples += len(labels)

            loss = criterion(logits, labels)
            total_loss += loss.item() * len(labels)
            probs = torch.sigmoid(logits).cpu().numpy()
            all_probs.extend(probs)
            all_labels.extend(labels.cpu().numpy())

    all_probs = np.array(all_probs)
    all_labels = np.array(all_labels).astype(int)
    preds = (all_probs >= 0.5).astype(int)

    tn, fp, fn, tp = confusion_matrix(all_labels, preds, labels=[0, 1]).ravel()
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    auc = roc_auc_score(all_labels, all_probs) if len(np.unique(all_labels)) > 1 else 0.0
    ece = compute_ece(all_labels, all_probs, n_bins=10)
    ms_per_url = (total_time * 1000.0 / total_samples) if total_samples > 0 else 0.0

    return {
        "loss": total_loss / len(all_labels),
        "acc": accuracy_score(all_labels, preds),
        "prec": precision_score(all_labels, preds, zero_division=0),
        "rec": recall_score(all_labels, preds, zero_division=0),
        "f1": f1_score(all_labels, preds, zero_division=0),
        "fpr": fpr,
        "auc": auc,
        "ece": ece,
        "ms_per_url": ms_per_url,
        "cm": (int(tn), int(fp), int(fn), int(tp)),
        "probs": all_probs,
        "labels": all_labels,
    }


def save_fold_plots(res: dict, tag: str, save_dir: str) -> None:
    os.makedirs(save_dir, exist_ok=True)
    y_true = res["labels"]
    y_prob = res["probs"]
    tn, fp, fn, tp = res["cm"]

    # 1. Confusion Matrix
    cm_mat = np.array([[tn, fp], [fn, tp]])
    fig, ax = plt.subplots(figsize=(4.5, 4.0), dpi=180)
    im = ax.imshow(cm_mat, cmap="Blues")
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["Benign (0)", "Malicious (1)"])
    ax.set_yticklabels(["Benign (0)", "Malicious (1)"])
    ax.set_xlabel("Dự đoán")
    ax.set_ylabel("Thực tế")
    ax.set_title(f"Confusion Matrix – {tag}")
    for (i, j), val in np.ndenumerate(cm_mat):
        ax.text(j, i, f"{val:,}", ha="center", va="center", color="white" if val > cm_mat.max()/2 else "black", fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, f"cm_{tag}.png"))
    plt.close()

    # 2. ROC Curve
    if len(np.unique(y_true)) > 1:
        fpr_arr, tpr_arr, _ = roc_curve(y_true, y_prob)
        fig, ax = plt.subplots(figsize=(5.0, 4.0), dpi=180)
        ax.plot(fpr_arr, tpr_arr, color="#1E3A5F", lw=2, label=f"AUC = {res['auc']:.4f}")
        ax.plot([0, 1], [0, 1], "k--", lw=1)
        ax.set_xlabel("False Positive Rate")
        ax.set_ylabel("True Positive Rate")
        ax.set_title(f"ROC Curve – {tag}")
        ax.legend(loc="lower right")
        ax.grid(alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(save_dir, f"roc_{tag}.png"))
        plt.close()

    # 3. Reliability Diagram (Calibration)
    bins = np.linspace(0.0, 1.0, 11)
    bin_accs, bin_confs = [], []
    for i in range(10):
        mask = (y_prob >= bins[i]) & (y_prob <= bins[i + 1] if i == 9 else y_prob < bins[i + 1])
        if np.any(mask):
            bin_accs.append(np.mean(y_true[mask] == 1))
            bin_confs.append(np.mean(y_prob[mask]))
    fig, ax = plt.subplots(figsize=(5.0, 4.0), dpi=180)
    ax.plot([0, 1], [0, 1], "k--", label="Hiệu chuẩn lý tưởng")
    ax.plot(bin_confs, bin_accs, "o-", color="#D97706", lw=2, label=f"Mô hình (ECE={res['ece']:.4f})")
    ax.set_xlabel("Độ tự tin trung bình")
    ax.set_ylabel("Tỷ lệ dương tính thực tế")
    ax.set_title(f"Reliability Diagram – {tag}")
    ax.legend(loc="upper left")
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, f"calibration_{tag}.png"))
    plt.close()


# ---------------------------------------------------------------------------
# 5. Quy trình huấn luyện chuẩn (1 Fold hoặc 3-Fold CV)
# ---------------------------------------------------------------------------
def train_and_eval_variant(
    df: pd.DataFrame,
    lex_raw: np.ndarray,
    splits: list,
    variant: str,
    model_name: str,
    save_dir: str,
    tag_prefix: str,
    max_folds: int = 3,
    epochs: int = EPOCHS,
) -> dict:
    urls = df["url"].tolist()
    labels = df["label"].values
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    fold_results = []
    for fold, (train_idx, val_idx) in enumerate(splits[:max_folds], start=1):
        print(f"\n--- [{tag_prefix} | {variant}] FOLD {fold}/{max_folds} (Device: {device}) ---")
        scaler = MinMaxScaler()
        lex_train = scaler.fit_transform(lex_raw[train_idx])
        lex_val = scaler.transform(lex_raw[val_idx])

        train_ds = URLHybridDataset([urls[i] for i in train_idx], lex_train, labels[train_idx], tokenizer)
        val_ds = URLHybridDataset([urls[i] for i in val_idx], lex_val, labels[val_idx], tokenizer)

        loader_kw = {"num_workers": 2, "pin_memory": (device.type == "cuda"), "persistent_workers": True}
        train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, **loader_kw)
        val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, **loader_kw)

        model = HybridURLModel(
            variant=variant, model_name=model_name, vocab_size=tokenizer.vocab_size
        ).to(device)
        total_params = sum(p.numel() for p in model.parameters()) / 1e6
        print(f"Tổng số tham số: {total_params:.2f}M")

        criterion = nn.BCEWithLogitsLoss()
        optimizer = torch.optim.AdamW(model.parameters(), lr=LR)
        use_amp = (device.type == "cuda")
        amp_scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

        best_val_loss = float("inf")
        best_res = None
        patience_cnt = 0
        ckpt_path = os.path.join(save_dir, f"{tag_prefix}_{variant}_fold{fold}.pt")

        for epoch in range(1, epochs + 1):
            model.train()
            train_loss = 0.0
            for input_ids, attn_mask, lex, y in tqdm(train_loader, desc=f"Fold {fold} Ep {epoch}", leave=False):
                input_ids, attn_mask, lex, y = input_ids.to(device), attn_mask.to(device), lex.to(device), y.to(device)
                optimizer.zero_grad()
                with torch.amp.autocast("cuda", enabled=use_amp):
                    logits = model(input_ids, attn_mask, lex)
                    loss = criterion(logits, y)
                amp_scaler.scale(loss).backward()
                amp_scaler.step(optimizer)
                amp_scaler.update()
                train_loss += loss.item() * len(y)

            val_res = evaluate_model(model, val_loader, criterion, device, measure_latency=(epoch == 1))
            print(
                f"Ep {epoch:02d} | TrainLoss: {train_loss/len(train_idx):.4f} | "
                f"ValLoss: {val_res['loss']:.4f} | Acc: {val_res['acc']:.4f} | "
                f"F1: {val_res['f1']:.4f} | FPR: {val_res['fpr']:.4f} | ECE: {val_res['ece']:.4f}"
            )

            if val_res["loss"] < best_val_loss:
                best_val_loss = val_res["loss"]
                best_res = val_res
                patience_cnt = 0
                os.makedirs(save_dir, exist_ok=True)
                torch.save(model.state_dict(), ckpt_path)
            else:
                patience_cnt += 1
                if patience_cnt >= PATIENCE:
                    print(f"Early stopping tại epoch {epoch}.")
                    break

        # Đo latency chuẩn trên checkpoint tốt nhất
        model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
        best_res = evaluate_model(model, val_loader, criterion, device, measure_latency=True)
        save_fold_plots(best_res, f"{tag_prefix}_{variant}_fold{fold}", save_dir)
        fold_results.append(best_res)

    summary = {"experiment": f"{tag_prefix}_{variant}", "params_M": round(total_params, 2)}
    for k in ["acc", "prec", "rec", "f1", "fpr", "auc", "ece", "ms_per_url"]:
        vals = [r[k] for r in fold_results]
        summary[f"{k}_mean"] = float(np.mean(vals))
        summary[f"{k}_std"] = float(np.std(vals))
    return summary


def run_tfidf_rf_baseline(df: pd.DataFrame, splits: list, max_folds: int = 3) -> dict:
    """Baseline cổ điển: TF-IDF (char n-gram 3-5) + Random Forest."""
    urls = df["url"].tolist()
    labels = df["label"].values
    fold_results = []
    for fold, (train_idx, val_idx) in enumerate(splits[:max_folds], start=1):
        print(f"\n--- [baseline_tfidf_rf] FOLD {fold}/{max_folds} ---")
        vec = TfidfVectorizer(analyzer="char", ngram_range=(3, 5), max_features=20000)
        X_tr = vec.fit_transform([urls[i] for i in train_idx])
        X_va = vec.transform([urls[i] for i in val_idx])
        clf = RandomForestClassifier(n_estimators=100, n_jobs=-1, random_state=SEED)
        clf.fit(X_tr, labels[train_idx])

        t0 = time.perf_counter()
        probs = clf.predict_proba(X_va)[:, 1]
        ms_per_url = (time.perf_counter() - t0) * 1000.0 / len(val_idx)
        preds = (probs >= 0.5).astype(int)
        y_va = labels[val_idx]
        tn, fp, fn, tp = confusion_matrix(y_va, preds, labels=[0, 1]).ravel()
        fold_results.append({
            "acc": accuracy_score(y_va, preds),
            "prec": precision_score(y_va, preds, zero_division=0),
            "rec": recall_score(y_va, preds, zero_division=0),
            "f1": f1_score(y_va, preds, zero_division=0),
            "fpr": fp / (fp + tn) if (fp + tn) > 0 else 0.0,
            "auc": roc_auc_score(y_va, probs) if len(np.unique(y_va)) > 1 else 0.0,
            "ece": compute_ece(y_va, probs),
            "ms_per_url": ms_per_url,
        })

    summary = {"experiment": "baseline_tfidf_rf", "params_M": 0.0}
    for k in ["acc", "prec", "rec", "f1", "fpr", "auc", "ece", "ms_per_url"]:
        vals = [r[k] for r in fold_results]
        summary[f"{k}_mean"] = float(np.mean(vals))
        summary[f"{k}_std"] = float(np.std(vals))
    return summary


# ---------------------------------------------------------------------------
# 6. Điều phối các chế độ chạy
# ---------------------------------------------------------------------------
def main():
    set_seed(SEED)
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, default="./data")
    parser.add_argument("--save_dir", type=str, default="./outputs")
    parser.add_argument(
        "--mode",
        type=str,
        default="url_cv",
        choices=["url_cv", "domain_cv", "ablation", "baselines"],
    )
    parser.add_argument("--sample_limit", type=int, default=0)
    parser.add_argument("--folds", type=int, default=3)
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    args = parser.parse_args()

    os.makedirs(args.save_dir, exist_ok=True)
    df = load_and_merge_datasets(args.data_dir)
    if args.sample_limit > 0 and args.sample_limit < len(df):
        df = df.sample(n=args.sample_limit, random_state=SEED).reset_index(drop=True)
        print(f"Chế độ chạy với {len(df):,} mẫu.")

    urls = df["url"].tolist()
    labels = df["label"].values
    print("Đang trích xuất 7 đặc trưng từ vựng...")
    lex_raw = np.array([extract_7_lexical_features(u) for u in tqdm(urls)])

    if args.mode == "domain_cv":
        groups = [extract_domain(u) for u in urls]
        splits = list(StratifiedGroupKFold(n_splits=3).split(urls, labels, groups=groups))
    else:
        splits = list(StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED).split(urls, labels))

    all_summaries = []
    if args.mode in ("url_cv", "domain_cv"):
        res = train_and_eval_variant(
            df, lex_raw, splits, variant="full", model_name=DEFAULT_MODEL,
            save_dir=args.save_dir, tag_prefix=args.mode, max_folds=args.folds, epochs=args.epochs
        )
        all_summaries.append(res)
    elif args.mode == "ablation":
        # Bảng 7: 6 biến thể trên tập chia đơn (hoặc n folds tùy chọn)
        for v in ["full", "no_lex", "no_cnn", "no_lstm", "gru", "transformer_only"]:
            res = train_and_eval_variant(
                df, lex_raw, splits, variant=v, model_name=DEFAULT_MODEL,
                save_dir=args.save_dir, tag_prefix="ablation", max_folds=1, epochs=args.epochs
            )
            all_summaries.append(res)
    elif args.mode == "baselines":
        all_summaries.append(run_tfidf_rf_baseline(df, splits, max_folds=args.folds))
        baseline_specs = [
            ("non_transformer_cnn_lstm", DEFAULT_MODEL),
            ("non_transformer_gru", DEFAULT_MODEL),
            ("transformer_only", DEFAULT_MODEL),
            ("full", "distilbert-base-uncased"),
            ("full", DEFAULT_MODEL),
        ]
        for v, m_name in baseline_specs:
            tag = f"base_{m_name.split('/')[0].replace('-', '_')}"
            res = train_and_eval_variant(
                df, lex_raw, splits, variant=v, model_name=m_name,
                save_dir=args.save_dir, tag_prefix=tag, max_folds=args.folds, epochs=args.epochs
            )
            all_summaries.append(res)

    out_csv = os.path.join(args.save_dir, f"summary_{args.mode}.csv")
    pd.DataFrame(all_summaries).to_csv(out_csv, index=False)
    print(f"\nĐã lưu bảng tổng hợp kết quả tại: {out_csv}")
    print(json.dumps(all_summaries, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
