"""微调 bert-base-uncased 做 20 类多标签分类。

用法：
    python -m src.train
产物：
    artifacts/bert_multilabel.pth        验证集 Micro-F1 最优的权重
    docs/figures/finetune_curves.png     训练曲线（loss / Micro-F1 / Hamming）
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")  # 无界面环境也能存图

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm

from .config import (
    BATCH_SIZE,
    CKPT_TEACHER,
    DEVICE,
    DEV_FILE,
    EPOCHS,
    LR_FINETUNE,
    ROOT,
    TRAIN_FILE,
    WEIGHT_DECAY,
)
from .data import build_loader, load_rows, load_tokenizer
from .metrics import report, search_threshold
from .models import BertMultiLabel

FIG_DIR = ROOT / "docs" / "figures"


@torch.no_grad()
def evaluate(model, loader, loss_fn) -> tuple[np.ndarray, np.ndarray, float]:
    """在给定数据集上跑一遍，返回 (概率矩阵, 标签矩阵, 平均 loss)。"""
    model.eval()
    probs_all, labels_all = [], []
    total_loss = 0.0
    for input_ids, attention_mask, labels in tqdm(loader, desc="eval", leave=False):
        input_ids, attention_mask = input_ids.to(DEVICE), attention_mask.to(DEVICE)
        logits = model(input_ids, attention_mask)
        total_loss += loss_fn(logits, labels.to(DEVICE)).item()
        probs_all.append(torch.sigmoid(logits).cpu().numpy())
        labels_all.append(labels.numpy())
    return np.concatenate(probs_all), np.concatenate(labels_all), total_loss / max(len(loader), 1)


def train_one_epoch(model, loader, loss_fn, optimizer) -> float:
    model.train()
    total_loss = 0.0
    for input_ids, attention_mask, labels in tqdm(loader, desc="train", leave=False):
        input_ids, attention_mask, labels = input_ids.to(DEVICE), attention_mask.to(DEVICE), labels.to(DEVICE)
        logits = model(input_ids, attention_mask)
        loss = loss_fn(logits, labels)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
    return total_loss / max(len(loader), 1)


def plot_history(history: dict) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    epochs = range(1, len(history["train_loss"]) + 1)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    axes[0].plot(epochs, history["train_loss"], marker="o", label="train")
    axes[0].plot(epochs, history["val_loss"], marker="o", label="val")
    axes[0].set_title("Loss")

    axes[1].plot(epochs, history["val_f1"], marker="o", label="val")
    axes[1].set_title("Micro-F1")

    axes[2].plot(epochs, history["val_hamming"], marker="o", color="firebrick")
    axes[2].set_title("Validation Hamming Loss")

    for ax in axes:
        ax.set_xlabel("epoch")
        ax.grid(alpha=0.3)
        ax.legend()
    fig.tight_layout()
    fig.savefig(FIG_DIR / "finetune_curves.png", dpi=150)
    plt.close(fig)


def main() -> None:
    tokenizer = load_tokenizer()
    train_rows = load_rows(TRAIN_FILE)
    dev_rows = load_rows(DEV_FILE)
    print(f"train={len(train_rows)} dev={len(dev_rows)}")

    train_loader = build_loader(train_rows, tokenizer, BATCH_SIZE, shuffle=True, drop_last=True)
    dev_loader = build_loader(dev_rows, tokenizer, BATCH_SIZE, drop_last=False)

    model = BertMultiLabel().to(DEVICE)
    loss_fn = nn.BCEWithLogitsLoss()
    optimizer = optim.AdamW(model.parameters(), lr=LR_FINETUNE, weight_decay=WEIGHT_DECAY)

    history = {key: [] for key in ("train_loss", "val_loss", "val_f1", "val_hamming")}
    best_f1 = 0.0

    for epoch in range(EPOCHS):
        train_loss = train_one_epoch(model, train_loader, loss_fn, optimizer)
        val_probs, val_labels, val_loss = evaluate(model, dev_loader, loss_fn)
        threshold, val_f1 = search_threshold(val_probs, val_labels)
        val_hamming = report(val_probs, val_labels, threshold=threshold)["hamming_loss"]

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["val_f1"].append(val_f1)
        history["val_hamming"].append(val_hamming)

        print(
            f"epoch {epoch + 1}/{EPOCHS} | train_loss={train_loss:.4f} | val_loss={val_loss:.4f} | "
            f"val_f1={val_f1:.4f} | thr={threshold:.2f} | hamming={val_hamming:.4f}"
        )

        if val_f1 > best_f1:
            best_f1 = val_f1
            CKPT_TEACHER.parent.mkdir(parents=True, exist_ok=True)
            torch.save(model.state_dict(), CKPT_TEACHER)
            print(f"  ↳ 保存最优权重 {CKPT_TEACHER.name} (val Micro-F1={best_f1:.4f}, thr={threshold:.2f})")

    plot_history(history)
    print(f"完成：最优验证 Micro-F1={best_f1:.4f}，曲线见 docs/figures/finetune_curves.png")


if __name__ == "__main__":
    main()
