"""知识蒸馏：把 12 层教师（约 109M）压成 2 层学生（约 9.6M）。

多标签任务的蒸馏损失 = 硬标签 BCE + 每个标签独立的二元 KL 散度（软标签），
用温度 T 平滑教师的输出分布，总损失 = alpha * T^2 * KL + (1 - alpha) * BCE。

用法：
    python -m src.distill          # 需要先跑 src.train 产出教师权重
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm

from .config import (
    BATCH_SIZE,
    CKPT_STUDENT,
    CKPT_TEACHER,
    DEVICE,
    DEV_FILE,
    EPOCHS,
    KD_ALPHA,
    KD_TEMPERATURE,
    LR_DISTILL,
    ROOT,
    TRAIN_FILE,
    WEIGHT_DECAY,
)
from .data import build_loader, load_rows, load_tokenizer
from .metrics import report, search_threshold
from .models import BertMultiLabel, StudentMultiLabel, count_params

FIG_DIR = ROOT / "docs" / "figures"


def binary_kl(student_logits: torch.Tensor, teacher_logits: torch.Tensor, temperature: float) -> torch.Tensor:
    """逐标签的二元 KL(teacher || student)，输入是 logits，内部先除以温度再 sigmoid。"""
    eps = 1e-8
    student_p = torch.sigmoid(student_logits / temperature).clamp(eps, 1 - eps)
    teacher_p = torch.sigmoid(teacher_logits / temperature).clamp(eps, 1 - eps)
    kl = teacher_p * torch.log(teacher_p / student_p) + (1 - teacher_p) * torch.log((1 - teacher_p) / (1 - student_p))
    return kl.mean()


@torch.no_grad()
def evaluate(model, loader, loss_fn) -> tuple[np.ndarray, np.ndarray, float]:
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


def train_student(teacher, student, loader, loss_fn, optimizer) -> float:
    student.train()
    teacher.eval()
    total_loss = 0.0
    for input_ids, attention_mask, labels in tqdm(loader, desc="distill", leave=False):
        input_ids, attention_mask, labels = input_ids.to(DEVICE), attention_mask.to(DEVICE), labels.to(DEVICE)

        with torch.no_grad():
            teacher_logits = teacher(input_ids, attention_mask)

        student_logits = student(input_ids, attention_mask)
        hard_loss = loss_fn(student_logits, labels)
        soft_loss = binary_kl(student_logits, teacher_logits, KD_TEMPERATURE)
        loss = KD_ALPHA * (KD_TEMPERATURE**2) * soft_loss + (1 - KD_ALPHA) * hard_loss

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    return total_loss / max(len(loader), 1)


def main() -> None:
    tokenizer = load_tokenizer()
    train_loader = build_loader(load_rows(TRAIN_FILE), tokenizer, BATCH_SIZE, shuffle=True, drop_last=True)
    dev_loader = build_loader(load_rows(DEV_FILE), tokenizer, BATCH_SIZE, drop_last=False)

    teacher = BertMultiLabel().to(DEVICE)
    teacher.load_state_dict(torch.load(CKPT_TEACHER, map_location=DEVICE, weights_only=True))
    teacher.eval()
    for param in teacher.parameters():
        param.requires_grad = False

    student = StudentMultiLabel().to(DEVICE)
    teacher_params, student_params = count_params(teacher), count_params(student)
    print(f"teacher={teacher_params / 1e6:.2f}M | student={student_params / 1e6:.2f}M | 压缩 {teacher_params / student_params:.1f}x")

    loss_fn = nn.BCEWithLogitsLoss()
    optimizer = optim.AdamW(student.parameters(), lr=LR_DISTILL, weight_decay=WEIGHT_DECAY)

    history = {"train_loss": [], "val_loss": [], "val_f1": []}
    best_f1 = 0.0

    for epoch in range(EPOCHS):
        train_loss = train_student(teacher, student, train_loader, loss_fn, optimizer)
        val_probs, val_labels, val_loss = evaluate(student, dev_loader, loss_fn)
        threshold, val_f1 = search_threshold(val_probs, val_labels)

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["val_f1"].append(val_f1)
        print(f"epoch {epoch + 1}/{EPOCHS} | train_loss={train_loss:.4f} | val_loss={val_loss:.4f} | val_f1={val_f1:.4f} | thr={threshold:.2f}")

        if val_f1 > best_f1:
            best_f1 = val_f1
            CKPT_STUDENT.parent.mkdir(parents=True, exist_ok=True)
            torch.save(student.state_dict(), CKPT_STUDENT)
            print(f"  ↳ 保存最优学生权重 (val Micro-F1={best_f1:.4f})")

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    epochs = range(1, len(history["train_loss"]) + 1)
    axes[0].plot(epochs, history["train_loss"], marker="o", label="train")
    axes[0].plot(epochs, history["val_loss"], marker="o", label="val")
    axes[0].set_title("Distillation Loss")
    axes[1].plot(epochs, history["val_f1"], marker="o", color="seagreen")
    axes[1].set_title("Student Micro-F1 (val)")
    for ax in axes:
        ax.set_xlabel("epoch")
        ax.grid(alpha=0.3)
        ax.legend()
    fig.tight_layout()
    fig.savefig(FIG_DIR / "distill_curves.png", dpi=150)
    plt.close(fig)

    print(f"完成：学生最优验证 Micro-F1={best_f1:.4f}（教师 ≈ 0.69），曲线见 docs/figures/distill_curves.png")


if __name__ == "__main__":
    main()
