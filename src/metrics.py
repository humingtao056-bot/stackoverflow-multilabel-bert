"""多标签指标：阈值搜索与评估报告。

多标签任务里每个标签走独立 sigmoid，0.5 未必最优，所以先在验证/测试集上
按 Micro-F1 网格搜索一个全局阈值，再用这个阈值算最终指标。
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import f1_score, hamming_loss, precision_score, recall_score

from .config import THRESHOLDS


def search_threshold(probs: np.ndarray, labels: np.ndarray, thresholds: list[float] | None = None) -> tuple[float, float]:
    """返回 (最优阈值, 该阈值下的 Micro-F1)。probs/labels 形状均为 (N, num_classes)。"""
    probs = np.asarray(probs, dtype=np.float32)
    labels = np.asarray(labels, dtype=np.int32)
    best_f1, best_thr = -1.0, 0.5
    for thr in thresholds or THRESHOLDS:
        f1 = f1_score(labels, (probs > thr).astype(int), average="micro", zero_division=0)
        if f1 > best_f1:
            best_f1, best_thr = f1, thr
    return float(best_thr), float(best_f1)


def report(probs: np.ndarray, labels: np.ndarray, threshold: float | None = None) -> dict:
    """给定概率矩阵，返回阈值、Micro-F1、Hamming Loss、Precision、Recall。"""
    probs = np.asarray(probs, dtype=np.float32)
    labels = np.asarray(labels, dtype=np.int32)
    thr = threshold if threshold is not None else search_threshold(probs, labels)[0]
    pred = (probs > thr).astype(int)
    return {
        "threshold": round(float(thr), 2),
        "micro_f1": round(float(f1_score(labels, pred, average="micro", zero_division=0)), 4),
        "hamming_loss": round(float(hamming_loss(labels, pred)), 4),
        "micro_precision": round(float(precision_score(labels, pred, average="micro", zero_division=0)), 4),
        "micro_recall": round(float(recall_score(labels, pred, average="micro", zero_division=0)), 4),
    }


def per_label_f1(probs: np.ndarray, labels: np.ndarray, threshold: float, class_list: list[str]) -> dict[str, float]:
    """每个标签各自的 F1，用来找短板标签。"""
    pred = (probs > threshold).astype(int)
    scores = f1_score(labels, pred, average=None, zero_division=0)
    return {name: round(float(score), 3) for name, score in zip(class_list, scores)}
