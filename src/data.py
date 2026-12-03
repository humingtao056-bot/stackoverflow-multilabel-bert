"""数据读取、DataLoader 与批量推理。

数据格式：每行 `标题 \\t 标签1,标签2`（英文 StackOverflow 标题 + 多标签）。
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from transformers import BertTokenizer

from .config import BERT_DIR, CLASS2ID, MAX_LEN, NUM_CLASSES


def load_rows(path: str | Path) -> list[tuple[str, list[str]]]:
    """把 txt 读成 [(标题, [标签, ...]), ...]；空行、缺列的行跳过。"""
    rows: list[tuple[str, list[str]]] = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            parts = line.split("\t")
            if len(parts) < 2:
                continue
            text = parts[0].strip()
            tags = [tag.strip() for tag in parts[1].split(",") if tag.strip()]
            if text and tags:
                rows.append((text, tags))
    return rows


class MultiLabelDataset(Dataset):
    def __init__(self, rows: list[tuple[str, list[str]]]):
        self.rows = rows

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> tuple[str, list[str]]:
        return self.rows[index]


def load_tokenizer() -> BertTokenizer:
    return BertTokenizer.from_pretrained(str(BERT_DIR))


def collate_fn_builder(tokenizer: BertTokenizer, max_len: int = MAX_LEN):
    """返回一个 collate_fn：(标题, 标签列表) → input_ids / attention_mask / multi-hot。"""

    def collate(batch: list[tuple[str, list[str]]]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        texts, tags_list = zip(*batch)
        encoded = tokenizer(
            list(texts),
            padding="max_length",
            truncation=True,
            max_length=max_len,
            return_tensors="pt",
        )
        labels = torch.zeros(len(texts), NUM_CLASSES, dtype=torch.float32)
        for row, tags in enumerate(tags_list):
            for tag in tags:
                if tag in CLASS2ID:
                    labels[row, CLASS2ID[tag]] = 1.0
        return encoded["input_ids"], encoded["attention_mask"], labels

    return collate


def build_loader(
    rows: list[tuple[str, list[str]]],
    tokenizer: BertTokenizer,
    batch_size: int,
    shuffle: bool = False,
    drop_last: bool = False,
) -> DataLoader:
    return DataLoader(
        MultiLabelDataset(rows),
        batch_size=batch_size,
        shuffle=shuffle,
        collate_fn=collate_fn_builder(tokenizer),
        drop_last=drop_last,
    )


@torch.no_grad()
def predict_probs(model, loader, device) -> tuple[np.ndarray, np.ndarray]:
    """跑一遍 dataloader，返回 (概率矩阵, 标签矩阵)，形状均为 (N, num_classes)。"""
    model.eval()
    model.to(device)
    probs_all, labels_all = [], []
    for input_ids, attention_mask, labels in loader:
        logits = model(input_ids.to(device), attention_mask.to(device))
        probs_all.append(torch.sigmoid(logits).cpu().numpy())
        labels_all.append(labels.numpy())
    return np.concatenate(probs_all), np.concatenate(labels_all)
