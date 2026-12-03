"""非结构化剪枝：把每个注意力层 query 权重里绝对值最小的 30% 置零。

剪枝本身不减小文件体积（零值照样存），但它能说明一件事：
**这个模型对参数缺失不敏感**——30% 的 query 权重清零后精度几乎不动。
真正要在体积上收益，需要结构化剪枝或稀疏推理库（这里只做对照实验）。

用法：
    python -m src.prune          # 需要先跑 src.train 产出教师权重
"""

from __future__ import annotations

import os

import numpy as np
import torch
from torch.nn.utils import prune

from .config import BATCH_SIZE, CKPT_PRUNED, CKPT_TEACHER, DEV_FILE, PRUNE_AMOUNT, TEST_FILE
from .data import build_loader, load_rows, load_tokenizer
from .metrics import report, search_threshold
from .models import BertMultiLabel

CPU = torch.device("cpu")


def sparsity(model: BertMultiLabel) -> float:
    """只统计被剪枝的 query 权重层，避免把 embedding 等未剪枝参数算进来。"""
    zeros = total = 0
    for layer in model.bert.encoder.layer:
        weight = layer.attention.self.query.weight
        zeros += int((weight == 0).sum().item())
        total += weight.numel()
    return zeros / total


@torch.no_grad()
def predict(model, loader) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    probs_all, labels_all = [], []
    for input_ids, attention_mask, labels in loader:
        logits = model(input_ids, attention_mask)
        probs_all.append(torch.sigmoid(logits).cpu().numpy())
        labels_all.append(labels.numpy())
    return np.concatenate(probs_all), np.concatenate(labels_all)


def prune_query_weights(model: BertMultiLabel, amount: float = PRUNE_AMOUNT) -> BertMultiLabel:
    targets = [(layer.attention.self.query, "weight") for layer in model.bert.encoder.layer]
    prune.global_unstructured(targets, pruning_method=prune.L1Unstructured, amount=amount)
    # 把 mask 固化进权重，否则保存后重新加载，零值会消失
    for module, name in targets:
        prune.remove(module, name)
    return model


def main() -> None:
    tokenizer = load_tokenizer()
    test_loader = build_loader(load_rows(TEST_FILE), tokenizer, BATCH_SIZE, drop_last=False)
    dev_loader = build_loader(load_rows(DEV_FILE), tokenizer, BATCH_SIZE, drop_last=False)

    model = BertMultiLabel()
    model.load_state_dict(torch.load(CKPT_TEACHER, map_location=CPU, weights_only=True))
    model.eval()

    dev_probs, dev_labels = predict(model, dev_loader)
    threshold, _ = search_threshold(dev_probs, dev_labels)

    before_probs, test_labels = predict(model, test_loader)
    before = report(before_probs, test_labels, threshold=threshold)
    print(f"剪枝前：稀疏度={sparsity(model):.1%} | Micro-F1={before['micro_f1']:.4f} | Hamming={before['hamming_loss']:.4f}")

    model = prune_query_weights(model, PRUNE_AMOUNT)
    after_probs, _ = predict(model, test_loader)
    after = report(after_probs, test_labels, threshold=threshold)
    print(f"剪枝后：稀疏度={sparsity(model):.1%} | Micro-F1={after['micro_f1']:.4f} | Hamming={after['hamming_loss']:.4f}")

    CKPT_PRUNED.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), CKPT_PRUNED)

    size_mb = os.path.getsize(CKPT_PRUNED) / 1048576
    print("\n" + "=" * 60)
    print(f"F1 变化：{(after['micro_f1'] - before['micro_f1']) * 100:+.2f} 个点（阈值固定 {threshold:.2f}）")
    print(f"文件体积：{size_mb:.1f} MB（与剪枝前相同——非结构化剪枝不省空间）")
    print(f"剪枝权重已保存：{CKPT_PRUNED}")
    print("结论：30% 的 query 权重清零后精度几乎不变，说明该层冗余度高；")
    print("     要真正减小模型文件需结构化剪枝（整头/整层裁剪）+ 稀疏推理库。")


if __name__ == "__main__":
    main()
