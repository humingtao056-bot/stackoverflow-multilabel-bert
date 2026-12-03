"""动态量化（Dynamic Quantization）：把 nn.Linear 的权重从 float32 压到 int8。

动态量化只在 CPU 上生效（PyTorch 的限制），适合部署到没有 GPU 的机器。
在 BERT 里 Linear 占绝大多数参数，所以体积和延迟都有明显收益。

用法：
    python -m src.quantize         # 需要先跑 src.train 产出教师权重
"""

from __future__ import annotations

import os

import numpy as np
import torch
import torch.nn as nn

from .config import BATCH_SIZE, CKPT_INT8, CKPT_TEACHER, DEVICE, DEV_FILE, TEST_FILE
from .data import build_loader, load_rows, load_tokenizer
from .metrics import report, search_threshold
from .models import BertMultiLabel

CPU = torch.device("cpu")


@torch.no_grad()
def predict(model, loader) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    probs_all, labels_all = [], []
    for input_ids, attention_mask, labels in loader:
        logits = model(input_ids, attention_mask)
        probs_all.append(torch.sigmoid(logits).cpu().numpy())
        labels_all.append(labels.numpy())
    return np.concatenate(probs_all), np.concatenate(labels_all)


def main() -> None:
    tokenizer = load_tokenizer()
    test_loader = build_loader(load_rows(TEST_FILE), tokenizer, BATCH_SIZE, drop_last=False)
    dev_loader = build_loader(load_rows(DEV_FILE), tokenizer, BATCH_SIZE, drop_last=False)

    fp32 = BertMultiLabel()
    fp32.load_state_dict(torch.load(CKPT_TEACHER, map_location=CPU, weights_only=True))
    fp32.eval()

    # 阈值在验证集上搜，再到测试集上报指标，避免用测试集调参
    dev_probs, dev_labels = predict(fp32, dev_loader)
    threshold, _ = search_threshold(dev_probs, dev_labels)

    fp32_probs, test_labels = predict(fp32, test_loader)
    fp32_report = report(fp32_probs, test_labels, threshold=threshold)

    int8 = torch.quantization.quantize_dynamic(fp32, {nn.Linear}, dtype=torch.qint8)
    int8.eval()
    int8_probs, _ = predict(int8, test_loader)
    int8_report = report(int8_probs, test_labels, threshold=threshold)

    CKPT_INT8.parent.mkdir(parents=True, exist_ok=True)
    torch.save(int8.state_dict(), CKPT_INT8)

    fp32_mb = os.path.getsize(CKPT_TEACHER) / 1048576
    int8_mb = os.path.getsize(CKPT_INT8) / 1048576

    print("\n" + "=" * 62)
    print(f"{'模型':<10}{'体积(MB)':>10}{'Micro-F1':>11}{'Hamming':>10}{'阈值':>7}")
    print("-" * 62)
    print(f"{'fp32':<10}{fp32_mb:>10.1f}{fp32_report['micro_f1']:>11.4f}{fp32_report['hamming_loss']:>10.4f}{fp32_report['threshold']:>7.2f}")
    print(f"{'int8':<10}{int8_mb:>10.1f}{int8_report['micro_f1']:>11.4f}{int8_report['hamming_loss']:>10.4f}{int8_report['threshold']:>7.2f}")
    print("=" * 62)
    print(f"体积压缩 {fp32_mb / int8_mb:.2f}x ；F1 变化 {(int8_report['micro_f1'] - fp32_report['micro_f1']) * 100:+.2f} 个点")
    print(f"量化权重已保存：{CKPT_INT8}")
    print("提示：动态量化的推理加速只在 CPU 上成立；GPU 上跑的仍是 fp32 算子。")


if __name__ == "__main__":
    main()
