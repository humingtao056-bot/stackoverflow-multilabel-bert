"""四套权重统一评测：精度指标 + CPU 推理延迟 + 体积，输出 markdown 表与 JSON。

    python -m scripts.evaluate                 # 全量测试集（GPU 约 1–2 分钟）
    python -m scripts.evaluate --limit 2000    # 快速跑一部分
    python -m scripts.evaluate --device cpu    # 没显卡时（会慢一些）

结果写入 artifacts/benchmark.json，并打印可直接贴进 README 的表格。
"""

from __future__ import annotations

import argparse
import json
import statistics
import time

import torch

from src.config import ARTIFACT_DIR, CKPT_TEACHER, CLASS_LIST, DATA_DIR, THRESHOLDS_BY_MODEL
from src.data import build_loader, load_rows
from src.metrics import report
from src.models import count_params
from src.predict import _params_from_ckpt, SPECS, get_model, get_tokenizer, predict_one

ORDER = ["fp32", "int8", "student", "pruned"]


def gold_vectors(rows: list[tuple[str, list[str]]]) -> list[list[float]]:
    """把 (标题, 标签列表) 转成 20 维 0/1 向量。"""
    index = {name: i for i, name in enumerate(CLASS_LIST)}
    vectors = []
    for _, tags in rows:
        vector = [0.0] * len(CLASS_LIST)
        for name in tags:
            if name in index:
                vector[index[name]] = 1.0
        vectors.append(vector)
    return vectors


@torch.no_grad()
def collect_probs(model, loader, device) -> list[list[float]]:
    model.eval()
    probs: list[list[float]] = []
    for input_ids, attention_mask, _ in loader:
        logits = model(input_ids.to(device), attention_mask.to(device))
        probs.extend(torch.sigmoid(logits).cpu().tolist())
    return probs


def cpu_latency(key: str, texts: list[str]) -> dict:
    """CPU 单条延迟：模型预热后逐条计时，取中位数与 P90。"""
    predict_one(texts[0], key)  # 预热，避免把首次加载算进延迟
    costs = []
    for text in texts:
        start = time.perf_counter()
        predict_one(text, key)
        costs.append((time.perf_counter() - start) * 1000)
    costs.sort()
    return {
        "median_ms": round(statistics.median(costs), 2),
        "p90_ms": round(costs[max(int(len(costs) * 0.9) - 1, 0)], 2),
    }


def size_mb(path: str) -> float | None:
    from pathlib import Path

    file = Path(path)
    return round(file.stat().st_size / 1048576, 1) if file.exists() else None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=0, help="只用前 N 条测试样本（0 = 全量）")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--latency-samples", type=int, default=100)
    args = parser.parse_args()

    rows = load_rows(DATA_DIR / "test.txt")
    if args.limit:
        rows = rows[: args.limit]
    tokenizer = get_tokenizer()
    loader = build_loader(rows, tokenizer, batch_size=64, shuffle=False)
    gold = gold_vectors(rows)
    texts = [row[0] for row in rows[: args.latency_samples]]
    device = torch.device(args.device)
    print(f"测试样本 {len(rows)} 条 · 设备 {device} · 延迟采样 {len(texts)} 条")

    results: dict[str, dict] = {}
    for key in ORDER:
        try:
            model = get_model(key)
        except FileNotFoundError as exc:
            print(f"[{key}] 跳过：{exc}")
            continue
        # 动态量化后的模型只能在 CPU 上跑，其他权重有卡就用卡
        target = torch.device("cpu") if key == "int8" else device
        model = model.to(target)

        probs = collect_probs(model, loader, target)
        metrics = report(probs, gold, threshold=THRESHOLDS_BY_MODEL[key])
        item = {
            **metrics,
            **cpu_latency(key, texts),
            "size_mb": size_mb(SPECS[key].ckpt),
            # 量化权重按 int8 打包存储，参数量仍按 fp32 原结构计
            "params_m": _params_from_ckpt(CKPT_TEACHER) if key == "int8" else round(count_params(model) / 1e6, 2),
        }
        results[key] = item
        print(
            f"[{key}] F1 {item['micro_f1']:.4f} · Hamming {item['hamming_loss']:.4f} · "
            f"CPU {item['median_ms']} ms · {item['size_mb']} MB"
        )

    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    payload = {"test_size": len(rows), "device": str(device), "results": results}
    (ARTIFACT_DIR / "benchmark.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    base = results.get("fp32", {})
    print("\n| 模型 | Micro-F1 | Hamming | 体积 | CPU 单条 | 参数量 |")
    print("|---|---|---|---|---|---|")
    for key in ORDER:
        item = results.get(key)
        if not item:
            continue
        shrink = ""
        if base.get("size_mb") and item.get("size_mb"):
            shrink = f"（{base['size_mb'] / item['size_mb']:.1f}x）"
        print(
            f"| {SPECS[key].label} | {item['micro_f1']:.4f} | {item['hamming_loss']:.4f} | "
            f"{item['size_mb']} MB{shrink} | {item['median_ms']} ms | {item['params_m']} M |"
        )
    print(f"\n已写入 {ARTIFACT_DIR / 'benchmark.json'}")


if __name__ == "__main__":
    main()
