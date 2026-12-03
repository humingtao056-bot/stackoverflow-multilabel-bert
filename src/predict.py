"""四个权重的统一推理入口。

对外只暴露三个函数：`available_models()`、`predict_one(text, model)`、`predict_all(text)`。
模型按需加载并缓存，避免 import 时就吃掉 800MB 内存。
"""

from __future__ import annotations

import os
import threading
import time
from dataclasses import dataclass, field

import torch
import torch.nn as nn

from .config import (
    CLASS_LIST,
    CKPT_INT8,
    CKPT_PRUNED,
    CKPT_STUDENT,
    CKPT_TEACHER,
    MAX_LEN,
    THRESHOLDS_BY_MODEL,
)
from .data import load_tokenizer
from .models import BertMultiLabel, StudentMultiLabel, count_params

CPU = torch.device("cpu")
# 验证集网格搜索得到的最优阈值（每个权重的概率分布不同，各用各的，见 docs/RESULTS.md）
DEFAULT_THRESHOLD = THRESHOLDS_BY_MODEL["fp32"]


@dataclass
class ModelSpec:
    key: str
    label: str
    ckpt: str
    note: str
    size_mb: float | None = None
    params_m: float | None = None
    extra: dict = field(default_factory=dict)


SPECS: dict[str, ModelSpec] = {
    "fp32": ModelSpec("fp32", "原始 BERT", str(CKPT_TEACHER), "bert-base-uncased 全量微调，精度上限"),
    "int8": ModelSpec("int8", "量化 BERT", str(CKPT_INT8), "Linear 权重 int8，只有 CPU 推理受益"),
    "student": ModelSpec("student", "蒸馏学生", str(CKPT_STUDENT), "12 层→2 层，体积小、速度快"),
    "pruned": ModelSpec("pruned", "剪枝 BERT", str(CKPT_PRUNED), "query 权重剪 30%，体积不变"),
}

_lock = threading.Lock()
_cache: dict[str, nn.Module] = {}
_tokenizer = None


def _size_mb(path: str) -> float | None:
    return round(os.path.getsize(path) / 1048576, 1) if os.path.exists(path) else None


def _params_from_ckpt(path: str) -> float | None:
    """直接从权重文件数参数量，避免为了报个数去加载整个模型。"""
    if not os.path.exists(path):
        return None
    try:
        state = torch.load(path, map_location="cpu", weights_only=True)
    except Exception:  # 量化权重存的是模型对象，数不出来，交给调用方兜底
        return None
    if not isinstance(state, dict):
        return None
    total = sum(value.numel() for value in state.values() if isinstance(value, torch.Tensor))
    return round(total / 1e6, 2) if total else None


def available_models() -> list[dict]:
    """列出可用模型（含体积、参数量、是否存在权重文件）。"""
    models = []
    for name, spec in SPECS.items():
        exists = os.path.exists(spec.ckpt)
        size = _size_mb(spec.ckpt)
        params = spec.params_m or _params_from_ckpt(spec.ckpt)
        if name == "int8":  # 量化后权重被压成 int8 存储，参数量仍按原结构计
            params = SPECS["fp32"].params_m or _params_from_ckpt(CKPT_TEACHER)
        models.append(
            {
                "key": name,
                "label": spec.label,
                "note": spec.note,
                "ready": exists,
                "size_mb": size,
                "params_m": params,
            }
        )
    return models


def _build(key: str) -> nn.Module:
    spec = SPECS[key]

    if key == "int8":
        # 量化权重直接用 fp32 现场转换：省一次磁盘读取，也避免 state_dict 格式差异
        if not os.path.exists(CKPT_TEACHER):
            raise FileNotFoundError(f"量化需要先有 fp32 权重：{CKPT_TEACHER}")
        base = BertMultiLabel()
        base.load_state_dict(torch.load(CKPT_TEACHER, map_location=CPU, weights_only=True))
        quantized = torch.quantization.quantize_dynamic(base.eval(), {nn.Linear}, dtype=torch.qint8)
        quantized.eval()
        return quantized

    if not os.path.exists(spec.ckpt):
        raise FileNotFoundError(f"{spec.label} 的权重不存在：{spec.ckpt}，请先运行对应的训练脚本")

    model: nn.Module = StudentMultiLabel() if key == "student" else BertMultiLabel()
    model.load_state_dict(torch.load(spec.ckpt, map_location=CPU, weights_only=True))
    model.eval()
    return model


def get_model(key: str) -> nn.Module:
    if key not in SPECS:
        raise KeyError(f"未知模型 {key}，可选：{', '.join(SPECS)}")
    with _lock:
        if key not in _cache:
            _cache[key] = _build(key)
            SPECS[key].size_mb = _size_mb(SPECS[key].ckpt)
            SPECS[key].params_m = round(count_params(_cache[key]) / 1e6, 2)
        return _cache[key]


def get_tokenizer():
    global _tokenizer
    with _lock:
        if _tokenizer is None:
            _tokenizer = load_tokenizer()
        return _tokenizer


@torch.no_grad()
def predict_one(text: str, key: str = "fp32", threshold: float | None = None, top_k: int = 5) -> dict:
    """单条文本预测：返回标签、概率 Top-K、耗时。threshold 为空时用该权重的默认阈值。"""
    threshold = THRESHOLDS_BY_MODEL.get(key, DEFAULT_THRESHOLD) if threshold is None else threshold
    model = get_model(key)
    if next(model.parameters()).device != CPU:  # 评测脚本可能先把模型挪到 GPU
        model = model.to(CPU)
    tokenizer = get_tokenizer()
    encoded = tokenizer([text], padding="max_length", truncation=True, max_length=MAX_LEN, return_tensors="pt")

    start = time.perf_counter()
    logits = model(encoded["input_ids"], encoded["attention_mask"])
    cost_ms = (time.perf_counter() - start) * 1000

    probs = torch.sigmoid(logits)[0].tolist()
    picked = [i for i, p in enumerate(probs) if p > threshold]
    if not picked:  # 全都不超过阈值时，至少给最可能的那个标签，避免空结果
        picked = [int(torch.argmax(logits, dim=-1).item())]

    ranked = sorted(range(len(probs)), key=lambda i: probs[i], reverse=True)[:top_k]
    return {
        "model": key,
        "label": SPECS[key].label,
        "text": text,
        "labels": [CLASS_LIST[i] for i in picked],
        "top": [{"label": CLASS_LIST[i], "prob": round(probs[i], 4)} for i in ranked],
        "threshold": threshold,
        "latency_ms": round(cost_ms, 2),
    }


def predict_all(text: str, threshold: float | None = None) -> dict:
    """四个模型各跑一遍，用于对比实验与演示。"""
    results = {}
    for key in SPECS:
        try:
            results[key] = predict_one(text, key, threshold)
        except FileNotFoundError as exc:
            results[key] = {"model": key, "error": str(exc)}
    return {"text": text, "threshold": threshold, "results": results}


if __name__ == "__main__":
    demo = "How to connect to a MySQL database using Python?"
    out = predict_all(demo)
    print(f"输入：{out['text']}")
    for key, item in out["results"].items():
        if "error" in item:
            print(f"  [{key}] 跳过：{item['error']}")
            continue
        print(f"  [{item['label']}] {item['labels']}  ({item['latency_ms']} ms)")
