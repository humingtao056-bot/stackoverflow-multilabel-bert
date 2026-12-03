"""Streamlit 演示页：输入一个技术问题，单独调用任一模型，或一次对比四个。

先起后端：  python -m src.api
再起页面：  streamlit run src/app.py
"""

from __future__ import annotations

import time

import requests
import streamlit as st

from .config import API_HOST, API_PORT

BASE_URL = f"http://{API_HOST}:{API_PORT}"

st.set_page_config(page_title="多标签分类 · 模型压缩对比", layout="wide")
st.title("StackOverflow 多标签分类 — 四种压缩方案对比")
st.caption("20 个技术栈标签、英文标题输入；四套权重共用同一个数据集与阈值 0.35。")

text = st.text_input("输入一个英文技术问题：", value="How to connect to a MySQL database using Python?")

col1, col2, col3, col4, col5 = st.columns(5)
buttons = {
    "fp32": col1.button("原始 BERT", use_container_width=True),
    "int8": col2.button("量化 BERT", use_container_width=True),
    "student": col3.button("蒸馏学生", use_container_width=True),
    "pruned": col4.button("剪枝 BERT", use_container_width=True),
}
compare = col5.button("四个一起比", use_container_width=True)

ORDER = ["fp32", "int8", "student", "pruned"]
LABELS = {"fp32": "原始 BERT", "int8": "量化 BERT", "student": "蒸馏学生", "pruned": "剪枝 BERT"}


def render_card(result: dict) -> None:
    if "error" in result:
        st.warning(f"{LABELS[result['model']]}：{result['error']}")
        return
    st.subheader(LABELS[result["model"]])
    st.markdown("**预测标签**：" + " · ".join(f"`{tag}`" for tag in result["labels"]))
    st.markdown(f"**单次推理**：`{result['latency_ms']} ms`")
    top = result["top"][:3]
    st.caption(" / ".join(f"{item['label']} {item['prob']:.3f}" for item in top))


if text.strip():
    if compare:
        with st.spinner("四个模型依次推理…"):
            started = time.perf_counter()
            payload = requests.post(f"{BASE_URL}/predict_all", json={"text": text}, timeout=120).json()
            elapsed = (time.perf_counter() - started) * 1000
        st.success(f"完成，总耗时 {elapsed:.0f} ms（含四次推理）")
        for column, key in zip(st.columns(4), ORDER):
            with column:
                render_card(payload["results"][key])
    else:
        chosen = [key for key, clicked in buttons.items() if clicked]
        if chosen:
            key = chosen[0]
            with st.spinner(f"{LABELS[key]} 推理中…"):
                result = requests.post(
                    f"{BASE_URL}/predict", json={"text": text, "model": key}, timeout=120
                ).json()
            left, right = st.columns([1, 2])
            with left:
                render_card(result)
            with right:
                st.info(next((m["note"] for m in requests.get(f"{BASE_URL}/models", timeout=30).json()["models"] if m["key"] == key), ""))

st.divider()
st.subheader("四种方案的取舍")
st.markdown(
    """
| 方案 | 收益 | 代价 | 适合场景 |
|---|---|---|---|
| 原始 BERT | 精度上限（Micro-F1 0.687） | 417 MB、CPU 最慢 | 服务端、离线批处理 |
| 量化 BERT | 体积 2.4x、CPU 提速 | 精度掉 3 个点 | 无 GPU 的中小机器 |
| 蒸馏学生 | 体积 11x、速度 12x | 需要教师 + 重训 | 高并发、边缘设备 |
| 剪枝 BERT | 精度几乎不变 | 体积不减小 | GPU 显存受限（配稀疏库） |
"""
)
st.caption("数据：模型权重不进仓库，按 README 复现训练后放到 artifacts/ 即可。")
