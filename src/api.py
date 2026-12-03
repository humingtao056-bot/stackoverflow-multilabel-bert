"""Flask 服务：一个进程里同时提供四个模型的推理接口。

    GET  /health        健康检查 + 各模型是否就绪
    GET  /models        模型清单（体积、参数量、说明）
    POST /predict       指定模型预测   {"text": "...", "model": "student"}
    POST /predict_all   四个模型都跑一遍

启动：
    python -m src.api
"""

from __future__ import annotations

from flask import Flask, jsonify, request

from .config import API_HOST, API_PORT, MAX_LEN
from .predict import DEFAULT_THRESHOLD, available_models, predict_all, predict_one

app = Flask(__name__)


@app.get("/health")
def health() -> dict:
    models = available_models()
    return {
        "status": "ok",
        "models_ready": sum(1 for model in models if model["ready"]),
        "models_total": len(models),
        "max_len": MAX_LEN,
        "threshold": DEFAULT_THRESHOLD,
    }


@app.get("/models")
def models() -> dict:
    return {"models": available_models(), "threshold": DEFAULT_THRESHOLD}


@app.post("/predict")
def predict_api():
    payload = request.get_json(silent=True) or {}
    text = (payload.get("text") or "").strip()
    if not text:
        return jsonify({"error": "empty_text", "message": "text 不能为空"}), 400

    model_key = payload.get("model", "fp32")
    threshold = float(payload.get("threshold", DEFAULT_THRESHOLD))
    try:
        return jsonify(predict_one(text, model_key, threshold))
    except KeyError as exc:
        return jsonify({"error": "unknown_model", "message": str(exc)}), 400
    except FileNotFoundError as exc:
        return jsonify({"error": "model_not_ready", "message": str(exc)}), 503


@app.post("/predict_all")
def predict_all_api():
    payload = request.get_json(silent=True) or {}
    text = (payload.get("text") or "").strip()
    if not text:
        return jsonify({"error": "empty_text", "message": "text 不能为空"}), 400
    threshold = float(payload.get("threshold", DEFAULT_THRESHOLD))
    return jsonify(predict_all(text, threshold))


if __name__ == "__main__":
    print("=" * 58)
    print(f"API 启动： http://{API_HOST}:{API_PORT}")
    print("  GET  /health   POST /predict   POST /predict_all   GET /models")
    print("提示：首次请求会加载模型（约 10–30 秒），之后常驻内存。")
    print("=" * 58)
    app.run(host=API_HOST, port=API_PORT, debug=False)
