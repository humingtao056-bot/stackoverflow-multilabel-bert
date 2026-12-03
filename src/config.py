"""集中配置。

原则：所有路径相对仓库根目录，可用环境变量覆盖；不在代码里写死某台机器的绝对路径。
"""

from __future__ import annotations

import os
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = Path(os.environ.get("DATA_DIR", ROOT / "data"))
ARTIFACT_DIR = Path(os.environ.get("ARTIFACT_DIR", ROOT / "artifacts"))
BERT_DIR = Path(os.environ.get("BERT_MODEL_DIR", ROOT / "models" / "bert-base-uncased"))

CLASS_FILE = DATA_DIR / "class.txt"
TRAIN_FILE = DATA_DIR / "train.txt"
DEV_FILE = DATA_DIR / "dev.txt"
TEST_FILE = DATA_DIR / "test.txt"

CKPT_TEACHER = ARTIFACT_DIR / "bert_multilabel.pth"
CKPT_STUDENT = ARTIFACT_DIR / "bert_student.pth"
CKPT_INT8 = ARTIFACT_DIR / "bert_int8.pth"
CKPT_PRUNED = ARTIFACT_DIR / "bert_pruned.pth"
BENCHMARK_FILE = ARTIFACT_DIR / "benchmark.json"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 训练超参
MAX_LEN = int(os.environ.get("MAX_LEN", 64))
BATCH_SIZE = int(os.environ.get("BATCH_SIZE", 32))
EPOCHS = int(os.environ.get("EPOCHS", 3))
LR_FINETUNE = float(os.environ.get("LR_FINETUNE", 2e-5))
LR_DISTILL = float(os.environ.get("LR_DISTILL", 5e-5))
WEIGHT_DECAY = float(os.environ.get("WEIGHT_DECAY", 1e-2))

# 蒸馏超参
KD_TEMPERATURE = float(os.environ.get("KD_TEMPERATURE", 2.0))
KD_ALPHA = float(os.environ.get("KD_ALPHA", 0.5))

# 剪枝比例
PRUNE_AMOUNT = float(os.environ.get("PRUNE_AMOUNT", 0.3))

# 多标签的统一阈值搜索网格（每个标签独立 sigmoid，部署时用单一全局阈值）
THRESHOLDS = [round(0.10 + 0.05 * i, 2) for i in range(16)]
# 各权重在验证集上网格搜索得到的最优全局阈值（概率分布不同，阈值不能共用）
THRESHOLDS_BY_MODEL = {"fp32": 0.35, "int8": 0.25, "student": 0.30, "pruned": 0.35}
DEFAULT_THRESHOLD_REF = THRESHOLDS_BY_MODEL["fp32"]

# 服务
API_HOST = os.environ.get("API_HOST", "127.0.0.1")
API_PORT = int(os.environ.get("API_PORT", 6000))


def load_class_list() -> list[str]:
    """读取标签表（每行一个标签）。顺序即模型输出维度顺序，训练和推理必须一致。"""
    return [line.strip() for line in CLASS_FILE.read_text(encoding="utf-8").splitlines() if line.strip()]


CLASS_LIST = load_class_list()
CLASS2ID = {name: i for i, name in enumerate(CLASS_LIST)}
NUM_CLASSES = len(CLASS_LIST)
