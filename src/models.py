"""模型定义：教师（bert-base-uncased 全量微调）与学生（2 层小 BERT）。"""

from __future__ import annotations

import torch
import torch.nn as nn
from transformers import BertConfig, BertModel

from .config import BERT_DIR, NUM_CLASSES


class BertMultiLabel(nn.Module):
    """BERT 编码器 + 线性多标签头。

    取 pooler_output（[CLS] 过一层 tanh 后的表示）接线性层，
    输出 num_classes 个 logits，训练时配 BCEWithLogitsLoss 做逐标签二分类。
    """

    def __init__(self, bert_dir: str | None = None, num_classes: int = NUM_CLASSES):
        super().__init__()
        self.bert = BertModel.from_pretrained(str(bert_dir or BERT_DIR))
        self.fc = nn.Linear(self.bert.config.hidden_size, num_classes)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        output = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        return self.fc(output.pooler_output)


class StudentMultiLabel(BertMultiLabel):
    """蒸馏用的学生模型：12 层 768 隐层 → 2 层 256 隐层，参数量约 9.6M。

    词表沿用教师（同 tokenizer），避免重建 embedding 导致输入对不齐。
    """

    def __init__(self, num_classes: int = NUM_CLASSES):
        nn.Module.__init__(self)
        student_config = BertConfig.from_pretrained(str(BERT_DIR))
        student_config.update(
            {
                "hidden_size": 256,
                "num_hidden_layers": 2,
                "num_attention_heads": 8,
                "intermediate_size": 1024,
            }
        )
        self.bert = BertModel(student_config)
        self.fc = nn.Linear(student_config.hidden_size, num_classes)


def count_params(model: nn.Module) -> int:
    return sum(param.numel() for param in model.parameters())
