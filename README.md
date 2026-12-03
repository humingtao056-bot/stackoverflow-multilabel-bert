# StackOverflow 多标签分类：BERT 微调与三种压缩方案的实测对比

用 BERT 对 StackOverflow 问题标题做 **20 个技术栈标签的多标签分类**，再把同一份权重用
**动态量化 / 知识蒸馏 / 剪枝** 三种方式压缩，在同一个测试集上量化对比「精度掉了多少、
体积小了多大、CPU 快了多少」。

指标全部可复现：`python -m scripts.evaluate` 会在 `data/test.txt`（11,594 条）上跑四个模型，
输出精度、CPU 单条延迟和体积，写入 `artifacts/benchmark.json`。

## 结果一览

测试集 11,594 条 · 统一阈值按验证集网格搜索 · CPU 单条延迟取 100 条中位数。

| 方案 | 阈值 | Micro-F1 | Hamming | 体积 | CPU 单条 | 参数量 | 相对 fp32 |
|---|---|---|---|---|---|---|---|
| 原始 BERT（bert-base-uncased 全量微调） | 0.35 | **0.6866** | **0.0498** | 417.8 MB | 59.4 ms | 109.5 M | — |
| 动态量化（Linear → int8） | 0.25 | 0.6549 | 0.0545 | 173.1 MB | 50.3 ms | 109.5 M | 体积 2.4x，F1 −0.032 |
| 知识蒸馏（12 层 → 2 层，768 → 256） | 0.30 | 0.6694 | 0.0547 | 36.6 MB | **5.2 ms** | 9.6 M | 体积 11.4x，速度 11.5x，F1 −0.017 |
| 剪枝（attention.query 剪 30%） | 0.35 | 0.6864 | 0.0498 | 417.8 MB | 59.2 ms | 109.5 M | F1 几乎不变，体积不变 |

结论（也是这个项目想说明的事）：

- **压缩不是免费的**：量化和蒸馏都要拿 F1 换体积/速度，剪枝在这个稀疏度下几乎无损，但
  PyTorch 的稀疏权重不会自动变小，体积收益必须配合稀疏推理库才拿得到。
- **想要 10 倍级加速，只能改结构**：动态量化只把 Linear 权重压成 int8，BERT 的瓶颈在
  Attention 与 LayerNorm，所以只快了约 18%；把 12 层降到 2 层才能到 5 ms。
- **阈值必须跟着模型走**：四个权重的概率分布不同，最优阈值分别是 0.35 / 0.25 / 0.30 / 0.35，
  共用 0.5 或共用 0.35 都会白丢一两个点。

## 数据

StackSample（StackOverflow 问答的公开采样）里的 `Questions.csv` + `Tags.csv`：

- `Questions.csv`（约 1.9 GB）+ `Tags.csv`（约 65 MB），百万级问题；按标签频次取 **Top-20**
  技术栈，每标签最多采样 3,000 条后去重。
- 划分 **92,744 / 11,593 / 11,594**（8:1:1），平均 **1.58 个标签/条**，55.5% 的样本只有 1 个标签。
- 标题长度（词）中位 8、95 分位 15，因此 `max_len=64`（token）足够，不浪费算力。

![标签分布](docs/figures/label_distribution.png)

![每条样本的标签数](docs/figures/labels_per_sample.png)

数据不进仓库（Kaggle 协议 + 体积）。`data/prepare_data.py` 可以从原始 CSV 一键重建：

```bash
# 1) 从 Kaggle 下载 StackSample，把 Questions.csv / Tags.csv 放到 data/
# 2) 生成 class.txt 与 train/dev/test.txt
python -m data.prepare_data            # 默认每标签 3000 条
python -m data.eda                     # 重新画分布图
```

## 快速开始

```bash
pip install -r requirements.txt

# 1) 微调教师模型（需要 GPU；RTX 4060 上 3 轮约 40 分钟）
python -m src.train          # → artifacts/bert_multilabel.pth

# 2) 三种压缩（都从第 1 步的权重出发）
python -m src.distill        # → artifacts/bert_student.pth（12 层 → 2 层，KL + BCE）
python -m src.quantize       # → artifacts/bert_int8.pth（Linear → int8）
python -m src.prune          # → artifacts/bert_pruned.pth（query 剪 30%）

# 3) 四个模型一起评测（GPU 约 6 分钟，其中量化模型在 CPU 上跑）
python -m scripts.evaluate            # → artifacts/benchmark.json + 终端 markdown 表
python -m scripts.evaluate --limit 500   # 快速验证流程

# 4) 服务
python -m src.api            # Flask：http://127.0.0.1:6000
streamlit run src/app.py     # Streamlit：四个模型并排对比
```

不给权重也能跑：`src/predict.py`、`src/api.py`、`src/app.py` 会在模型缺失时返回明确的
`model_not_ready`，不会静默返回错误结果。

## 接口

| 方法 | 路径 | 说明 |
|---|---|---|
| GET | `/health` | 服务状态、就绪模型数、阈值 |
| GET | `/models` | 四个模型：是否就绪、体积、参数量、适用场景 |
| POST | `/predict` | `{"text": "...", "model": "fp32\|int8\|student\|pruned"}` |
| POST | `/predict_all` | 一次跑四个模型，返回各自标签与耗时 |

```bash
curl -s -X POST http://127.0.0.1:6000/predict \
  -H "Content-Type: application/json" \
  -d '{"text":"How to connect to a MySQL database using Python?","model":"student"}'
```

```json
{
  "model": "student",
  "labels": ["python", "mysql"],
  "top": [{"label": "mysql", "prob": 0.9132}, {"label": "python", "prob": 0.8871}],
  "threshold": 0.3,
  "latency_ms": 4.35
}
```

## 目录

```
src/
  config.py     路径与超参（全部可被环境变量覆盖），标签表读取
  data.py       txt 读取、DataLoader、collate（标题 → input_ids / multi-hot 标签）
  models.py     教师 BertMultiLabel 与学生 StudentMultiLabel
  metrics.py    阈值网格搜索、Micro-F1 / Hamming / P / R
  train.py      微调教师，按验证集 Micro-F1 存最优
  distill.py    多标签知识蒸馏（逐标签二元 KL + BCE）
  quantize.py   动态量化 + 阈值重搜
  prune.py      attention.query 全局 L1 剪枝
  predict.py    四个权重的统一推理入口（懒加载 + 缓存）
  api.py        Flask 服务
  app.py        Streamlit 对比页
data/
  prepare_data.py  原始 CSV → class.txt + 划分文件
  eda.py           标签分布 / 标签数 / 长度分布 + 共现统计
scripts/
  evaluate.py      四模型统一评测，产出 benchmark.json
docs/
  RESULTS.md       完整结果、实验过程与踩坑
  TEST-CASES.md    手工验证用例（接口与边界）
  figures/         数据分布图（由 data/eda.py 生成）
```

## 关键实现细节

- **多标签头**：`pooler_output → Linear(768, 20)` + `BCEWithLogitsLoss`，每个标签独立 sigmoid，
  评估用 Micro-F1 与 Hamming Loss。
- **阈值**：0.1–0.9 步长 0.05 网格搜索，按 Micro-F1 取最优；四个权重各搜各的，存进
  `src/config.py` 的 `THRESHOLDS_BY_MODEL`。
- **蒸馏**：教师 12 层 109.5 M 参数量，学生 2 层 / hidden 256 / 8 头 / intermediate 1024，
  **9.6 M**；损失为 `α·T²·KL(逐标签) + (1−α)·BCE`，T=2、α=0.5，学生用 5e-5 学习率。
- **量化**：`torch.quantization.quantize_dynamic(..., {nn.Linear}, dtype=torch.qint8)`——只压
  Linear，是 BERT 量化能拿到的「免费」收益；整条链路仍在 CPU 上跑。
- **剪枝**：`prune.global_unstructured` 对 12 层的 `attention.self.query` 做全局 L1 剪枝
  （30%），剪完 `prune.remove` 固化，报告稀疏度而不是只看 F1。

## 已知限制

- 只做**标题分类**，没有用正文；正文能再涨点，但与「压缩对比」这个主题无关，故意不加。
- 数据集是 StackOverflow 的英文技术问题，**20 个标签是按频次截断的**，长尾标签（如
  `ruby-on-rails`、`angularjs`）样本少，F1 明显低于头部标签。
- 剪枝目前只剪 `query` 权重，属于「结构化剪枝的入门做法」；要真正减小体积需要配合
  `torch.sparse` 或自定义推理算子，本项目只做到「精度无损」这一步，并把原因写清。
- CPU 延迟是在本机（RTX 4060 Laptop 同机的 CPU）上量的，绝对值换机器会变，**相对倍数**更可靠。

## License

MIT
