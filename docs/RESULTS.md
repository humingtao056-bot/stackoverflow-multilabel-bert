# 实验结果与过程记录

所有数字都在同一台机器上测得（RTX 4060 Laptop 8 GB + 同机 CPU），测试集 11,594 条，
权重来自同一次微调，评估脚本 `scripts/evaluate.py` 一次性跑完四个模型。

## 一、主结果

| 方案 | 阈值 | Micro-F1 | Hamming | Precision | Recall | 体积 | 参数量 | CPU 单条 |
|---|---|---|---|---|---|---|---|---|
| 原始 BERT（fp32） | 0.35 | **0.6866** | **0.0498** | 0.6828 | 0.6904 | 417.8 MB | 109.5 M | 59.4 ms |
| 动态量化（int8） | 0.25 | 0.6549 | 0.0545 | 0.6562 | 0.6535 | 173.1 MB | 109.5 M | 50.3 ms |
| 知识蒸馏（2 层学生） | 0.30 | 0.6694 | 0.0547 | 0.6410 | 0.7004 | 36.6 MB | 9.6 M | **5.2 ms** |
| 剪枝（query 30%） | 0.35 | 0.6864 | 0.0498 | 0.6831 | 0.6896 | 417.8 MB | 109.5 M | 59.2 ms |

关键比值：

- 量化：体积 **2.41x** 变小，F1 −0.0317，CPU 只快 **1.18x**。
- 蒸馏：体积 **11.4x**、参数量 **11.4x**、CPU **11.5x** 更快，F1 −0.0172。
- 剪枝：F1 −0.0002（几乎无损），体积 **1.0x**（不变）。

所以「压缩」要分成两件事看：**省显存/省存储**（量化 + 蒸馏都有效）与
**降延迟**（只有改结构有效，即蒸馏）。

## 二、为什么量化几乎不提速

BERT-base 的推理时间分布在 Attention 的矩阵乘、LayerNorm、GELU 与残差上，而
`quantize_dynamic` 只把 `nn.Linear` 的权重压成 int8，激活仍是 fp32，每一层都要在
「int8 权重 → fp32 计算」之间来回转换。实测结果与此一致：

- 体积确实从 417.8 MB 掉到 173.1 MB（权重占大头）；
- 但 CPU 单条只从 59.4 ms 到 50.3 ms，**1.18 倍**，远不是宣传里的「2–4 倍」。

要拿到真实加速需要：静态量化（QDQ 校准，把激活也量化）、`torch.ao` + 专门的 int8 kernel，
或者直接换 ONNX Runtime / OpenVINO 这类带 int8 后端的推理引擎。本项目只做 PyTorch 原生方案，
并把差距如实写下来。

另外量化模型**只能在 CPU 上跑**，评估 11,594 条要 268 秒（fp32 在 GPU 上只要 26 秒），
这也是动态量化的现实代价之一。

## 三、蒸馏是唯一「三项全赢」的方案

学生结构：12 层 / hidden 768 → **2 层 / hidden 256 / 8 头 / intermediate 1024**，
参数量 109.5 M → **9.6 M**，词表沿用教师的 tokenizer（30522），避免 embedding 对不齐。

蒸馏损失（多标签版本）：对 20 个标签逐个做二元 KL，再与 BCE 加权：

```
loss = α · T² · mean_over_labels( KL( sigmoid(z_t/T) ‖ sigmoid(z_s/T) ) ) + (1−α) · BCE(z_s, y)
```

取 T=2、α=0.5、学生 lr=5e-5（教师 lr=2e-5），3–6 轮即可收敛。

结果 F1 0.6694（教师 0.6866），**只掉 1.7 个点**，但体积拿回 11.4 倍、延迟拿回 11.5 倍。
它的 Recall（0.7004）甚至比教师高——阈值 0.30 更激进，代价是 Precision 掉到 0.6410。
这正是「同一套指标下不同的取舍」：如果业务更怕漏标，学生模型反而更合适。

## 四、剪枝：精度无损，但体积不变

对 12 层的 `attention.self.query` 做全局 L1 剪枝 30%，`prune.remove` 固化后：

- F1 0.6866 → **0.6864**，Hamming 完全不变；
- 稀疏度 30%（仅 query 层），但 `state_dict` 里的张量形状不变，**文件大小一模一样**。

原因是 `prune.global_unstructured` 只是把权重置零，PyTorch 的稠密张量不会自动压缩。
向量化收益必须配合 `torch.sparse` / 自定义 kernel / 结构化剪枝（直接删头或删层）才能兑现。
这一点在面试里也常被追问：「剪枝了为什么模型没变小」——答案就在这里。

## 五、阈值：四个模型不能共用一个

验证集上按 0.1–0.9 步长 0.05 网格搜索 Micro-F1：

| 模型 | 最优阈值 | 验证集 Micro-F1 |
|---|---|---|
| fp32 | 0.35 | 0.6903 |
| int8 | 0.25 | — |
| student | 0.30 | — |
| pruned | 0.35 | 0.6903 |

原因是压缩改变了 logits 的尺度：int8 的权重被量化后整体概率偏低，阈值必须下调；
学生模型容量小、分布更平，0.30 最优。共用 0.5 会白丢 1–2 个点，共用 0.35 对 int8 也不最优。

阈值存在 `src/config.py` 的 `THRESHOLDS_BY_MODEL` 里，推理和评估都从这里取，避免"训练时
0.35、上线时 0.5"这种低级错误。

## 六、数据与切分

- 原始 StackSample 的 `Questions.csv`（约 1.9 GB）+ `Tags.csv`（65 MB），按标签频次取 Top-20。
- 按标签分层采样，每标签上限 3,000 条后按 Id 去重，得 **92,744 / 11,593 / 11,594**（8:1:1）。
- 平均 **1.58 个标签/条**，55.5% 是单标签，最长尾的标签是 `angularjs` 与 `ruby-on-rails`。
- 标题长度（词）中位 8、p95 15、p99 19，所以 `max_len=64` 不会截断（token 数通常是词的 1.3 倍左右）。

> 试过每标签 6,000 条的版本（约 4.7 万训练样本）：验证集 Micro-F1 提升不到 0.5 个点，
> 但训练时间翻倍、长尾标签仍只有几百条。最终交付的是 3,000 版本，够用且跑得快。

## 七、复现步骤

```bash
pip install -r requirements.txt
python -m data.prepare_data --per-tag 3000   # 需要先放好 Questions.csv / Tags.csv
python -m data.eda
python -m src.train                          # 教师，GPU 3 轮
python -m src.distill                        # 学生
python -m src.quantize
python -m src.prune
python -m scripts.evaluate                   # 全量 11,594 条，产 benchmark.json
```

单跑流程验证可以用 `python -m scripts.evaluate --limit 500`（约 1 分钟）。

## 八、复现时踩过的坑

1. **int8 权重不能直接 `load_state_dict` 到 fp32 模型**：量化模型存的是打包后的结构，
   必须先有 fp32 权重再现场量化。`src/predict.py` 里 int8 分支就是现量化，不复用磁盘权重。
2. **量化模型 `model.to("cuda")` 会报 dispatch 错误**：动态量化产物只支持 CPU，
   评估脚本里对 int8 固定 `device="cpu"`。
3. **预测函数拿到的模型可能已经被别的脚本挪到 GPU**：`predict_one` 里加了
   `if next(model.parameters()).device != CPU: model.to(CPU)`，否则 CPU 输入 + GPU 权重会报
   `Expected all tensors to be on the same device`。
4. **`f1_score` 传 list 会报 `'>' not supported between 'list' and 'float'`**：指标函数统一
   用 `np.asarray` 收口，避免调用方踩坑。
5. **参数量不能直接数 int8 权重**：打包格式数出来是 23.87 M，真实结构仍是 109.5 M，
   报告时按 fp32 结构计，否则会误导读者。
