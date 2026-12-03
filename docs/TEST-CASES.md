# 手工验证用例

模型权重不入库，所以下面的用例分两类：**不需要权重**（数据/指标/接口形状）和
**需要权重**（真实预测）。跑之前先 `pip install -r requirements.txt`。

## 一、不需要权重

| # | 操作 | 期望 |
|---|---|---|
| 1 | `python -c "from src.config import CLASS_LIST; print(len(CLASS_LIST))"` | `20`，顺序与 `data/class.txt` 一致 |
| 2 | `python -c "from src.config import THRESHOLDS_BY_MODEL as T; print(T)"` | 四个权重各有阈值，不是同一个数 |
| 3 | `python -m data.eda` | 打印 `样本数量：train 92744 / dev 11593 / test 11594`，`平均标签数：1.58` |
| 4 | `python -m src.predict` | 权重缺失时输出「跳过：…的权重不存在」，不抛异常退出 |
| 5 | `python -m src.api` 后 `curl /health` | `models_ready: 0`、`threshold: 0.35`、`max_len: 64` |
| 6 | `POST /predict` 空 body | 400 `{"error": "empty_text"}` |
| 7 | `POST /predict` 传 `model=nope` | 400 `{"error": "unknown_model"}` |
| 8 | `POST /predict` 合法文本但无权重 | 503 `{"error": "model_not_ready"}` |

## 二、需要权重（教师模型）

| # | 输入 | 期望 |
|---|---|---|
| 9 | `How to connect to a MySQL database using Python?` | 命中 `mysql` 与 `python`；Top-3 里出现 `sql` |
| 10 | `CSS: how to center a div horizontally?` | 命中 `css`，可能带 `html` |
| 11 | `NullPointerException when calling a method on a null object in Java` | 命中 `java` |
| 12 | `iPhone: CoreData not saving object` | 命中 `ios` 或 `iphone`（这两个标签在数据里高度共现） |
| 13 | 空字符串 / 纯空格 | 400 `empty_text`（不进入模型） |
| 14 | 500 字的超长英文段落 | 正常返回；输入按 `max_len=64` 截断，不报错 |
| 15 | 全中文「怎么连接 mysql 数据库」 | 返回某些标签（模型基于英文语料，中文效果差——这是数据决定的，不是 bug） |

## 三、压缩对比

| # | 操作 | 期望 |
|---|---|---|
| 16 | `python -m scripts.evaluate --limit 300` | 打印四行 `[key] F1 … CPU … MB`，随后 markdown 表，写入 `artifacts/benchmark.json` |
| 17 | 比较 `fp32` 与 `student` 的 `median_ms` | `student` 明显更快（本机约 13 倍） |
| 18 | 比较 `fp32` 与 `pruned` 的 `size_mb` | 二者相同（剪枝不改变 PyTorch 稠密张量体积） |
| 19 | `POST /predict_all` | 四个模型各返回一份结果；缺权重的那个给 `error` 而不是整体 500 |
| 20 | `streamlit run src/app.py` 点「四个一起比」 | 四张卡片并排，各自的阈值与耗时都显示出来 |

## 四、已知会「看起来像 bug」的现象

- **量化模型在 GPU 上不能跑**：`torch.quantization.quantize_dynamic` 的产物只支持 CPU，
  `scripts/evaluate.py` 里对 `int8` 固定用 CPU。要在 GPU 上用请换 `torch.ao` 的量化方案。
- **量化后评估反而更慢**（全量 11,594 条约 4.5 分钟）：int8 只有在 CPU 上、且 batch 大时
  才有收益；逐 batch 的推理开销与 fp32 接近。
- **`pruned` 的体积与 `fp32` 完全一样**：`prune.global_unstructured` 只是把权重置零，
  张量形状不变；想要体积收益必须上稀疏存储或稀疏算子。
- **阈值是 0.25/0.30/0.35 而不是 0.5**：多标签每个标签独立 sigmoid，0.5 偏保守，阈值低一点
  Micro-F1 更高——这也是为什么阈值要跟着权重一起存。
