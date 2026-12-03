"""数据探查：多标签分布、标题长度分布、标签共现。

产出三张图到 docs/figures/，并在终端打印关键统计。
    python -m data.eda
"""

from __future__ import annotations

import itertools
from collections import Counter
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

DATA_DIR = Path(__file__).resolve().parent
FIG_DIR = DATA_DIR.parent / "docs" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)


def load_rows(name: str) -> list[list[str]]:
    rows = []
    for line in (DATA_DIR / name).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        title, tag_part = line.split("\t")
        rows.append([title, *tag_part.split(",")])
    return rows


def main() -> None:
    classes = (DATA_DIR / "class.txt").read_text(encoding="utf-8").split()
    train = load_rows("train.txt")
    dev = load_rows("dev.txt")
    test = load_rows("test.txt")
    total = train + dev + test
    print(f"样本数量：train {len(train)} / dev {len(dev)} / test {len(test)} / 合计 {len(total)}")
    print(f"标签数量：{len(classes)}")

    tag_counts = Counter(tag for row in total for tag in row[1:])
    counts_per_sample = np.array([len(row) - 1 for row in total])
    print(f"平均标签数：{counts_per_sample.mean():.2f}，1 个标签占 {(counts_per_sample == 1).mean():.1%}")
    print(f"最常见 5 个标签：{tag_counts.most_common(5)}")

    lengths = np.array([len(row[0].split()) for row in total])
    print(f"长度（词）：中位 {np.median(lengths):.0f}，95 分位 {np.percentile(lengths, 95):.0f}，99 分位 {np.percentile(lengths, 99):.0f}")

    # 图 1：标签分布
    ordered = sorted(tag_counts.items(), key=lambda item: item[1])
    names = [name for name, _ in ordered]
    values = [value for _, value in ordered]
    fig, ax = plt.subplots(figsize=(8, 7))
    ax.barh(names, values, color="#4C78A8")
    ax.set_xlabel("samples")
    ax.set_title("label distribution (top-20)")
    for y, value in enumerate(values):
        ax.text(value + max(values) * 0.01, y, str(value), va="center", fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "label_distribution.png", dpi=160)
    plt.close(fig)

    # 图 2：每条样本的标签数分布
    fig, ax = plt.subplots(figsize=(7, 4))
    unique, counts = np.unique(counts_per_sample, return_counts=True)
    ax.bar(unique, counts, color="#F58518")
    ax.set_xlabel("labels per sample")
    ax.set_ylabel("samples")
    ax.set_title(f"multi-label distribution (mean {counts_per_sample.mean():.2f})")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "labels_per_sample.png", dpi=160)
    plt.close(fig)

    # 图 3：标题长度分布
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(lengths, bins=60, color="#54A24B")
    ax.axvline(64, color="#D62728", linestyle="--", label="max_len=64")
    ax.set_xlabel("words")
    ax.set_ylabel("samples")
    ax.set_title("title length distribution")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIG_DIR / "title_length.png", dpi=160)
    plt.close(fig)

    # 标签共现（只看前 10 对）
    pairs = Counter()
    for row in total:
        for left, right in itertools.combinations(sorted(set(row[1:])), 2):
            pairs[(left, right)] += 1
    print("最常见的标签组合：")
    for (left, right), count in pairs.most_common(10):
        print(f"  {left} + {right}: {count}")
    print(f"图片已写入 {FIG_DIR}")


if __name__ == "__main__":
    main()
