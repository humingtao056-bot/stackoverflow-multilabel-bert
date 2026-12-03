"""把 Kaggle StackSample 的原始 CSV 加工成多标签训练数据。

输入（放到 data/ 下，从 Kaggle 下载 StackSample）：
    Questions.csv   列：Id, OwnerUserId, CreationDate, ClosedDate, Score, Title, Body
    Tags.csv        列：Id, Tag
    Answers.csv     列：不用（本项目只做标题分类）

输出：
    data/class.txt      出现频率最高的 20 个标签，每行一个
    data/train.txt      约 8 份，格式 `标题 \\t 标签1,标签2`
    data/dev.txt        约 1 份
    data/test.txt       约 1 份

用法：
    python -m data.prepare_data            # 每标签上限默认 3000
    python -m data.prepare_data --per-tag 6000   # 想用更大样本时
"""

from __future__ import annotations

import argparse
import re
from collections import Counter
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

DATA_DIR = Path(__file__).resolve().parent


def clean_title(text: str) -> str:
    """去掉 HTML 标签、把连续空白压成一个空格。"""
    if not isinstance(text, str):
        return ""
    text = re.sub(r"<[^>]+>", "", text)
    return re.sub(r"\s+", " ", text).strip()


def prepare(top_n: int = 20, per_tag: int = 3000, seed: int = 42) -> None:
    questions = pd.read_csv(DATA_DIR / "Questions.csv", usecols=["Id", "Title"], encoding="latin-1")
    tags = pd.read_csv(DATA_DIR / "Tags.csv", encoding="latin-1")

    questions["Title"] = questions["Title"].apply(clean_title)
    questions = questions[questions["Title"] != ""]

    # 同一个问题有多个标签：按 Id 聚合成列表
    grouped = tags.groupby("Id")["Tag"].apply(lambda items: sorted(set(items))).reset_index()
    grouped.columns = ["Id", "TagList"]
    merged = questions.merge(grouped, on="Id", how="inner")

    counter = Counter(tag for tag_list in merged["TagList"] for tag in tag_list)
    top_tags = [tag for tag, _ in counter.most_common(top_n)]
    (DATA_DIR / "class.txt").write_text("\n".join(top_tags) + "\n", encoding="utf-8")
    print(f"保留 {len(top_tags)} 个标签，频次最高：{top_tags[0]}（{counter[top_tags[0]]} 条）")

    merged["TagList"] = merged["TagList"].apply(lambda items: [tag for tag in items if tag in top_tags])
    merged = merged[merged["TagList"].apply(len) > 0]

    # 按标签分层采样：每个标签最多 per_tag 条，再去重（一条数据可能被多个标签抽中）
    picked = []
    for tag in top_tags:
        subset = merged[merged["TagList"].apply(lambda items, t=tag: t in items)]
        if len(subset) > per_tag:
            subset = subset.sample(n=per_tag, random_state=seed)
        picked.append(subset)
    final = pd.concat(picked).drop_duplicates(subset=["Id"]).sample(frac=1, random_state=seed).reset_index(drop=True)
    print(f"采样后 {len(final)} 条，平均标签数 {final['TagList'].apply(len).mean():.2f}")

    train, rest = train_test_split(final, test_size=0.2, random_state=seed)
    dev, test = train_test_split(rest, test_size=0.5, random_state=seed)

    def dump(frame: pd.DataFrame, name: str) -> None:
        lines = [f"{row.Title}\t{','.join(row.TagList)}" for row in frame.itertuples()]
        (DATA_DIR / name).write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(f"  {name}: {len(frame)} 条")

    print("划分 8:1:1")
    dump(train, "train.txt")
    dump(dev, "dev.txt")
    dump(test, "test.txt")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="StackSample → 多标签 txt 数据")
    parser.add_argument("--top-n", type=int, default=20, help="保留多少个高频标签")
    parser.add_argument("--per-tag", type=int, default=3000, help="每个标签最多采样多少条")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    prepare(args.top_n, args.per_tag, args.seed)
