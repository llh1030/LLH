"""
第 6 步：混合检索 —— 字符得分与向量得分加权融合。

为什么需要（基于 65 题实测数据）：
  字符命中 87.7%  向量检索 84.6%   总分向量更低，但分类别是互补的：
    字符胜在专有名词区分（条件类 11/14、兼得类 5/5）
    向量胜在语义泛化    （变体类 4/4、时间类 7/8）
  两者失败模式不重叠，融合后理论上能同时拿到两边优势。

关键实现细节 —— 归一化：
  实测同一问题下，字符得分跨度 0.20~0.80，向量跨度 0.455~0.774。
  字符的方差大得多，直接加权会被它主导。
  所以先各自 min-max 归一化到 0~1，再加权。

用法：
    python 05_hybrid.py                        # 交互式，w=0.5
    python 05_hybrid.py --w 0.7                # 指定向量权重
    python 05_hybrid.py 国家奖学金奖金是多少    # 单问
"""
import glob
import os
import re
import sys

import numpy as np
from fastembed import TextEmbedding

MODEL_NAME = "BAAI/bge-small-zh-v1.5"
DOC_DIR = "docs"
CHUNK_SIZE = 300
CHUNK_OVERLAP = 50
TOP_K = 3
DEFAULT_W = 0.5   # 向量权重，字符权重为 1-w

# 缓存必须放在稳定位置。fastembed 默认写到系统临时目录（E:\Temp），
# 临时目录被清理后模型就没了，下次运行要重新下载，且经常撞镜像限流。
# 可用环境变量 RAG_MODEL_CACHE 覆盖。
CACHE_DIR = os.environ.get("RAG_MODEL_CACHE") or os.path.join(
    os.path.expanduser("~"), ".cache", "fastembed"
)

_model = None


def get_model():
    global _model
    if _model is None:
        os.makedirs(CACHE_DIR, exist_ok=True)
        _model = TextEmbedding(model_name=MODEL_NAME, cache_dir=CACHE_DIR)
    return _model


def load_chunks():
    """与 02_rag.py / 04_vector.py 完全一致，保证对比公平。"""
    chunks = []
    for path in sorted(glob.glob(os.path.join(DOC_DIR, "*.txt"))):
        text = open(path, encoding="utf-8").read()
        text = re.sub(r"\n{3,}", "\n\n", text)
        name = os.path.basename(path)
        start = 0
        while start < len(text):
            piece = text[start:start + CHUNK_SIZE]
            if piece.strip():
                chunks.append({"source": name, "text": piece})
            start += CHUNK_SIZE - CHUNK_OVERLAP
    return chunks


def char_score(question, chunk_text):
    """与 02_rag.py 的 score() 完全一致。"""
    q = set(re.findall(r"[\u4e00-\u9fffA-Za-z0-9]", question))
    return sum(1 for ch in q if ch in chunk_text) / (len(q) + 1)


def embed(texts):
    return np.array(list(get_model().embed(texts)), dtype=np.float32)


def build_index(chunks):
    return embed([c["text"] for c in chunks])


def normalize(scores):
    """min-max 归一化到 0~1。全部相同则返回全 0.5，避免除零。"""
    arr = np.asarray(scores, dtype=np.float32)
    lo, hi = float(arr.min()), float(arr.max())
    if hi - lo < 1e-9:
        return np.full_like(arr, 0.5)
    return (arr - lo) / (hi - lo)


def retrieve_hybrid(question, chunks, index, w=DEFAULT_W, k=TOP_K):
    """返回 (命中片段, 融合得分, 各分项得分)。"""
    cs = np.array([char_score(question, c["text"]) for c in chunks], dtype=np.float32)

    qv = embed([question])[0]
    vs = np.array([
        float(np.dot(qv, index[i]) / (np.linalg.norm(qv) * np.linalg.norm(index[i]) + 1e-9))
        for i in range(len(chunks))
    ], dtype=np.float32)

    cn, vn = normalize(cs), normalize(vs)
    fused = w * vn + (1 - w) * cn

    order = np.argsort(-fused)[:k]
    picked = [chunks[i] for i in order]
    detail = [{"fused": float(fused[i]), "char": float(cs[i]), "vec": float(vs[i]),
               "char_n": float(cn[i]), "vec_n": float(vn[i])} for i in order]
    return picked, detail


def main():
    w = DEFAULT_W
    args = sys.argv[1:]
    if "--w" in args:
        i = args.index("--w")
        w = float(args[i + 1])
        args = args[:i] + args[i + 2:]

    chunks = load_chunks()
    print(f"正在把 {len(chunks)} 个片段转成向量...")
    index = build_index(chunks)
    print(f"完成。向量权重 w={w}，字符权重 {1 - w:.2f}\n")

    if args:
        questions = [" ".join(args)]
    else:
        print("输入问题，回车提问；输入 q 退出。\n")
        questions = None

    while True:
        if questions is None:
            q = input("问：").strip()
            if q.lower() in ("q", "quit", "exit"):
                break
            if not q:
                continue
        else:
            q = questions[0]

        picked, detail = retrieve_hybrid(q, chunks, index, w=w)
        print("\n命中片段（融合=加权归一化分，字符/向量为原始分）：")
        for c, d in zip(picked, detail):
            print(f"  [融合{d['fused']:.3f} | 字符{d['char']:.3f}→{d['char_n']:.2f} "
                  f"| 向量{d['vec']:.3f}→{d['vec_n']:.2f}] {c['text'][:40].replace(chr(10), ' ')}...")

        if questions is not None:
            break


if __name__ == "__main__":
    main()
