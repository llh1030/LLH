"""
第 5 步：向量检索版 —— 用语义相似度代替字符命中。

和 02_rag.py 的唯一区别是 retrieve()：同样切分、同样提示词，
只有「怎么找相关片段」换了。这样准确率的变化才能归因到检索。

为什么用 fastembed + bge-small-zh-v1.5：
- 纯 CPU 跑，不需要显卡
- 模型 90MB 左右，中文效果好
- 数据不出本机，不花钱

首次运行会自动下载模型。国内网络需要走镜像：
    PowerShell: $env:HF_ENDPOINT="https://hf-mirror.com"
    CMD:        set HF_ENDPOINT=https://hf-mirror.com

用法：
    python 04_vector.py                       # 交互式
    python 04_vector.py 国家奖学金奖金是多少   # 单问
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
    """和 02_rag.py 完全一样，保证对比公平。"""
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


def embed(texts):
    """把文本变成向量，返回 numpy 矩阵，每行一个向量。"""
    return np.array(list(get_model().embed(texts)), dtype=np.float32)


def cosine(a, b):
    """余弦相似度。向量已归一化时等价于点积。"""
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))


def build_index(chunks):
    """把所有片段预先算成向量。这一步只做一次，之后复用。"""
    return embed([c["text"] for c in chunks])


def retrieve_vector(question, chunks, index, k=TOP_K):
    """语义检索：算问题向量和每个片段向量的余弦相似度，取最高的 k 个。"""
    qv = embed([question])[0]
    scored = [(cosine(qv, index[i]), i) for i in range(len(chunks))]
    scored.sort(reverse=True)
    return [chunks[i] for _, i in scored[:k]], [s for s, _ in scored[:k]]


def main():
    chunks = load_chunks()
    print(f"正在把 {len(chunks)} 个片段转成向量...")
    index = build_index(chunks)
    print(f"完成，索引形状 {index.shape}（片段数 x 向量维度）\n")

    if len(sys.argv) > 1:
        questions = [" ".join(sys.argv[1:])]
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

        picked, scores = retrieve_vector(q, chunks, index)
        print("\n命中片段：")
        for c, s in zip(picked, scores):
            print(f"  [{s:.3f}] {c['text'][:45].replace(chr(10), ' ')}...")

        if questions is not None:
            break


if __name__ == "__main__":
    main()
