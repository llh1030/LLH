"""
第 3 步：最小 RAG —— 切分、检索、带着片段提问。
故意不用任何 RAG 框架，全部手写，这样你能看清每一步在干什么。

运行：
    python 02_rag.py            # 交互式提问
    python 02_rag.py "问题"      # 直接问一句
"""
import os
import sys
import glob
import re

from openai import OpenAI

DOC_DIR = "docs"
CHUNK_SIZE = 300      # 每个片段的字符数
CHUNK_OVERLAP = 50    # 相邻片段重叠的字符数，避免把一句话切断
TOP_K = 3             # 每次取最相关的几段

client = OpenAI(
    api_key=os.environ["DEEPSEEK_API_KEY"],
    base_url="https://api.deepseek.com",
)

PROMPT = """你是一个严格依据材料回答问题的助手。

要求：
1. 只能根据下面提供的「材料」回答，不得使用你自己的知识补充。
2. 如果材料里找不到答案，必须直接回答：「材料中未提及」。
3. 回答末尾用「依据：文件名」注明出处。

材料：
{context}

问题：{question}
"""


def load_chunks():
    """读入 docs/ 下所有 txt，切成带重叠的片段。"""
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


def score(question, chunk_text):
    """最朴素的检索：数问题里的字在片段里出现了多少。"""
    q = set(re.findall(r"[\u4e00-\u9fffA-Za-z0-9]", question))
    c = chunk_text
    hit = sum(1 for ch in q if ch in c)
    return hit / (len(q) + 1)


def retrieve(question, chunks, k=TOP_K):
    ranked = sorted(chunks, key=lambda c: score(question, c["text"]), reverse=True)
    return ranked[:k]


def ask(question, chunks):
    picked = retrieve(question, chunks)
    context = "\n\n---\n\n".join(f"[{c['source']}]\n{c['text']}" for c in picked)

    resp = client.chat.completions.create(
        model="deepseek-flash",
        messages=[{"role": "user", "content": PROMPT.format(context=context, question=question)}],
        extra_body={"thinking": {"type": "disabled"}},
    )
    return resp.choices[0].message.content, picked, resp.usage


def main():
    chunks = load_chunks()
    print(f"已加载 {len(chunks)} 个片段，来自 {DOC_DIR}/ 目录\n")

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

        answer, picked, usage = ask(q, chunks)
        print("\n命中片段：")
        for c in picked:
            print(f"  [{c['source']}] {c['text'][:40].replace(chr(10), ' ')}...")
        print(f"\n答：{answer}")
        print(f"\n本次用量：输入 {usage.prompt_tokens} / 输出 {usage.completion_tokens}\n")

        if questions is not None:
            break


if __name__ == "__main__":
    main()
