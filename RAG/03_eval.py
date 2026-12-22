"""
第 4 步：评测脚本 —— 自动跑完 questions.csv，算出准确率。

为什么需要：改完代码后你必须能一句话知道「是真变好了还是运气」。
没有这个数字，后面所有优化都是凭感觉。

用法：
    python 03_eval.py            # 默认跑 02_rag.py 的字符检索
    python 03_eval.py vector     # 跑 04_vector.py 的向量检索
    python 03_eval.py compare    # 两种都跑，直接对比

结果存到 eval_result_<模式>.csv，方便前后对比。
"""
import csv
import importlib.util
import os
import sys

from openai import OpenAI

JUDGE_PROMPT = """你是判卷老师。判断学生回答是否答对了问题。

问题：{question}
标准答案：{gold}
学生回答：{pred}

判卷规则：
1. 只看「问题问的是什么」。标准答案里可能含有问题没问的补充信息，
   学生没答那些补充信息，不算错。
2. 学生回答覆盖了问题所问的核心内容，就算正确，不要求措辞一致。
3. 学生回答里有多余信息（哪怕是错的细节），只要核心内容答对，仍算正确。
4. 如果标准答案本身是「材料中未提及」，学生回答「未提及」「没有提到」「无法确定」
   等表达都算正确；但如果学生编造了具体内容，算错误。
5. 核心内容答错、答反，或学生说「未提及」而标准答案其实有内容，算错误。
6. 拿不准时倾向于判正确——宁可放过，不要误杀。

只输出一个词：正确 或 错误。不要输出其他任何内容。"""

client = OpenAI(
    api_key=os.environ["DEEPSEEK_API_KEY"],
    base_url="https://api.deepseek.com",
)


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def rag_prompt(context, question):
    """和 02_rag.py 里用的提示词保持一致，保证对比公平。"""
    return f"""你是一个严格依据材料回答问题的助手。

要求：
1. 只能根据下面提供的「材料」回答，不得使用你自己的知识补充。
2. 如果材料里找不到答案，必须直接回答：「材料中未提及」。
3. 回答末尾用「依据：文件名」注明出处。

材料：
{context}

问题：{question}
"""


def judge(question, gold, pred):
    resp = client.chat.completions.create(
        model="deepseek-flash",
        messages=[{"role": "user",
                   "content": JUDGE_PROMPT.format(question=question, gold=gold, pred=pred)}],
        extra_body={"thinking": {"type": "disabled"}},
    )
    return "正确" in resp.choices[0].message.content


def make_asker(mode, w=0.5):
    """返回一个 ask(question) 函数，内部用指定检索方式。"""
    if mode == "char":
        rag = load_module("rag_char", "02_rag.py")
        chunks = rag.load_chunks()
        return (lambda q: rag.ask(q, chunks)[0]), len(chunks)

    if mode == "vector":
        vec = load_module("rag_vec", "04_vector.py")
        chunks = vec.load_chunks()
        index = vec.build_index(chunks)

        def ask(q):
            picked, _ = vec.retrieve_vector(q, chunks, index)
            context = "\n\n---\n\n".join(f"[{c['source']}]\n{c['text']}" for c in picked)
            resp = client.chat.completions.create(
                model="deepseek-flash",
                messages=[{"role": "user", "content": rag_prompt(context, q)}],
                extra_body={"thinking": {"type": "disabled"}},
            )
            return resp.choices[0].message.content

        return ask, len(chunks)

    if mode == "hybrid":
        hyb = load_module("rag_hyb", "05_hybrid.py")
        chunks = hyb.load_chunks()
        index = hyb.build_index(chunks)

        def ask(q):
            picked, _ = hyb.retrieve_hybrid(q, chunks, index, w=w)
            context = "\n\n---\n\n".join(f"[{c['source']}]\n{c['text']}" for c in picked)
            resp = client.chat.completions.create(
                model="deepseek-flash",
                messages=[{"role": "user", "content": rag_prompt(context, q)}],
                extra_body={"thinking": {"type": "disabled"}},
            )
            return resp.choices[0].message.content

        return ask, len(chunks)

    raise ValueError(mode)


LABELS = {"char": "字符命中检索", "vector": "向量检索"}


def run_eval(mode, rows, w=0.5):
    ask, n_chunks = make_asker(mode, w=w)
    label = LABELS.get(mode, f"混合检索(w={w})")
    print(f"\n{'=' * 52}")
    print(f"【{label}】语料 {n_chunks} 片段，评测 {len(rows)} 题")
    print("=" * 52)

    results = []
    for i, row in enumerate(rows, 1):
        q, gold, kind = row["问题"], row["标准答案要点"], row["类型"]
        cat = row.get("类别", "未分类")
        answer = ask(q)
        ok = judge(q, gold, answer)
        results.append({"问题": q, "类型": kind, "类别": cat, "标准答案": gold,
                        "模型回答": answer, "判分": "正确" if ok else "错误"})
        print(f"[{i}/{len(rows)}] {'✓' if ok else '✗'} [{cat}] {q}")
        if not ok:
            print(f"      标准：{gold}")
            print(f"      回答：{answer.strip()[:110]}")

    correct = sum(1 for r in results if r["判分"] == "正确")
    total = len(results)
    acc = correct / total * 100
    print(f"\n>>> {label} 准确率：{correct}/{total} = {acc:.1f}%")

    # 按类别拆开看：总分看不出哪类问题最容易错
    by_cat = {}
    for r in results:
        by_cat.setdefault(r["类别"], []).append(r)
    print("    按类别：")
    for cat, rs in sorted(by_cat.items(), key=lambda kv: sum(1 for r in kv[1] if r["判分"] == "正确") / len(kv[1])):
        n = sum(1 for r in rs if r["判分"] == "正确")
        print(f"      {cat:<4} {n}/{len(rs)}  {n / len(rs) * 100:.0f}%")

    out = f"eval_result_{mode}.csv" if mode != "hybrid" else f"eval_result_hybrid_w{int(w * 100)}.csv"
    with open(out, "w", encoding="utf-8-sig", newline="") as f:
        dw = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        dw.writeheader()
        dw.writerows(results)
    print(f"    明细 -> {out}")
    return acc


def main():
    rows = list(csv.DictReader(open("questions.csv", encoding="utf-8-sig")))
    args = sys.argv[1:]
    mode = args[0] if args else "char"

    if mode == "hybrid":
        # python 03_eval.py hybrid 0.5  或  python 03_eval.py hybrid sweep
        sub = args[1] if len(args) > 1 else "0.5"
        weights = [0.3, 0.5, 0.7] if sub == "sweep" else [float(sub)]
        accs = {}
        for w in weights:
            accs[w] = run_eval("hybrid", rows, w=w)
        if len(weights) > 1:
            print(f"\n{'=' * 52}")
            print("权重扫描结果（w = 向量权重）：")
            for w, a in accs.items():
                print(f"  w={w}  {a:.1f}%")
            print("=" * 52)
        return

    if mode == "compare":
        a = run_eval("char", rows)
        b = run_eval("vector", rows)
        print(f"\n{'=' * 52}")
        print(f"字符命中 {a:.1f}%  →  向量检索 {b:.1f}%   变化 {b - a:+.1f} 个百分点")
        print("=" * 52)
    else:
        run_eval(mode, rows)


if __name__ == "__main__":
    main()
