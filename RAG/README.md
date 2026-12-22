# 奖学金 RAG 练手项目

## 文件说明

| 文件 | 作用 |
|---|---|
| `00_docx2txt.py` | 把 docs/ 里的 .docx 转成 .txt（已有 txt 会跳过，--force 强制重转） |
| `01_hello.py` | 验证 DeepSeek API 能连通 |
| `02_rag.py` | 基线版 RAG：字符命中检索 |
| `03_eval.py` | 评测脚本，可切换检索方式做对比 |
| `04_vector.py` | 向量检索版：语义相似度替代字符命中 |
| `05_hybrid.py` | 混合检索版：字符 + 向量加权融合（先归一化） |
| `questions.csv` | 评测集：问题 / 标准答案要点 / 类型 / 类别 |
| `eval_result_*.csv` | 各次评测的逐题明细（自动生成） |
| `docs/` | 语料目录，放学校真实文件（已脱敏） |

## 环境准备

```
pip install openai fastembed
```

两个环境变量，每次开新终端都要重设：

```
$env:DEEPSEEK_API_KEY="sk-你的key"
$env:HF_ENDPOINT="https://hf-mirror.com"
```

**第二个是必须的** —— huggingface.co 在国内不通，模型要走 hf-mirror 镜像，
否则会报 `Could not load model BAAI/bge-small-zh-v1.5 from any source`。
CMD 里把 `$env:X="v"` 换成 `set X=v`。

## 怎么跑

**第 1 步：验证 API**
```
python 01_hello.py
```

**第 2 步：跑基线 RAG**
```
python 02_rag.py                    # 交互式，问完按 q 退出
python 02_rag.py 国家奖学金多少钱    # 直接问一句
```

**第 3 步：拿基线准确率**
```
python 03_eval.py
```
12 题 × 2 次调用（提问 + 判卷）≈ 24 次，不到一分钱。

**第 4 步：对比检索方式**
```
python 04_vector.py 国家奖学金奖金是多少   # 先看命中片段变没变
python 05_hybrid.py --w 0.5 国家奖学金奖金是多少
python 03_eval.py compare                  # 字符 vs 向量
python 03_eval.py hybrid 0.5               # 混合检索，指定向量权重
python 03_eval.py hybrid sweep             # 扫描 w=0.3/0.5/0.7
```

首次跑 04/05 会下载约 90MB 模型到 `E:\Temp\fastembed_cache`，之后复用不再下载。

## 当前评测结果（65 题）

| 检索方式 | 准确率 | 强项 | 弱项 |
|---|---|---|---|
| 字符命中 | 87.7% | 条件、兼得、金额 | 时间、变体 |
| 向量检索 | 84.6% | 变体 4/4、时间 7/8 | 条件 8/14、兼得 3/5 |

两者失败模式不重叠，所以下一步是混合检索。详见 `05_hybrid.py` 头部注释。

## 常见问题

- **`KeyError: 'DEEPSEEK_API_KEY'`** — 环境变量没设，或换了新终端窗口。
- **`Could not load model ... from any source`** — `HF_ENDPOINT` 没设。检查是否设成了 `https://hf-mirror.com`。
- **`ModuleNotFoundError: No module named 'openai'`** — 依赖没装。
- **回答「材料中未提及」** — 两种可能：检索没找到相关片段（真错），或文档里确实没有（对）。靠评测集里的 trap 题区分。
- **模型名别写 deepseek-chat** — 该名称 2026 年 7 月已退役，现用 `deepseek-flash`。
- **改了 docs/ 里的 txt 后** — 直接跑 02/03/04 即可；`00_docx2txt.py` 默认不覆盖已有 txt。

## 语料注意事项

- 加新 docx 时先跑 `python 00_docx2txt.py`
- 上传 GitHub 前确认已删除真实姓名、学号、联系方式
