"""
把 docs/ 下的 .docx 转成 .txt，供 02_rag.py 读取。

为什么需要：.docx 本质是个 zip，02_rag.py 只读纯文本。
只保留正文段落，去掉表格和图片。

用法：
    python 00_docx2txt.py          # 只转换还没有 .txt 的 .docx
    python 00_docx2txt.py --force  # 强制重新转换，会覆盖已有的 .txt

注意：.txt 一旦被手工改过（比如脱敏），就不要再用 --force 重转，
否则手工修改会被 docx 原文覆盖回去。
"""
import glob
import html
import os
import re
import sys
import zipfile


def docx_to_text(path):
    with zipfile.ZipFile(path) as z:
        xml = z.read("word/document.xml").decode("utf-8")
    xml = re.sub(r"</w:p>", "\n", xml)   # 段落结束 -> 换行
    xml = re.sub(r"<[^>]+>", "", xml)    # 去掉所有标签
    text = html.unescape(xml)
    lines = [ln.strip() for ln in text.split("\n") if ln.strip()]
    return "\n".join(lines)


def main():
    force = "--force" in sys.argv
    for path in glob.glob(os.path.join("docs", "*.docx")):
        out = os.path.splitext(path)[0] + ".txt"
        if os.path.exists(out) and not force:
            print(f"跳过（已有 txt）：{os.path.basename(path)}")
            continue
        text = docx_to_text(path)
        with open(out, "w", encoding="utf-8") as f:
            f.write(text)
        print(f"{os.path.basename(path)}")
        print(f"  -> {os.path.basename(out)}  {len(text)} 字")


if __name__ == "__main__":
    main()
