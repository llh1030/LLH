"""
把扫描版 PDF 逐页 OCR 成 txt。

为什么需要：学生手册是扫描件，220 页里没有文本层，直接读只能拿到图片。
这里用 PyMuPDF 把每页渲染成图，再用 RapidOCR（基于 onnxruntime，纯 CPU）识别中文。

依赖：
    pip install pymupdf rapidocr-onnxruntime

用法：
    python 06_pdf_ocr.py                       # 全部页
    python 06_pdf_ocr.py --pages 1-5           # 只处理第 1 到 5 页（先试水）
    python 06_pdf_ocr.py --pages 1-5 --out test.txt
    python 06_pdf_ocr.py --dpi 300             # 提高清晰度，慢但准

注意：
- 扫描件 OCR 一定有错字。中文常见错误是形近字（如「己/已」「未/末」），
  这些错字会直接变成 RAG 语料里的噪声，影响检索准确率。
- 跑完请抽查几页，确认错字率可接受再全量处理。
"""
import argparse
import glob
import os
import sys

import fitz  # PyMuPDF
from rapidocr_onnxruntime import RapidOCR

DPI = 200


def find_pdf():
    pdfs = sorted(glob.glob(os.path.join("docs", "*.pdf")))
    if not pdfs:
        sys.exit("docs/ 下没有找到 PDF")
    return pdfs[0]


def parse_pages(spec, total):
    """把 '1-5' 或 '1,3,5' 或 '1-5,10' 解析成页码列表（从 1 开始）。"""
    pages = []
    for part in spec.split(","):
        part = part.strip()
        if "-" in part:
            a, b = part.split("-", 1)
            pages.extend(range(int(a), int(b) + 1))
        else:
            pages.append(int(part))
    return [p for p in pages if 1 <= p <= total]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pdf", help="指定 PDF 路径，默认取 docs/ 下第一个")
    ap.add_argument("--pages", help="页码范围，如 1-5 或 1,3,5；默认全部")
    ap.add_argument("--out", help="输出 txt 路径，默认与 PDF 同名")
    ap.add_argument("--dpi", type=int, default=DPI, help=f"渲染清晰度，默认 {DPI}")
    args = ap.parse_args()

    pdf_path = args.pdf or find_pdf()
    out_path = args.out or os.path.splitext(pdf_path)[0] + ".txt"

    doc = fitz.open(pdf_path)
    total = len(doc)
    pages = parse_pages(args.pages, total) if args.pages else list(range(1, total + 1))

    print(f"PDF：{os.path.basename(pdf_path)}")
    print(f"共 {total} 页，本次处理 {len(pages)} 页，{args.dpi} DPI")
    print(f"输出：{out_path}\n")

    ocr = RapidOCR()
    zoom = args.dpi / 72.0
    mat = fitz.Matrix(zoom, zoom)

    lines_out = []
    for n, pno in enumerate(pages, 1):
        page = doc[pno - 1]
        pix = page.get_pixmap(matrix=mat)
        img = pix.tobytes("png")

        result, _ = ocr(img)
        texts = [r[1] for r in result] if result else []
        body = "\n".join(texts).strip()

        lines_out.append(f"\n===== 第 {pno} 页 =====\n{body}")
        print(f"[{n}/{len(pages)}] 第 {pno} 页：{len(texts)} 行，{len(body)} 字")

        if n % 20 == 0:
            with open(out_path, "w", encoding="utf-8") as f:
                f.write("\n".join(lines_out))
            print("    （已阶段性保存）")

    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines_out))

    total_chars = sum(len(x) for x in lines_out)
    print(f"\n完成：{out_path}，共 {total_chars} 字")
    print("请抽查几页确认错字率，再决定是否全量处理。")


if __name__ == "__main__":
    main()
