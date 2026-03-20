import json
import os
from dataclasses import dataclass
from typing import List, Dict, Any, Optional

import pdfplumber
from pdf2image import convert_from_path
from PIL import Image

# OCR fallback
try:
    import pytesseract
except ImportError:
    pytesseract = None


def clamp(v: int, lo: int = 0, hi: int = 1000) -> int:
    return max(lo, min(hi, v))


def norm_box(
    x0: float, y0: float, x1: float, y1: float, w: float, h: float
) -> List[int]:
    """
    Normalize pixel coords to LayoutLM-style 0..1000
    """
    nx0 = clamp(int(1000 * x0 / w))
    ny0 = clamp(int(1000 * y0 / h))
    nx1 = clamp(int(1000 * x1 / w))
    ny1 = clamp(int(1000 * y1 / h))
    if nx1 < nx0:
        nx0, nx1 = nx1, nx0
    if ny1 < ny0:
        ny0, ny1 = ny1, ny0
    return [nx0, ny0, nx1, ny1]


def extract_tokens_pdfplumber(
    pdf_path: str, page_index: int, img_w: int, img_h: int
) -> Dict[str, Any]:
    """
    Extract tokens + boxes from PDF text layer (pdfplumber).
    Boxes are scaled into image pixel space, then normalized to 0..1000.
    """
    words: List[str] = []
    boxes: List[List[int]] = []

    with pdfplumber.open(pdf_path) as pdf:
        page = pdf.pages[page_index]
        pdf_w = float(page.width)
        pdf_h = float(page.height)

        extracted = page.extract_words(keep_blank_chars=False, use_text_flow=True)

        for wobj in extracted:
            text = (wobj.get("text") or "").strip()
            if not text:
                continue

            # PDF coords (origin top-left for extract_words)
            x0_pdf, x1_pdf = float(wobj["x0"]), float(wobj["x1"])
            top_pdf, bottom_pdf = float(wobj["top"]), float(wobj["bottom"])

            # Scale into image pixel coords
            x0_px = x0_pdf * (img_w / pdf_w)
            x1_px = x1_pdf * (img_w / pdf_w)
            y0_px = top_pdf * (img_h / pdf_h)
            y1_px = bottom_pdf * (img_h / pdf_h)

            words.append(text)
            boxes.append(norm_box(x0_px, y0_px, x1_px, y1_px, img_w, img_h))

    return {"words": words, "boxes": boxes}


def extract_tokens_ocr(page_image: Image.Image) -> Dict[str, Any]:
    """
    OCR fallback using Tesseract. Produces word-level tokens + pixel boxes -> normalized 0..1000.
    Requires: pip install pytesseract AND system tesseract installed.
    """
    if pytesseract is None:
        raise RuntimeError(
            "OCR fallback requested but pytesseract is not installed. pip install pytesseract"
        )

    img = page_image.convert("RGB")
    w, h = img.size

    data = pytesseract.image_to_data(img, output_type=pytesseract.Output.DICT)

    words: List[str] = []
    boxes: List[List[int]] = []

    n = len(data["text"])
    for i in range(n):
        txt = (data["text"][i] or "").strip()
        conf = data.get("conf", ["-1"] * n)[i]
        try:
            conf_val = float(conf)
        except Exception:
            conf_val = -1.0

        # skip empties + super low confidence
        if not txt or conf_val < 20:
            continue

        x = int(data["left"][i])
        y = int(data["top"][i])
        ww = int(data["width"][i])
        hh = int(data["height"][i])

        words.append(txt)
        boxes.append(norm_box(x, y, x + ww, y + hh, w, h))

    return {"words": words, "boxes": boxes}


def normalize_pdf(
    pdf_path: str,
    out_dir: str = "normalized_out",
    dpi: int = 200,
    ocr_fallback: bool = True,
    max_pages: Optional[int] = None,
) -> Dict[str, Any]:
    """
    PDF -> per-page tokens JSON:
      - renders page images (png)
      - extracts words+boxes via pdfplumber, else OCR fallback
    """
    os.makedirs(out_dir, exist_ok=True)
    images = convert_from_path(pdf_path, dpi=dpi)

    if max_pages is not None:
        images = images[:max_pages]

    pages_out: List[Dict[str, Any]] = []

    for page_index, pil_img in enumerate(images):
        pil_img = pil_img.convert("RGB")
        img_w, img_h = pil_img.size

        img_path = os.path.join(out_dir, f"page_{page_index + 1:03d}.png")
        pil_img.save(img_path)

        # 1) try text-layer tokens
        extracted = extract_tokens_pdfplumber(pdf_path, page_index, img_w, img_h)

        # 2) OCR fallback if needed
        if (not extracted["words"]) and ocr_fallback:
            extracted = extract_tokens_ocr(pil_img)

        pages_out.append(
            {
                "page": page_index + 1,
                "page_image_path": img_path,
                "image_w": img_w,
                "image_h": img_h,
                "words": extracted["words"],
                "boxes": extracted["boxes"],
            }
        )

    result = {
        "source_pdf": os.path.abspath(pdf_path),
        "dpi": dpi,
        "pages": pages_out,
    }

    out_json = os.path.join(out_dir, "tokens.json")
    with open(out_json, "w") as f:
        json.dump(result, f, indent=2)

    return result


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("pdf", help="Path to PDF")
    parser.add_argument("--out_dir", default="normalized_out")
    parser.add_argument("--dpi", type=int, default=200)
    parser.add_argument("--no_ocr", action="store_true", help="Disable OCR fallback")
    parser.add_argument("--max_pages", type=int, default=None)
    args = parser.parse_args()

    norm = normalize_pdf(
        args.pdf,
        out_dir=args.out_dir,
        dpi=args.dpi,
        ocr_fallback=not args.no_ocr,
        max_pages=args.max_pages,
    )

    print(f"Wrote: {os.path.join(args.out_dir, 'tokens.json')}")
    print(f"Pages: {len(norm['pages'])}")
    # show small preview of first page tokens
    if norm["pages"]:
        p0 = norm["pages"][0]
        print("First page sample tokens:", p0["words"][:30])
