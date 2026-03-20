import json
import os
from typing import List, Dict, Any, Optional

from PIL import Image

# OCR fallback
try:
    import pytesseract
    pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
except ImportError:
    pytesseract = None


def clamp(v: int, lo: int = 0, hi: int = 1000) -> int:
    return max(lo, min(hi, v))


def norm_box(
    x0: float, y0: float, x1: float, y1: float, w: float, h: float
) -> List[int]:
    nx0 = clamp(int(1000 * x0 / w))
    ny0 = clamp(int(1000 * y0 / h))
    nx1 = clamp(int(1000 * x1 / w))
    ny1 = clamp(int(1000 * y1 / h))
    if nx1 < nx0:
        nx0, nx1 = nx1, nx0
    if ny1 < ny0:
        ny0, ny1 = ny1, ny0
    return [nx0, ny0, nx1, ny1]


def extract_tokens_ocr(page_image: Image.Image) -> Dict[str, Any]:
    if pytesseract is None:
        raise RuntimeError("pytesseract not installed. Run: pip install pytesseract")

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

        if not txt or conf_val < 20:
            continue

        x = int(data["left"][i])
        y = int(data["top"][i])
        ww = int(data["width"][i])
        hh = int(data["height"][i])

        words.append(txt)
        boxes.append(norm_box(x, y, x + ww, y + hh, w, h))

    return {"words": words, "boxes": boxes}


def normalize_image(
    image_path: str,
    out_dir: str = "normalized_out",
) -> Dict[str, Any]:
    """
    Image -> tokens.json (single page)
    """
    os.makedirs(out_dir, exist_ok=True)

    img = Image.open(image_path).convert("RGB")
    img_w, img_h = img.size

    # Save a normalized copy (optional but keeps output consistent)
    out_img_path = os.path.join(out_dir, "page_001.png")
    img.save(out_img_path)

    extracted = extract_tokens_ocr(img)

    result = {
        "source_image": os.path.abspath(image_path),
        "pages": [
            {
                "page": 1,
                "page_image_path": out_img_path,
                "image_w": img_w,
                "image_h": img_h,
                "words": extracted["words"],
                "boxes": extracted["boxes"],
            }
        ],
    }

    out_json = os.path.join(out_dir, "tokens.json")
    with open(out_json, "w") as f:
        json.dump(result, f, indent=2)

    return result


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("path", help="Path to an IMAGE (png/jpg/tiff)")
    parser.add_argument("--out_dir", default="normalized_out")
    args = parser.parse_args()

    norm = normalize_image(args.path, out_dir=args.out_dir)
    print(f"Wrote: {os.path.join(args.out_dir, 'tokens.json')}")
    print(f"Tokens sample: {norm['pages'][0]['words'][:30]}")
