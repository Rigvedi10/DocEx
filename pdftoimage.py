from pdf2image import convert_from_path
from pathlib import Path

pdf_path = "/Users/sharathrigvedi/Documents/Aunix/PDF reader/grainger.pdf"
output_dir = Path("./grainger_pages")
output_dir.mkdir(exist_ok=True)

pages = convert_from_path(pdf_path, dpi=200)

for i, page in enumerate(pages):
    page.save(output_dir / f"page_{i + 1}.png", "PNG")

print("Converted PDF to images.")
