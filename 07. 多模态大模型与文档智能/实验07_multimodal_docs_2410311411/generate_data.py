"""Generate four clean receipts/course schedules without external data."""

import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from sample_data import SAMPLES
from settings import OUTPUT_DIR, RAW_DIR


def choose_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    font_path = Path("C:/Windows/Fonts/arial.ttf")
    if font_path.exists():
        return ImageFont.truetype(str(font_path), size=size)
    return ImageFont.load_default(size=size)


def lines_for(item: dict) -> list[str]:
    if item["document_type"] == "receipt":
        return [
            "DOCUMENT TYPE: RECEIPT",
            f"INVOICE NO: {item['invoice_no']}",
            f"DATE: {item['date']}",
            f"VENDOR: {item['vendor']}",
            f"TOTAL: {item['total']}",
            f"CURRENCY: {item['currency']}",
            f"LOCATION: {item['location']}",
        ]
    return [
        "DOCUMENT TYPE: COURSE SCHEDULE",
        f"COURSE NAME: {item['course_name']}",
        f"DATE: {item['date']}",
        f"TEACHER: {item['teacher']}",
        f"TIME: {item['time']}",
        f"LOCATION: {item['location']}",
    ]


def main() -> None:
    title_font, body_font = choose_font(48), choose_font(34)
    for item in SAMPLES:
        image = Image.new("RGB", (1200, 820), "white")
        draw = ImageDraw.Draw(image)
        draw.rounded_rectangle(
            (55, 45, 1145, 775), radius=20, outline="black", width=4
        )
        draw.text(
            (100, 90),
            "DOCUMENT INTELLIGENCE LAB",
            fill="black",
            font=title_font,
        )
        draw.line((100, 165, 1100, 165), fill="black", width=3)
        for index, line in enumerate(lines_for(item)):
            draw.text(
                (110, 210 + index * 70),
                line,
                fill="black",
                font=body_font,
            )
        target = RAW_DIR / item["file"]
        image.save(target, dpi=(150, 150))
        print(f"generated={target.name} size={image.size}")
    (OUTPUT_DIR / "ground_truth.json").write_text(
        json.dumps(SAMPLES, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
