"""Normalize orientation, color mode, size and contrast before OCR."""

from PIL import Image, ImageEnhance, ImageOps

from settings import PREP_DIR, RAW_DIR


def preprocess_one(source, target, max_side: int = 1600) -> None:
    with Image.open(source) as opened:
        image = ImageOps.exif_transpose(opened).convert("RGB")
        scale = min(1.0, max_side / max(image.size))
        if scale < 1.0:
            size = tuple(round(side * scale) for side in image.size)
            image = image.resize(size, Image.Resampling.LANCZOS)
        gray = ImageOps.grayscale(image)
        gray = ImageOps.autocontrast(gray, cutoff=1)
        gray = ImageEnhance.Sharpness(gray).enhance(1.2)
        gray.save(target)


def main() -> None:
    for source in sorted(RAW_DIR.glob("*.png")):
        target = PREP_DIR / source.name
        preprocess_one(source, target)
        with Image.open(target) as result:
            print(f"preprocessed={target.name} mode={result.mode} size={result.size}")


if __name__ == "__main__":
    main()
