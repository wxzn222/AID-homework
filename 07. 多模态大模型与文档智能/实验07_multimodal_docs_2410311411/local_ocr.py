"""Run RapidOCR with ONNX Runtime on CPU and preserve evidence."""

import json
import time

import onnxruntime
import psutil
from rapidocr import RapidOCR

from settings import OUTPUT_DIR, PREP_DIR


def main() -> None:
    process = psutil.Process()
    rss_before_mb = round(process.memory_info().rss / 1024**2, 3)
    init_start = time.perf_counter()
    engine = RapidOCR()
    engine_init_seconds = round(time.perf_counter() - init_start, 3)
    rss_after_mb = round(process.memory_info().rss / 1024**2, 3)
    max_observed_rss_mb = rss_after_mb
    rows = []
    for image_path in sorted(PREP_DIR.glob("*.png")):
        one_start = time.perf_counter()
        result = engine(str(image_path))
        seconds = time.perf_counter() - one_start
        texts = list(result.txts or [])
        scores = [float(x) for x in (result.scores or [])]
        rows.append(
            {
                "file": image_path.name,
                "texts": texts,
                "scores": scores,
                "seconds": round(seconds, 3),
            }
        )
        max_observed_rss_mb = max(
            max_observed_rss_mb,
            round(process.memory_info().rss / 1024**2, 3),
        )
        print(
            f"ocr={image_path.name} lines={len(texts)} "
            f"seconds={seconds:.3f}"
        )
    onnx_device = onnxruntime.get_device()
    report = {
        "engine": "RapidOCR",
        "engine_init_seconds": engine_init_seconds,
        "rss_before_mb": rss_before_mb,
        "rss_after_mb": rss_after_mb,
        "max_observed_rss_mb": max_observed_rss_mb,
        "onnx_device": onnx_device,
        "onnx_providers": onnxruntime.get_available_providers(),
        "documents": rows,
    }
    (OUTPUT_DIR / "ocr_results.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(
        f"onnx_device={onnx_device} max_rss_mb={max_observed_rss_mb}"
    )


if __name__ == "__main__":
    main()
