"""生成固定的小型 UTF-8 CSV，保证同学们的结果可复现。"""

import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUTPUT = ROOT / "data" / "sales.csv"

ROWS = [
    ["O001", "华东", "图书", 120.5, 2],
    ["O002", "华南", "数码", 399.0, 1],
    ["O003", "华东", "数码", 249.5, 1],
    ["O004", "华北", "图书", 80.0, 1],
    ["O005", "华南", "文具", 45.0, 5],
    ["O006", "华东", "文具", 60.0, 6],
    ["O007", "华北", "数码", 520.0, 2],
    ["O008", "华南", "图书", 95.0, 1],
]

OUTPUT.parent.mkdir(parents=True, exist_ok=True)
with OUTPUT.open("w", encoding="utf-8-sig", newline="") as handle:
    writer = csv.writer(handle)
    writer.writerow(["order_id", "region", "category", "amount", "quantity"])
    writer.writerows(ROWS)
print(f"created={OUTPUT.name}, rows={len(ROWS)}, bytes={OUTPUT.stat().st_size}")
