"""只读、小规模、目录受限的 CSV 查询与聚合工具。"""

import csv
import math
from pathlib import Path

from .errors import ToolArgumentError, ToolExecutionError, ToolSecurityError

DATA_DIR = (Path(__file__).resolve().parent.parent / "data").resolve()
MAX_FILE_BYTES = 200_000
MAX_ROWS = 2_000


def _safe_path(filename: str) -> Path:
    candidate = (DATA_DIR / filename).resolve()
    try:
        candidate.relative_to(DATA_DIR)
    except ValueError as exc:
        raise ToolSecurityError("CSV 路径越出 data 目录") from exc
    if candidate.suffix.lower() != ".csv" or not candidate.is_file():
        raise ToolArgumentError("CSV 文件不存在或扩展名不正确")
    if candidate.stat().st_size > MAX_FILE_BYTES:
        raise ToolSecurityError("CSV 文件超过 200 KB 限制")
    return candidate


def _read_rows(filename: str) -> tuple[list[str], list[dict[str, str]]]:
    path = _safe_path(filename)
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        fields = reader.fieldnames or []
        if (
            not fields
            or len(fields) != len(set(fields))
            or any(not field for field in fields)
        ):
            raise ToolArgumentError("CSV 表头为空或含重复列名")
        rows: list[dict[str, str]] = []
        for index, row in enumerate(reader, start=1):
            if index > MAX_ROWS:
                raise ToolSecurityError("CSV 行数超过 2000 行限制")
            if None in row:
                raise ToolArgumentError("CSV 数据列数超过表头列数")
            rows.append(dict(row))
    return fields, rows


def query_csv(**args: object) -> dict[str, object]:
    filename = str(args.get("filename", ""))
    operation = str(args.get("operation", ""))
    fields, rows = _read_rows(filename)

    where_column = args.get("where_column")
    where_value = args.get("where_value")
    if (where_column is None) != (where_value is None):
        raise ToolArgumentError(
            "where_column 与 where_value 必须同时提供"
        )

    matched = rows
    if where_column is not None:
        column = str(where_column)
        if column not in fields:
            raise ToolArgumentError(f"列不存在：{column}")
        expected = str(where_value)
        matched = [
            row for row in matched
            if row.get(column) == expected
        ]

    limit = int(args.get("limit", 10))
    if operation == "count":
        return {
            "operation": operation,
            "matched_rows": len(matched),
            "value": len(matched),
        }

    if operation == "filter":
        requested = list(args.get("select_columns") or [])
        columns = [str(column) for column in requested] or fields
        for column in columns:
            if column not in fields:
                raise ToolArgumentError(f"列不存在：{column}")
        selected = [
            {column: row.get(column, "") for column in columns}
            for row in matched[:limit]
        ]
        return {
            "operation": operation,
            "matched_rows": len(matched),
            "columns": columns,
            "rows": selected,
        }

    if operation not in {"sum", "mean", "min", "max"}:
        raise ToolArgumentError(f"不支持的聚合操作：{operation}")

    target = args.get("target_column")
    if not target:
        raise ToolArgumentError(f"{operation} 操作必须提供 target_column")
    target_name = str(target)
    if target_name not in fields:
        raise ToolArgumentError(f"列不存在：{target_name}")
    try:
        numbers = [float(row[str(target_name)]) for row in matched]
    except (TypeError, ValueError) as exc:
        raise ToolExecutionError(
            f"目标列 {target_name} 含非数值"
        ) from exc
    if not numbers or any(not math.isfinite(value) for value in numbers):
        raise ToolExecutionError("没有可聚合的有限数值")

    functions = {
        "sum": sum,
        "mean": lambda values: sum(values) / len(values),
        "min": min,
        "max": max,
    }
    value = round(float(functions[operation](numbers)), 4)
    return {
        "operation": operation,
        "matched_rows": len(matched),
        "value": value,
    }
