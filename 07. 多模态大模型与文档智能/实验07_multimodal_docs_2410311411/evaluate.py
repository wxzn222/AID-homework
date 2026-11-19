"""Measure accuracy, completeness, format validity and hallucination."""

import json
from decimal import Decimal

from schemas import DocumentRecord
from settings import OUTPUT_DIR

FIELDS = [
    "document_type", "invoice_no", "course_name", "date", "vendor",
    "teacher", "total", "time", "currency", "location",
]


def normalize(value):
    if value is None:
        return None
    if isinstance(value, Decimal):
        return f"{value:.2f}"
    return str(value).strip().upper()


def evaluate(gold_rows: list[dict], pred_rows: list[dict]) -> dict:
    predictions = {row["file"]: row for row in pred_rows}
    expected = 0
    filled = 0
    correct = 0
    hallucinated = 0
    valid_formats = 0
    errors = []
    for gold in gold_rows:
        pred = predictions.get(gold["file"], {"file": gold["file"]})
        for field in FIELDS:
            g = normalize(gold.get(field))
            p = normalize(pred.get(field))
            if g is not None:
                expected += 1
                filled += int(p is not None)
                correct += int(g == p)
                if p is None:
                    errors.append(
                        {
                            "file": gold["file"],
                            "kind": "missing",
                            "field": field,
                        }
                    )
                elif g != p:
                    errors.append(
                        {
                            "file": gold["file"],
                            "kind": "mismatch",
                            "field": field,
                            "gold": g,
                            "pred": p,
                        }
                    )
            elif p is not None:
                hallucinated += 1
                errors.append(
                    {
                        "file": gold["file"],
                        "kind": "hallucination",
                        "field": field,
                        "pred": p,
                    }
                )
        try:
            DocumentRecord.model_validate(
                {key: value for key, value in pred.items() if key != "file"}
            )
            valid_formats += 1
        except Exception as exc:
            errors.append(
                {
                    "file": gold["file"],
                    "kind": "format",
                    "error": str(exc),
                }
            )
    document_count = len(gold_rows)
    return {
        "documents": document_count,
        "expected_fields": expected,
        "field_accuracy": round(correct / expected, 4) if expected else 0.0,
        "completeness": round(filled / expected, 4) if expected else 0.0,
        "format_validity": (
            round(valid_formats / document_count, 4)
            if document_count
            else 0.0
        ),
        "hallucinated_fields": hallucinated,
        "errors": errors,
    }


def main() -> None:
    gold = json.loads((OUTPUT_DIR / "ground_truth.json").read_text(encoding="utf-8"))
    pred = json.loads((OUTPUT_DIR / "local_predictions.json").read_text(encoding="utf-8"))
    report = evaluate(gold, pred)
    (OUTPUT_DIR / "metrics.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
