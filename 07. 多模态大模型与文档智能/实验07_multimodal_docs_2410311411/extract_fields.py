"""Convert OCR text into the schema with auditable regular expressions."""

import json
import re

from schemas import DocumentRecord
from settings import OUTPUT_DIR


PATTERNS = {
    "invoice_no": r"INVOICE\s*NO\s*[:：]\s*([A-Z0-9-]+)",
    "course_name": r"COURSE\s*NAME\s*[:：]\s*([A-Z ]+)",
    "date": r"DATE\s*[:：]\s*(\d{4}-\d{2}-\d{2})",
    "vendor": r"VENDOR\s*[:：]\s*([A-Z0-9 ]+)",
    "teacher": r"TEACHER\s*[:：]\s*([A-Z ]+)",
    "total": r"TOTAL\s*[:：]\s*(\d+(?:\.\d{1,2})?)",
    "time": r"TIME\s*[:：]\s*(\d{2}:\d{2}-\d{2}:\d{2})",
    "currency": r"CURRENCY\s*[:：]\s*([A-Z]{3})",
    "location": r"LOCATION\s*[:：]\s*([A-Z0-9-]+)",
}


def extract(text: str) -> DocumentRecord:
    normalized = re.sub(r"[\t ]+", " ", text.upper())
    doc_type = (
        "course_schedule"
        if "COURSE SCHEDULE" in normalized
        else "receipt"
    )
    values = {"document_type": doc_type}
    for field, pattern in PATTERNS.items():
        match = re.search(pattern, normalized)
        values[field] = match.group(1).strip() if match else None
    return DocumentRecord.model_validate(values)


def main() -> None:
    ocr = json.loads((OUTPUT_DIR / "ocr_results.json").read_text(encoding="utf-8"))
    records = []
    for document in ocr["documents"]:
        record = extract("\n".join(document["texts"]))
        row = {"file": document["file"], **record.model_dump(mode="json")}
        records.append(row)
        print(f"validated={document['file']} type={record.document_type}")
    (OUTPUT_DIR / "local_predictions.json").write_text(
        json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
