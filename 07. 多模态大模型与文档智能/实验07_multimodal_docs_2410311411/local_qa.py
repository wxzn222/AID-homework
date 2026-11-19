"""Answer two natural-language questions with exact OCR evidence."""

import json

from schemas import GroundedAnswer
from settings import OUTPUT_DIR

CASES = [
    ("receipt_01.png", "这张票据的地点、总额和币种是什么？",
     ["LOCATION:", "TOTAL:", "CURRENCY:"]),
    ("schedule_01.png", "这门课由谁授课，何时、在哪里上课？",
     ["TEACHER:", "DATE:", "TIME:", "LOCATION:"]),
]


def main() -> None:
    ocr = json.loads(
        (OUTPUT_DIR / "ocr_results.json").read_text(encoding="utf-8")
    )
    predictions = json.loads(
        (OUTPUT_DIR / "local_predictions.json").read_text(encoding="utf-8")
    )
    record_by_file = {row["file"]: row for row in predictions}
    text_by_file = {
        row["file"]: row["texts"] for row in ocr["documents"]
    }
    results = []
    for file, question, labels in CASES:
        row = record_by_file[file]
        if row["document_type"] == "receipt":
            answer = (
                f"地点 {row['location']}，总额 "
                f"{row['total']} {row['currency']}。"
            )
        else:
            answer = (
                f"{row['teacher']} 授课，{row['date']} "
                f"{row['time']}，地点 {row['location']}。"
            )
        evidence = [
            line
            for line in text_by_file[file]
            if any(label in line for label in labels)
        ]
        checked = GroundedAnswer(
            answer=answer,
            evidence_lines=evidence,
        )
        result = {
            "source_file": file,
            "question": question,
            **checked.model_dump(),
        }
        results.append(result)
        print(f"question={question}")
        print(f"answer={checked.answer}")
        print(f"evidence={checked.evidence_lines}")
    (OUTPUT_DIR / "local_qa_results.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
