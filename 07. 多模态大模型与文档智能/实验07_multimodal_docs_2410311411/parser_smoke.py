"""Offline smoke checks for generative JSON cleanup and validation."""

from api_adapter import parse_answer, parse_record

marker = "`" * 3
record_text = marker + "json\n" + """{
  "document_type": "receipt", "invoice_no": "R-2026-001",
  "course_name": null, "date": "2026-09-01",
  "vendor": "CAMPUS MART", "teacher": null, "total": "58.60",
  "time": null, "currency": "CNY", "location": "BUILDING-A"
}""" + "\n" + marker
answer_text = "说明：" + """{
  "answer": "地点 BUILDING-A，总额 58.60 CNY。",
  "evidence_lines": ["TOTAL: 58.60", "CURRENCY: CNY", "LOCATION: BUILDING-A"]
}"""

record = parse_record(record_text)
answer = parse_answer(answer_text)
print(record.document_type, record.total, record.location)
print(answer.answer, len(answer.evidence_lines))
