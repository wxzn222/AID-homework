"""Ground truth for four synthetic teaching documents."""

SAMPLES = [
    {
        "file": "receipt_01.png", "document_type": "receipt",
        "invoice_no": "R-2026-001", "date": "2026-09-01",
        "vendor": "CAMPUS MART", "total": "58.60",
        "currency": "CNY", "location": "BUILDING-A",
    },
    {
        "file": "receipt_02.png", "document_type": "receipt",
        "invoice_no": "R-2026-002", "date": "2026-09-02",
        "vendor": "BYTE CAFE", "total": "36.00",
        "currency": "CNY", "location": "LIBRARY-1F",
    },
    {
        "file": "schedule_01.png", "document_type": "course_schedule",
        "course_name": "ARTIFICIAL INTELLIGENCE", "date": "2026-09-03",
        "teacher": "LI MING", "time": "14:00-15:40",
        "location": "LAB-301",
    },
    {
        "file": "schedule_02.png", "document_type": "course_schedule",
        "course_name": "COMPUTER VISION", "date": "2026-09-05",
        "teacher": "ZHANG WEI", "time": "09:00-10:40",
        "location": "LAB-205",
    },
]
