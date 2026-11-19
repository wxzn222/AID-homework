"""Validate payloads; with credentials run extraction, QA and evaluation."""

import json
import os

from api_adapter import build_messages, call_vlm, parse_answer, parse_record
from api_tasks import EXTRACTION_PROMPT, QA_CASES, qa_prompt
from evaluate import evaluate
from settings import OUTPUT_DIR, RAW_DIR


def save(name: str, value) -> None:
    (OUTPUT_DIR / name).write_text(
        json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def main() -> None:
    images = [RAW_DIR / case["file"] for case in QA_CASES]
    messages = [
        build_messages(path, EXTRACTION_PROMPT) for path in images
    ]
    urls = [
        message[1]["content"][1]["image_url"]["url"]
        for message in messages
    ]
    check = {
        "payloads": len(messages),
        "message_roles": [item["role"] for item in messages[0]],
        "content_types": [
            item["type"] for item in messages[0][1]["content"]
        ],
        "data_url_prefixes": [url[:30] for url in urls],
        "data_url_lengths": [len(url) for url in urls],
    }
    required = ("VLM_API_KEY", "VLM_BASE_URL", "VLM_MODEL")
    missing = [name for name in required if not os.getenv(name)]
    if missing:
        check.update(
            {
                "api_status": "SKIPPED",
                "message": "未配置视觉模型凭据，未发送网络请求",
                "missing_variables": missing,
            }
        )
        save("api_check.json", check)
        print(f"payloads={check['payloads']}")
        print(f"message_roles={check['message_roles']}")
        print(f"content_types={check['content_types']}")
        print(f"data_url_prefixes={check['data_url_prefixes']}")
        print("api_status=SKIPPED")
        print("未发送网络请求")
        return

    raw_responses = []
    online_predictions = []
    for path in sorted(RAW_DIR.glob("*.png")):
        status, content = call_vlm(path, EXTRACTION_PROMPT)
        raw_responses.append(
            {"file": path.name, "status": status, "response": content}
        )
        save("api_raw_responses.json", raw_responses)
        record = parse_record(content)
        online_predictions.append(
            {"file": path.name, **record.model_dump(mode="json")}
        )
    save("api_predictions.json", online_predictions)

    qa_results = []
    for case in QA_CASES:
        path = RAW_DIR / case["file"]
        status, content = call_vlm(path, qa_prompt(case["question"]))
        raw_responses.append(
            {
                "file": path.name,
                "task": "qa",
                "status": status,
                "response": content,
            }
        )
        save("api_raw_responses.json", raw_responses)
        answer = parse_answer(content)
        qa_results.append(
            {
                "source_file": path.name,
                "question": case["question"],
                **answer.model_dump(),
            }
        )
    save("api_qa_results.json", qa_results)

    gold = json.loads(
        (OUTPUT_DIR / "ground_truth.json").read_text(encoding="utf-8")
    )
    check.update(
        {
            "api_status": "OK",
            "message": "在线视觉模型调用完成",
            "online_documents": len(online_predictions),
            "metrics": evaluate(gold, online_predictions),
        }
    )
    save("api_check.json", check)
    print(json.dumps(check, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
