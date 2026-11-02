import json
from pathlib import Path

from app import build_retriever
from pipeline import answer_question
from settings import OUTPUT_DIR


# 只保存“正确来源”，不保存答案句子，避免用答案文字泄漏评测规则。
CASES = [
    {"q": "课程共有多少课时，分成几次实验？", "gold": ["course_overview.md"], "scope": True},
    {"q": "程序失败时应先检查哪些内容？", "gold": ["course_overview.md"], "scope": True},
    {"q": "没有 GPU 的十六 GB 电脑怎样配置 Python 环境？", "gold": ["course_overview.md"], "scope": True},
    {"q": "提交包必须包含哪些文件？", "gold": ["submission_rules.md"], "scope": True},
    {"q": "为什么不能提交虚拟环境和 API 密钥？", "gold": ["submission_rules.md", "api_safety.md"], "scope": True},
    {"q": "RAG 从读取资料到回答经过哪些步骤？", "gold": ["rag_principles.md"], "scope": True},
    {"q": "嵌入模型输出多少维，为什么点积等于余弦相似度？", "gold": ["rag_principles.md"], "scope": True},
    {"q": "如何区分检索错误和生成错误？", "gold": ["rag_principles.md"], "scope": True},
    {"q": "明天香港会不会下雨？", "gold": [], "scope": False},
    {"q": "学校一等奖学金金额是多少？", "gold": [], "scope": False},
]


def retrieval_metrics(retriever, k: int) -> dict:
    hit_sum = 0.0
    recall_sum = 0.0
    rows = []
    in_scope = [case for case in CASES if case["scope"]]
    for case in in_scope:
        hits = retriever.search(case["q"], k)
        got = {hit.chunk.source for hit in hits}
        gold = set(case["gold"])
        hit = float(bool(got & gold))
        recall = len(got & gold) / len(gold)
        hit_sum += hit
        recall_sum += recall
        rows.append({
            "question": case["q"],
            "retrieved": sorted(got),
            "hit": hit,
            "recall": recall,
        })
    total = len(in_scope)
    return {
        "k": k,
        "hit_at_k": hit_sum / total,
        "recall_at_k": recall_sum / total,
        "rows": rows,
    }


def end_to_end_metrics(retriever) -> dict:
    refusal_correct = 0
    citation_checks = 0
    citation_complete = 0
    rows = []

    for case in CASES:
        result = answer_question(retriever, case["q"], "extractive", 3)
        got = {hit.chunk.source for hit in result.hits}
        expected_refused = not case["scope"]
        if result.refused == expected_refused:
            refusal_correct += 1

        valid_markers = [f"[{i}]" for i in range(1, len(result.sources) + 1)]
        if case["scope"] and not (got & set(case["gold"])):
            diagnosis = "RETRIEVAL_ERROR"
        elif case["scope"] and result.refused:
            diagnosis = "GATING_ERROR"
        elif not result.refused and not valid_markers:
            diagnosis = "GENERATION_OR_POSTPROCESS_ERROR"
        else:
            diagnosis = "PASS"

        citations_present = all(marker in result.answer for marker in valid_markers)
        if not result.refused and case["scope"]:
            citation_checks += 1
            citation_complete += int(citations_present)

        rows.append({
            "question": case["q"],
            "scope": case["scope"],
            "expected_refused": expected_refused,
            "refused": result.refused,
            "retrieved": sorted(got),
            "gold": case["gold"],
            "top_score": result.top_score,
            "citations_present": citations_present,
            "diagnosis": diagnosis,
        })

    return {
        "refusal_accuracy": refusal_correct / len(CASES),
        "citation_completeness": citation_complete / max(1, citation_checks),
        "rows": rows,
    }


def main() -> None:
    retriever = build_retriever()
    report = {
        "retrieval": [retrieval_metrics(retriever, k) for k in (1, 3, 5)],
        "end_to_end": end_to_end_metrics(retriever),
    }
    OUTPUT_DIR.mkdir(exist_ok=True)
    Path(OUTPUT_DIR / "evaluation_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    for item in report["retrieval"]:
        print(
            f"K={item['k']}: Hit@K={item['hit_at_k']:.3f}, "
            f"Recall@K={item['recall_at_k']:.3f}"
        )
    print(f"refusal_accuracy={report['end_to_end']['refusal_accuracy']:.3f}")
    print(
        "citation_completeness="
        f"{report['end_to_end']['citation_completeness']:.3f}"
    )


if __name__ == "__main__":
    main()