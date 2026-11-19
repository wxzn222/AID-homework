"""Create controlled errors so metric categories can be inspected."""

import copy
import json

from evaluate import evaluate
from settings import OUTPUT_DIR


def main() -> None:
    gold = json.loads((OUTPUT_DIR / "ground_truth.json").read_text(encoding="utf-8"))
    pred = json.loads((OUTPUT_DIR / "local_predictions.json").read_text(encoding="utf-8"))
    broken = copy.deepcopy(pred)
    broken[0]["vendor"] = None                 # 遗漏：应有字段没有值。
    broken[1]["total"] = "38.00"              # 误识别：有值但与真值不同。
    broken[2]["currency"] = "CNY"             # 幻觉：真值为空却生成了值。
    broken[3]["date"] = "2026/09/05"          # 格式错误：不符合 YYYY-MM-DD。
    report = evaluate(gold, broken)
    (OUTPUT_DIR / "error_demo_metrics.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    kinds = sorted({item["kind"] for item in report["errors"]})
    print(f"error_kinds={kinds}")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
