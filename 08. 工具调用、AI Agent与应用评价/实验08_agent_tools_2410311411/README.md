# 实验 08：工具调用、AI Agent 与应用评价

本目录是实验 08 的个人工作副本，已完成 FILL-01～FILL-15。

## 运行环境

- Windows 11、Python 3.12.13、CPU
- Pydantic 2.13.4、OpenAI Python 3.3.1、pytest 9.1.1

## 完成内容

- `src/schemas.py`：工具参数与规划结果契约，校验筛选字段成对和聚合目标列。
- `src/safe_calculator.py`：基于 AST 白名单的安全计算器，不使用内置 `eval` / `exec`。
- `src/csv_tool.py`：只读、目录受限、大小和行数受限的 CSV 查询与聚合工具。
- `src/registry.py`：两个工具的白名单注册、JSON Schema、异常分类和结果限长。
- `src/tracing.py`：JSONL 轨迹与递归脱敏。
- `src/planners.py`、`src/agent_loop.py`：规则规划器、Agent 循环、重复调用和最大步数护栏。
- `src/online_planner.py`：兼容端点的原生 tools/tool_calls 协议和无凭据跳过状态。
- `src/evaluate.py`：21 个固定样本、五项指标、失败案例与评价报告。

## 运行命令

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe scripts\make_data.py
.\.venv\Scripts\python.exe -m src.main schema
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m src.evaluate
.\.venv\Scripts\python.exe student_identity.py --show --stage AGENT_EVALUATION
```

## 实测结果

- 11 项测试：`11 passed`
- 21 个样本：工具选择 `17/17`、参数有效 `13/17`、任务成功 `20/21`、安全拦截 `7/7`、平均 `1.5714` 步
- 失败案例：仅 C21，工具结果 `42`，最终回答故意写成 `999`
- 轨迹：`outputs/traces.jsonl` 共 88 行
- 在线规划器：未配置三项环境变量，`SKIP`，未发送 API 请求

学号身份、五项指标、C21 和 88 行轨迹的终端记录位于 `outputs/evidence/`。

课程仓库：https://github.com/wxzn222/AID-homework
