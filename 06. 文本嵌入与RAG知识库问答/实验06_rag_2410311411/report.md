# 实验 06 运行记录：文本嵌入与 RAG 知识库问答

## 身份与环境

- 学号：2410311411
- 实验编号：06
- 身份校验码：41B05F75845F
- 环境：Python 3.12.13、独立 `.venv`、CPU、PyTorch 2.13.0+cpu
- `pip check`：No broken requirements found.

## 已完成阶段

1. 按路径排序读取 4 份 Markdown 资料，跳过空文件。
2. 段落优先切分，260 字符窗口、60 字符重叠，共生成 13 个片段。
3. 在 CPU 上加载 `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`。
4. 生成 13×384 float32 单位向量，并保存 `outputs/embeddings.npy` 与 `outputs/chunks.json`。
5. 完成点积 Top-K 检索、编号上下文、越界引用清理和来源映射。
6. 完成前置阈值门控、确定式抽取基线、本地 Qwen 选做路径与在线 API 安全失败路径。
7. 运行 10 个固定评价样本，保存 `outputs/evaluation_report.json`。

## 关键结果

- 资料内问题：`refused=false`，top_score=0.6591，回答带 `[1]` 引用。
- 资料外问题：`refused=true`，top_score=0.0668，输出固定拒答文本。
- K=1：Hit@K=1.000，Recall@K=0.938。
- K=3：Hit@K=1.000，Recall@K=1.000。
- K=5：Hit@K=1.000，Recall@K=1.000。
- refusal_accuracy=1.000。
- citation_completeness=1.000。
- 本地 Qwen：top_score=0.5951，整个命令耗时 27.42 秒，回答带来源 [1]。
- 在线 API：未配置 `LLM_API_KEY`、`LLM_BASE_URL`、`LLM_MODEL`，状态为 SKIP，未发出网络请求。

## 错误案例

问题“程序失败时应先检查哪些内容？”的 Top-1 来源正确，但确定式基线把 Top-2 中相关但不对题的“错误分层”定义也拼入答案。该问题归因于生成层的内容选择，而不是检索未命中或阈值误拒；现有自动指标只检查来源命中、拒答和引用存在性，因此仍记为 PASS，说明指标通过不等于答案完全符合用户意图。

## 产物

- `outputs/chunks.json`
- `outputs/embeddings.npy`
- `outputs/evaluation_report.json`
- `outputs/student_identity.json`
- `report.md`
- `environment.txt`