# 实验 07：多模态大模型与文档智能

本目录是学号 2410311411 的个人工作副本。本地必做路径全部在 CPU 上完成，在线视觉模型路径在缺少凭据时真实记录为 `SKIPPED`。

## 数据与流程

- 合成 4 张 1200×820 文档图：2 张票据、2 张课程表；
- 预处理统一为 L 模式，并执行 EXIF 方向修正、长边限制、自动对比度和锐化；
- RapidOCR 3.9.2 通过 ONNX Runtime 1.29.0 在 CPU 上识别；
- 正则抽取后交给 Pydantic 2.13.4 做日期和类型必填校验；
- 逐字段计算准确率、完整率、格式有效率和幻觉字段数；
- 两个问题均返回结构化答案及逐条 OCR 证据；
- 构造 system/user 多模态消息，检查 data URL 前缀；无三个环境变量时未发送网络请求。

## 运行

~~~powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe .\student_identity.py --set "2410311411" --stage "ENV_CHECK"
.\.venv\Scripts\python.exe .\generate_data.py
.\.venv\Scripts\python.exe .\preprocess.py
.\.venv\Scripts\python.exe .\local_ocr.py
.\.venv\Scripts\python.exe .\extract_fields.py
.\.venv\Scripts\python.exe .\evaluate.py
.\.venv\Scripts\python.exe .\error_demo.py
.\.venv\Scripts\python.exe .\local_qa.py
.\.venv\Scripts\python.exe .\parser_smoke.py
.\.venv\Scripts\python.exe .\run_api.py
~~~

## 实测结果

| 项目 | 结果 |
| :-- | :-- |
| 文档 / 真值非空字段 | 4 / 26 |
| ONNX 设备 / 最大观测 RSS | CPU / 145.812 MB |
| 本地准确率 / 完整率 / 格式有效率 | 1.0 / 1.0 / 1.0 |
| 幻觉字段数 | 0 |
| 故意错误准确率 / 完整率 / 格式有效率 | 0.8846 / 0.9615 / 0.5 |
| 故意错误幻觉字段数 | 1 |
| 在线视觉模型 | SKIPPED，未发送网络请求 |

身份校验码为 `4DD0B43E2C40`，对应实验 07、学号 2410311411。完整终端记录保存在 `outputs/evidence/`。
