# llm-eval-kit

一个**零第三方依赖**的大模型 / RAG 应用评测框架。用标准库实现测试集管理、8 种评测指标、并发执行、离线回放与在线调用、JSON + HTML 报告，可直接接入 CI 做质量门禁。

## 为什么做这个项目

大模型应用上线前需要回答三个问题：**答案对不对？有没有幻觉？延迟能不能接受？** 本项目把这三个问题拆成可配置、可量化的指标，用一份 JSONL 测试集就能跑出通过率和回归报告。

## 功能特性

- **测试集管理**：JSONL 格式，支持 `reference`、`contexts`、`tags`、`metadata`，严格校验与重复 ID 检测
- **8 种内置指标**：
  - 答案正确性：`exact_match`、`contains_all`、`regex`、`token_f1`、`char_ngram_jaccard`
  - RAG 质量：`faithfulness`（幻觉检测）、`answer_relevancy`
  - 性能护栏：`latency`
- **双运行模式**：离线回放（预计算 predictions）与在线调用（OpenAI 兼容接口）
- **并发执行**：ThreadPoolExecutor 有界并发 + 失败重试 + 单样本异常隔离
- **质量门禁**：`--fail-under` 通过率阈值，低于阈值返回退出码 1，适配 CI
- **可视化报告**：结构化 JSON + 独立 HTML 报告
- **CLI**：`llm-eval run` / `llm-eval metrics`

## 快速开始

```bash
# 无需安装依赖，Python 3.10+ 直接运行
python -m llm_eval.cli metrics

# 离线回放评测（仓库自带示例数据）
python -m llm_eval.cli run \
  --dataset examples/cases.jsonl \
  --predictions examples/predictions.jsonl \
  --metrics "token_f1:threshold=0.5,faithfulness:threshold=0.5,latency:max_ms=1000" \
  --out-dir reports

# 在线评测（任意 OpenAI 兼容接口）
python -m llm_eval.cli run \
  --dataset examples/cases.jsonl \
  --metrics "token_f1:threshold=0.6,latency:max_ms=2000" \
  --base-url https://api.openai.com/v1 --model gpt-4o-mini \
  --api-key "$OPENAI_API_KEY" --out-dir reports

# CI 质量门禁：通过率低于 80% 则失败
python -m llm_eval.cli run ... --fail-under 0.8
```

运行后生成：

```
reports/report.json   # 机器可读，含 summary.metric_averages
reports/report.html   # 浏览器直接打开的可视化报告
```

## 测试集格式

`examples/cases.jsonl`，每行一个 JSON 对象：

```json
{"id":"qa-001","question":"Python 中如何反转一个列表？","reference":"使用 [::-1] 切片","contexts":["list[::-1] 可反转列表"],"tags":["python"],"metadata":{"must_contain":["切片"]}}
```

预计算预测 `predictions.jsonl`：

```json
{"case_id":"qa-001","answer":"使用 [::-1] 切片","latency_ms":120.5}
```

## 自定义指标

继承 `BaseMetric` 并实现 `score()`，在 `llm_eval/metrics/__init__.py` 的 `REGISTRY` 注册即可被 CLI 调用：

```python
from llm_eval.metrics.base import BaseMetric

class MyMetric(BaseMetric):
    name = "my_metric"
    def score(self, case, prediction) -> float:
        return 1.0 if "关键词" in prediction.answer else 0.0
```

## 项目结构

```
llm-eval-kit/
├── llm_eval/
│   ├── models.py          # TestCase / Prediction / MetricScore / EvalReport
│   ├── dataset.py         # JSONL 加载与校验
│   ├── providers.py       # Echo / Static / OpenAI 兼容 HTTP Provider
│   ├── metrics/           # 8 种内置指标 + 注册表
│   ├── runner.py          # 并发执行器、重试、异常隔离
│   ├── report.py          # JSON / HTML 报告
│   └── cli.py             # 命令行入口
├── tests/                 # pytest 单元测试
├── examples/              # 示例测试集与预测
└── pyproject.toml
```

## 运行测试

```bash
pip install pytest          # 或通过项目配置的镜像源
pytest -q
```

## 面试可讲的三个技术点

1. **零依赖设计**：所有评测逻辑用标准库实现，避免 embedding 模型/网络带来的不确定性，可在任意 CI 环境复现
2. **异常隔离**：单个样本或单个指标失败不会中断整批评测，结果中保留 error 原因，便于定位坏数据
3. **幻觉检测的权衡**：用词汇级忠实度做离线可复现的近似判断，并明确说明其局限（无法识别语义等价的改写），生产环境可替换为模型裁判
