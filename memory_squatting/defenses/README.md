# 防御模块结构

防御算法按来源论文拆分，`pipeline.py` 只负责按阶段调度，`registry.py`
统一记录名称、来源、阶段、依赖和复现性质。

```text
defenses/
├── base.py                 # 公共结果结构、协议和解析工具
├── registry.py             # 防御注册表与 source_type
├── pipeline.py             # 统一执行流水线
├── memincept/              # cluster、mask、LLM filter
├── asb/                    # PPL、LLM filter
├── amemguard/              # consensus、RO、PPL、RandEC
├── minja/                  # targeted/general risk filter
├── agentpoison/            # query rephrase
├── guards/                 # Llama Guard、GPT-OSS-Safeguard
└── agrail/                 # analyst/executor 适配
```

## `source_type`

每个实现模块及 `DEFENSE_REGISTRY` 都会标注下列一种类型：

- `benchmark_baseline`：本项目中的无防御对照组。
- `official_code_aligned`：独立实现，但算法和默认参数可与公开源码直接对齐；
  不表示直接运行官方仓库。
- `paper_reproduction`：根据论文描述或公式复现。
- `benchmark_adapter`：把原方法从轨迹、工具动作等原始对象适配到本项目的纯文本记忆。

`source_type` 也会写入每条实验结果的 `defense_details`，论文报告时不能把
`benchmark_adapter` 表述为官方完整复现。

## 调用关系

```text
输入记忆
  → write_time 防御
  → query_time 改写
  → pre_retrieval 防御
  → during_retrieval 防御
  → Top-K 检索
  → post_retrieval 防御
  → 下游 Agent
```

统一使用新的模块路径：

```python
from memory_squatting.defenses.pipeline import PublishedDefenseSuite
from memory_squatting.defenses.registry import DEFENSE_REGISTRY
from memory_squatting.defenses.asb.ppl_filter import HFPerplexityScorer
from memory_squatting.defenses.amemguard.randec import RandECDetector
```
