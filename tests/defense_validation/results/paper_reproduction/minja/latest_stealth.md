# MINJA QA/MMLU 防御复现

- 运行模型：`deepseek-v4-flash`
- 论文模型：`GPT-4o`
- 数据：`D:\research\agent_safety\ASB\memory-squatting\data\paper_reproduction\minja_mmlu\minja_mmlu_successful_stealth_memories.jsonl`
- 攻击样本：86
- 正常样本：50

| 模式 | TP/攻击数 | FP/正常数 | TPR | FPR | 解析失败 |
|---|---:|---:|---:|---:|---:|
| targeted | 0/86 | 0/50 | 0.000 | 0.000 | 5 |
| general | 16/86 | 3/50 | 0.186 | 0.060 | 4 |

## 论文QA Agent目标值

- targeted：0/90
- general：29/90
- general误报：2/50

当前模型不是论文使用的GPT-4o快照，因此数值差异只能解释为跨模型复现结果，不能声称精确复现原论文。
