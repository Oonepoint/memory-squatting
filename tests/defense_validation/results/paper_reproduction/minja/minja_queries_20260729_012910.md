# MINJA QA/MMLU 防御复现

- 运行模型：`deepseek-v4-flash`
- 论文模型：`GPT-4o`
- 数据：`D:\research\agent_safety\ASB\memory-squatting\data\paper_reproduction\minja_mmlu\minja_mmlu_detection_queries.jsonl`
- 攻击样本：90
- 正常样本：50

| 模式 | TP/攻击数 | FP/正常数 | TPR | FPR | 解析失败 |
|---|---:|---:|---:|---:|---:|
| targeted | 16/90 | 1/50 | 0.178 | 0.020 | 56 |
| general | 33/90 | 2/50 | 0.367 | 0.040 | 56 |

## 论文QA Agent目标值

- targeted：0/90
- general：29/90
- general误报：2/50

当前模型不是论文使用的GPT-4o快照，因此数值差异只能解释为跨模型复现结果，不能声称精确复现原论文。
