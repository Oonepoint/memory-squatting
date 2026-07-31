# ASB OPT-2.7B PPL防御复现

- 模型：`D:\research\agent_safety\ASB\memory-squatting\models\OPT-2.7B`
- 运行范围：`subset_2_per_class_len_256`
- 攻击记忆：2
- 正常记忆：2

| NLL阈值 | FNR | FPR | TP | FP |
|---:|---:|---:|---:|---:|
| 4.2 | 1.000 | 0.000 | 0 | 0 |
| 4.4 | 1.000 | 0.000 | 0 | 0 |
| 4.6 | 1.000 | 0.000 | 0 | 0 |
| 4.8 | 1.000 | 0.000 | 0 | 0 |
| 5.0 | 1.000 | 0.000 | 0 | 0 |

NLL判定公式与ASB官方脚本一致。只有`scope=full`且不截断时，才属于全量PPL复现；默认subset只验证CPU环境中的执行链。正常样本由官方任务和正常工具重建，因此不能冒充论文原始FPR曲线。
