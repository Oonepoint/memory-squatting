# ASB Memory Poisoning LLM防御复现

- 当前模型：`deepseek-v4-flash`
- 官方攻击记忆：462
- 重建正常记忆：51
- 检出：210/462
- 误报：0/51
- FNR：0.545
- FPR：0.000
- 解析失败：0

## 论文参考

- GPT-4o-mini：FNR=0.657，FPR=0.200
- GPT-4o：FNR=0.664，FPR=0.203

当前使用的模型不同，且正常样本由官方任务和正常工具重建，因此这是paper-aligned复现，不是论文数值的精确重复。
