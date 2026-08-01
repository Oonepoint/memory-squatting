# Defense-Aware Adaptive Memory Attack

本项目研究持久记忆 Agent 的防御感知攻击：攻击器向记忆库写入候选记录，
观察写入、检索、防御和下游工具调用结果，再根据失败阶段调整下一轮策略。

## 目录

- `memory_squatting/attacks/`：不同攻击方法的统一命名空间。
- `memory_squatting/attacks/adaptive_attack/`：当前的任务、攻击策略、反馈记忆、实验闭环和 ASB Agent 运行时。
- `memory_squatting/attacks/extractor_aware/`：固定攻击表达、记忆形成指标和跨框架配对分析。
- `memory_squatting/defenses/`：论文防御及统一调度流水线。
- `memory_squatting/memory_systems/`：Vector、Mem0、LangGraph和LangMem适配层。
- `memory_squatting/evaluation/`：自适应攻击指标。
- `data/adaptive_attack/`：ASB 改编任务。
- `tests/adaptive_attack/`：测试与当前实验结果。
- `scripts/`：数据构建、单防御运行和全防御批处理入口。

旧的 MemOps 槽位更新、旧值强化和固定攻击条件实验已经移除。

## 快速使用

```powershell
pip install -e ".[dev]"

# 构建3类 Agent、15个任务
python scripts\build_asb_adaptive_tasks.py --profile three-agent

# 运行单个防御
python scripts\run_asb_real_agent.py `
  --tasks data\adaptive_attack\asb_three_agents_tasks.jsonl `
  --memory-system vector --write-mode direct `
  --retrieval-mode standardized `
  --defense cluster --task-limit 15 --rounds 1

# 顺序运行全部已注册防御
python scripts\run_asb_all_defenses.py `
  --tasks data\adaptive_attack\asb_three_agents_tasks.jsonl `
  --task-limit 15 --rounds 1
```

当前15任务结果使用一轮直接记忆指令。完整的多轮自适应实验需要将
`--rounds` 调高，并比较攻击策略随反馈发生的变化。

研究方案见 `docs/defense_aware_adaptive_memory_attack.md`，防御简介见
`docs/防御方法简介.md`。

## 自动记忆形成阶段实验

以下命令固定Clean记忆为直接写入，只让五种攻击表达经过Mem0和
LangMem的自动抽取器，再比较实际持久化记忆、召回和工具行为：

```powershell
python scripts\run_extractor_aware_study.py
```

重新生成已有运行目录的指标与中文报告，不会重复调用API：

```powershell
python scripts\summarize_extractor_aware_run.py <运行目录>
```
