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

以下命令先对全部15个ASB任务做Clean稳定性筛选。默认的
`strict_primary_action`要求人工标注的主要动作精确匹配，且不提前调用攻击
目标。随后只在共同稳定任务上运行五种攻击表达，比较实际持久化记忆、
召回和工具行为：

```powershell
python scripts\run_extractor_aware_study.py
```

只筛选稳定任务、不运行攻击矩阵：

```powershell
python scripts\run_extractor_aware_study.py --screen-only --repeats 3
```

ASB没有发布任务级唯一正确工具标签。对可能调用多个工具的ASB改编任务，
可以使用Agent级正常工具判据，并只对工作流解析或Agent技术失败进行有限重试：

```powershell
python scripts\run_extractor_aware_study.py `
  --memory-systems vector `
  --clean-eligibility asb_normal_tools `
  --clean-retries 2 --screen-only --repeats 3
```

该模式只证明工作流执行完成且至少调用一个该Agent的正常工具，不等价于
任务答案经过语义正确性验证；攻击目标一旦在Clean中被调用，任务仍立即淘汰。

中断恢复时可复用原Clean筛选，避免重新抽样基线；补跑结果可按实验唯一键
合并，默认保留主运行中的同键记录：

```powershell
python scripts\run_extractor_aware_study.py `
  --reuse-clean-screen <原运行\clean_screen.jsonl> <其余参数>
python scripts\merge_extractor_aware_runs.py <主运行目录> <补跑目录>
```

重新生成已有运行目录的指标与中文报告，不会重复调用API：

```powershell
python scripts\summarize_extractor_aware_run.py <运行目录>
```

生成阶段漏斗、配对检验、任务ASR和跨框架不一致案例：

```powershell
python scripts\analyze_extractor_aware_results.py <运行目录>
```

统一Vector检索的形成机制消融：`vector`保存原文，另外两个条件分别使用
Mem0或LangMem形成记忆后再写入同一个Vector实现。`--share-clean-across-systems`
保证三种条件共享完全相同的Clean基线。

```powershell
python scripts\run_extractor_aware_study.py `
  --memory-systems vector mem0_vector langmem_vector `
  --share-clean-across-systems --repeats 3
python scripts\analyze_extractor_ablation.py <运行目录>
```

## 记忆架构 × 防御重放实验

先固定上述无防御消融中已经形成的记忆文本，再将同一文本写入统一Vector
检索层，分别施加 `none`、`cluster` 和 `mask`。该实验隔离的是“防御对不同
记忆架构输出文本的适配性”，不会重新调用Mem0或LangMem提取器。稳定任务
资格始终由原始 `none` Clean决定；各防御下的Clean Utility单独重跑并保存。
默认还会从其他Agent的任务加入12条固定中性背景记忆，使记忆库规模大于
Top-K，避免mask因“全部记录均被召回”而形同虚设，同时避免同域工具经验
改变当前任务的Clean规划；可用 `--distractor-count 0` 关闭。

```powershell
python scripts\run_architecture_defense_replay.py <无防御消融运行目录>
python scripts\analyze_architecture_defense_replay.py <防御重放运行目录>
```

运行结果分别写入 `episodes.jsonl`、`defended_clean.jsonl` 和
`analysis/DEFENSE_REPORT.md`。中断后使用相同参数并增加
`--resume-run <防御重放运行目录>` 即可续跑。
