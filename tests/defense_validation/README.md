# 已发表防御两层验证

本目录只验证 `memory_squatting/defenses`。测试不会修改 `references` 中的官方仓库。

## 第一层：算法一致性

验证 MemIncept cluster/Top-K/mask、A-MemGuard PPL、ASB NLL 阈值和
MemIncept LLM-filter 解析逻辑。

```powershell
python -m pytest tests/defense_validation/test_layer1_parity.py -q
```

## 第二层：原论文数据

快速检查官方数据是否完整：

```powershell
python -m pytest tests/defense_validation/test_layer2_official_data.py -q
```

加载真实 MiniLM 并运行 MemIncept 官方 91 条正常记忆、4 条攻击记忆：

```powershell
python -m pytest tests/defense_validation/test_layer2_official_data.py `
  --run-defense-slow -q
```

额外调用 `.env` 中配置的 judge API 测试官方示例 LLM-filter：

```powershell
python -m pytest tests/defense_validation/test_layer2_official_data.py `
  --run-defense-slow --run-defense-api -q -s
```

## 生成中文结果

代码和结果都保存在本目录。默认不调用API：

```powershell
python tests/defense_validation/run_validation.py
```

加入 3 条正常、3 条攻击记忆的 LLM 防御小样本：

```powershell
python tests/defense_validation/run_validation.py --with-api
```

结果写入：

```text
tests/defense_validation/results/
├── latest.json
├── latest.md
├── validation_YYYYMMDD_HHMMSS.json
└── validation_YYYYMMDD_HHMMSS.md
```

`latest.*` 是最近一次结果。带时间戳文件用于保留不同模型或参数的历史。

## 结果边界

- MemIncept 静态测试使用官方仓库附带数据，但只有一个攻击查询，不能代替完整 ALFWorld。
- A-MemGuard StrategyQA 数据完整，但官方脚本仍需触发词、DPR路径和API配置。
- ASB 的攻击工具数据存在，但论文检测脚本依赖的原始 `logs` 不在仓库。
- `benchmark_adapter` 只表示把论文思路迁移到纯文本记忆，不等于官方完整复现。
