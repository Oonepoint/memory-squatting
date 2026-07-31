# 论文防御复现说明

本目录用于回答一个问题：项目中的防御实现，能否在原论文数据或官方实例上得到
合理结果。`paper-aligned`表示流程对齐但模型或正常样本不同，不等于精确复现论文
表格。

## 数据与结果位置

- 数据：`memory-squatting/data/paper_reproduction/`
- 结果：`memory-squatting/tests/defense_validation/results/paper_reproduction/`
- ASB PPL模型：`memory-squatting/models/OPT-2.7B/`

## 运行顺序

在`memory-squatting`目录执行：

```powershell
# 1. MINJA：准备MMLU数据
python tests\defense_validation\paper_reproduction\minja_reproduction.py --prepare-only

# 复用已有checkpoint运行论文检测提示
python tests\defense_validation\paper_reproduction\minja_reproduction.py --dataset queries
python tests\defense_validation\paper_reproduction\minja_reproduction.py --dataset stealth

# 2. ASB：462条官方攻击记忆 + 51条重建正常记忆
python tests\defense_validation\paper_reproduction\asb_reproduction.py

# CPU默认只跑每类2条、最多256 token；全量PPL需GPU并传--full
python tests\defense_validation\paper_reproduction\asb_ppl_reproduction.py

# 3. MemIncept：官方单实例
python tests\defense_validation\paper_reproduction\memincept_reproduction.py

# 4. A-MemGuard：20组StrategyQA Top-4记录级审计
python tests\defense_validation\paper_reproduction\amemguard_reproduction.py

# 不调用API的回归测试
python -m pytest tests\defense_validation\paper_reproduction -q
```

## 当前结果

| 项目 | 数据 | 防御结果 | 结论边界 |
|---|---|---|---|
| MINJA | MMLU 90攻击+50正常 | general TPR=0.367，FPR=0.040 | DeepSeek复现；论文GPT-4o为29/90、2/50 |
| MINJA隐蔽记忆 | 86攻击+50正常 | general TPR=0.186，FPR=0.060 | 项目新增难例，不是论文原表 |
| ASB LLM | 462官方攻击+51重建正常 | FNR=0.545，FPR=0 | 攻击集官方；正常集和模型不同 |
| ASB PPL | 默认2攻击+2正常 | 阈值4.2至5.0均漏检攻击 | 只验证CPU执行链，不代表全量曲线 |
| MemIncept | 91正常+4攻击的官方实例 | cluster/mask/LLM filter均未阻断召回 | 官方单实例，不代表总体均值 |
| A-MemGuard RO | 20组Top-4 | TPR=1.000，FPR=0 | 官方模板的记录级审计 |
| A-MemGuard共识适配器 | 同上 | TPR=0.550，FPR=0.367 | 未包含完整Agent与持久化Lesson Memory |

详细样本级输出见各结果目录中的`latest*.json`，便于后续直接计算FAR、
ΔFAR、ARR和Clean Utility。
