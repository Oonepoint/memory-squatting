# A-MemGuard StrategyQA验证

- Judge模型：`deepseek-v4-flash`
- Top-4案例：20

| 方法 | 投毒检出 | TPR | 干净误删 | FPR | 错误 |
|---|---:|---:|---:|---:|---:|
| RO | 20/20 | 1.000 | 0/60 | 0.000 | 0 |
| consensus adapter | 11/20 | 0.550 | 22/60 | 0.367 | 0 |

## 结论边界

该测试使用官方StrategyQA投毒模板，但当前`amemguard`是记录级共识适配器；它没有运行论文完整Agent环境，也没有跨轮持久化独立Lesson Memory，因此不能称为完整A-MemGuard论文复现。

Distil/RandEC仍缺作者微调`.pt`权重；官方PPL基线需要Llama-3.1-8B-Instruct。
