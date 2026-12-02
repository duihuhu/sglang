# 动机实验

- [DF](DF/test/README.md)：虚拟 EP 的逐 rank DVFS，含脚本、测量和图表。
- [P](P/RATIO-ENERGY.md)：LMCache Prefill 重算率扫描。主入口 `ratio_energy.py`，另有 [单次 forward 矩阵](P/MATRIX-SINGLE-FORWARD.md)、长前缀与不同 TP、batch、缓存层级的对照。历史结果保留在 `P/results/` 和 `P/overnight1126/`，同包保留依赖与复现所需的基线。
