# Virtual EP energy

本目录保留单 GPU、无通信的 virtual EP2/EP4/EP8 expert-kernel 测量，并将论文 Fig. 2 同源的 ShareGPT natural Decode-state routing shape 映射到实测 surface，比较同一 expert-core SLO 下逐 rank DVFS 与最佳统一 DVFS。

## 当前主结果

- `figs/natural_skew_savings.png`：EP2/EP4/EP8 三联热力图。横轴是 11 个 exact global M，纵轴是按 actual max/mean 升序排列的全部 48 个 `skew_hot` 真实层，不做 synthetic skew bin 或 shape 平均。
- `figs/natural_skew_savings.tsv`：完整 1,584 个 cell（3 EP × 48 layers × 11 M），包括 provenance、原始/映射 assignments、状态/原因、能耗、频率和 saving。
- surface 输入为 `data/` 下全部 8 个 expanded + v2 JSONL shards，共同 exact M 为 `32,64,128,256,512,1024,2048,4096,8192,16384,32768`。

当前 coverage 为 1,584/1,584（100%），没有灰格。脚本仍将越过同 M assignment 边界、缺少共同 1410 MHz baseline，或 uniform/per-rank policy 不可行的 cell 写为 `unavailable`/NaN；图中以灰色 `×` 表示，且绝不做 M 插值或 assignment 外推。

## Fig. 2 数据口径与映射

默认来源为 `../../../exp/req-imbalanced/data/measurements/ep-partitions-16k/summary.json` 的 `compositions.skew_hot.layer_rank_loads`。该 composition 包含 16,384 个 ShareGPT natural Decode request states；每层有 131,072 次 assignments，共 48 层。routes 是直接观察且未修改的，但 composition grouping 是 objective search-selected，不代表普通随机在线 batch。

summary 给出 EP8 contiguous rank loads。EP4 使用 `reshape(48,4,2).sum(axis=2)`，EP2 使用 `reshape(48,2,4).sum(axis=2)`，与 128 experts 的 contiguous physical-rank mapping 对齐。每个 EP、每个真实层的 actual max/mean 均从该 EP 的原始 source loads 计算。对每个 exact M，source shape 通过 deterministic largest-remainder 等比例归一到严格 `8*M` assignments，然后才调用 optimizer；shape 不聚合、不平均。

## 指标与 evidence boundary

```text
SLO = all_1410_expert_core_latency × 1.0
saving_pct = 100 × (1 - best_perrank_total_energy / best_uniform_total_energy)
actual_maxmean = max(source_rank_assignments) / mean(source_rank_assignments)
```

当前有效 cell 的 saving 范围与最大值：

- EP2：528/528，0.00%–15.96%；最大值在 layer 16、M=32768、actual max/mean=1.134。
- EP4：528/528，0.00%–24.56%；最大值在 layer 1、M=32768、actual max/mean=1.331。
- EP8：528/528，0.00%–29.74%；最大值在 layer 32、M=32768、actual max/mean=1.943。

严格 SLO 下 optimizer 可以利用 1410 MHz 邻近测量的非单调噪声，因此最佳统一频率不一定是 1410 MHz；1410 MHz 用于同一 shape 的 SLO baseline，而 saving 分母是该 SLO 下的最佳 uniform policy。能耗来自同一 exact M、频率内的 measured-surface assignment interpolation，不是 online multi-GPU measurement；模型不包含通信时间、通信能耗或真实调度开销。

## 复现

```bash
python plot_natural_skew_savings.py
pytest -q test
python -m py_compile plot_natural_skew_savings.py
```

可用 `--summary` 和 `--output-dir` 覆盖默认路径；默认输出到 `figs/`。
