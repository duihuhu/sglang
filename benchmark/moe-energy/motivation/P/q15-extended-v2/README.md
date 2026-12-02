# Qwen1.5-MoE-A2.7B-Chat: expanded return experiments

Single A800, TP1, BF16 KV (192 KiB per history token). Only one job in this series uses the NVMe device at a time; other host tenants can still use it.

## Recovery

Four independent sessions, 1,024 new tokens in total. Total history is 8,192, 16,384 or 32,768 tokens (1.5, 3 or 6 GiB). Input tokens are synthetic, with seeds 601, 811 and 1009; no original chat text or online arrival times are represented. The first 16K seed reproduces the earlier setup. Recompute ratios are 0 through 100% by 12.5 percentage points. With nonzero partial recomputation, one forward regenerates the leading prefix while remaining KV pages are read into disjoint GPU slots. Both finish before the suffix runs. The 50% SSD serial control performs the same operations without overlap. CPU-resident and SSD-on-demand restores use the same destination slots. No simulated bandwidth limit.

Each seed/size/route/ratio has two shuffled measurement windows; all repetitions within one window share the same input. TTFT is batch arrival to first predictions excluding queueing. GPU J/batch is NVML counter difference divided by repetitions in the same window. It excludes CPU, DRAM and SSD energy. Raw records include actual SSD read bytes and the serial-oracle and reference-logit checks. The GPU process guard belongs to the recovery jobs, not the capacity jobs.

## Capacity

Fresh SGLang engine per cell, GPU KV budget 3 GiB, host budget 8 GiB, same SSD backend. Each session writes 4,096 tokens of unique history before any session returns with one new token. Session counts: 10, 12, 14, 18 and 20. Replay each cohort in original insertion order and a reproducible shuffle. Sessions are issued sequentially. The response reports GPU, CPU and storage hit counts; history missing from all tiers is reported separately. One cohort per count/order (no P95 claim).

## Jobs and output

Slurm 1635/1637/1638: recovery seeds 601/811/1009. Slurm 1636: capacity. Slurm 1639: CPU summary, dependent on successful upstream jobs. Rebuild the summary from this directory with `python3 report.py 1636 1635 1637 1638`. It checks 342 measurement windows and 148 returning requests before writing `results/recovery-by-input.csv`, `results/recovery-curves.csv` and `results/capacity-summary.csv`.
