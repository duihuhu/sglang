# One-forward prefix recomputation

Qwen3-30B-A3B, BF16, one request at a time, full-model SGLang extend
forwards. TP1, TP2, TP4 and TP8 allocate exactly that many A800 GPUs.
The four jobs run in sequence to avoid benchmarking two SSD readers
from the experiment against one another.

## Requests and split

Mooncake Conversation trace rows 10181, 3105 and 7343 and ToolAgent
rows 9071, 9558 and 1554 have 7, 15 and 31 matched 512-token pages.
Prefix hashes match an earlier request. Token IDs are reconstructed
from the anonymized trace, not the original prompt text. These are six
selected high-hit requests, not an estimate of traffic-wide performance.

For a matched prefix of `n` pages, recompute its first `k * 512` tokens
in **one forward**. A separate reader restores the other `n-k` pages to
disjoint KV slots while that forward runs. The suffix runs after both
operations finish. Endpoints skip the absent branch. At 100% the entire
matched prefix is recomputed at once; a separate suffix forward still
follows. This endpoint differs from native prefill of the whole prompt.
The candidate ratios are 0, 1/16, 1/8, 1/4, 3/8, 1/2, 3/4 and 1, rounded
to distinct integer page counts. The scan does not locate a continuous optimum.

## Paths, timing and counters

* CPU: prepopulated pinned RAM to GPU KV slots.
* NVMe: LMCache filesystem direct I/O to pinned staging RAM, then to the
  same GPU slots. No artificial bandwidth throttle, no GPUDirect Storage.
* Each rank reads its local shard. With TP8, the four KV heads are
  replicated across ranks, doubling aggregate KV bytes relative to TP4.
* Time covers restoring the prefix, waiting for both branches, suffix
  computation and obtaining the first prediction. Scheduling, cache
  creation/eviction and later decode tokens are outside the window.
* Energy uses the NVML cumulative energy counter on each allocated GPU:
  sum the differences, then divide by the repeated request count.
  This is device energy including baseline power. Host, DRAM and SSD
  energy are not in this measurement.
* Two shuffled rounds per cell; each energy window targets 3.5 seconds
  based on a warmup, with at least two requests. Individual points report
  both rounds as well as their mean. The best sampled point is descriptive.
* Per rank, check kernel-reported physical file read bytes, compare output
  logits to a serial restore using the same split, and record first-token
  agreement and cosine similarity with the separate 512-token forward
  reference. Crosses mark a first-token difference or a cosine similarity
  of at most 0.999; such points are excluded from rankings. A discrepant
  concurrent result versus the same-split serial oracle fails the job.
  A host guard samples allocated GPUs for foreign compute processes.
  This does not establish exclusive host memory or SSD bandwidth.

## Outputs

Jobs 1378, 1379, 1380 and 1381 cover TP2, TP1, TP4 and TP8 respectively.
`results/matrix-<job>/windows.jsonl` retains timing samples, per-GPU
counter differences and per-rank disk bytes. `matrix_report.py --snapshot
JOB` exports only complete two-round curves, even when a later request
failed, provided the host guard recorded no foreign compute. These files
are named `matrix-snapshot-<job>-{points.csv,optima.csv,curves.pdf}`.

Job 1387 checks the initial jobs, submits missing-window continuations
where necessary, and schedules `results/matrix-{points.csv,optima.csv,curves.pdf}`.
That final report accepts earlier partial runs only when the new worker explicitly
names its source and its predecessor's GPU process audit saw no foreign work.
The final build requires all 368 distinct points and both rounds per point.
Snapshot 1366 contains the two complete 4K Conversation TP2 curves from
an earlier attempt, before that job stopped at the 8K numerical check.
Do not pool that snapshot into the four-job matrix.
