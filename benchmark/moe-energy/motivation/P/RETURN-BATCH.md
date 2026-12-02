# Returning conversation batches

This is a controlled simultaneous-return microbenchmark, not an online ShareGPT
replay or a reproduction of a serving scheduler. Within one TP1 ModelRunner
forward, each sequence has its own request index, position IDs, token map and KV
slots. Fixed-seed synthetic token streams are divided across sessions; boundaries
change the attention context. No inter-session KV is shared.

The primary workload is one batch of 16,384 history tokens and 1,024 new tokens:
`1*(16384+1024)`, `4*(4096+256)`, `16*(1024+64)`. The separate tail case in
job 1400 is `1*(32768+1024)` on the same checkpoint. All use Qwen3-30B-A3B
BF16, one A800, SGLang Triton, 256-token disk pages. Each full history restore
is 1.5 GiB for the primary workload or 3 GiB for the tail. Each point recomputes
0, 25, 50, 75 or 100 percent of **each session's** history in one batched call.
Remaining pages load concurrently into disjoint slots. The new tokens run in a
second batched forward after both branches finish, including at the 100% endpoint.
ForwardBatch metadata is prebuilt; scheduler, client and model startup are excluded.

* `cpu`: load pinned resident host KV.
* `cold`: start direct file reads at arrival, stage in pinned host memory, copy
  into GPU layer KV slots. One reader, unthrottled LMCache FSL2Adapter.
* `prefetch`: read the exact needed pages from the same files into pinned host
  buffers before arrival, then use the same H2D strategy. Ideal prediction and
  sufficient lead time; the default is no artificial idle gap before arrival.
* `ttft_ms`: from arrival to all sessions' first predictions, excluding external
  queueing. `pre_ms`: preceding prefetch time. `total_ms`: their sum.
* `J_batch`: GPU cumulative energy counter delta across the complete repeated
  batches, including any pre-arrival reads, divided by batch count. `J_request`
  divides batch energy by the number of sessions, not a per-process measurement.
  There are no CPU, SSD or DRAM energy counters in this test.
* Two shuffled rounds and calibration to approximately three seconds per energy
  window. Counter deltas and exact physical read bytes checked per window. GPU
  process guard is checked before producing the report. Shared-host bandwidth is
  not reserved. First-token equality and cosine are checked against a same-split
  serial oracle for every session, with separate reference metrics for changes
  from the original history-generation forwards.

Entry points: `return_batch.py`, `return_batch_report.py`. Raw results are under
`results/return-batch-<job>/windows.jsonl`; the report writes CSV and PDF in `results/`.
