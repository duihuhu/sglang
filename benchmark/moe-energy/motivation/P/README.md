# LMCache tiered KV experiments

Tested 2026-11-24 on one Slurm-allocated A800-SXM4-80GB in `moe-energy`, BF16 Qwen3-30B-A3B TP1. The experiment is isolated from the container's base Python installation. Results are in `results/`. `vendor/` on the server contains the verified PyPI source, extracted source tree, wheel, and Python environment.

## Code and versions

- [LMCache v0.5.8](https://github.com/LMCache/LMCache/releases/tag/v0.5.8), tagged commit `651617efcd556edf27387b646997869a2805fad2`. `fetch_release.py` checks the SHA256 published by PyPI.
- [Upstream SGLang integration](https://github.com/LMCache/LMCache/blob/v0.5.8/docs/design/integration/sglang/lmcache-unified-radix-cache.md): unified radix cache, engine-neutral multiprocess connector and external LMCache server. This is not the same connector imported by the SGLang checkout `b55738be0ee77a98b12bf68ddd9831346f5f1e38`. The prebuilt CUDA extension from this wheel also needs `libcudart.so.13`, unavailable in the experiment image.
- `hicache_lmcache_fs.py`: plugin for this checkout's `HiCacheStorage` dynamic backend, using the real v0.5.8 `FSL2Adapter`. SGLang handles the GPU/host tiers; LMCache handles filesystem objects. Supports the standard TP1 attention path. No upstream server migration, layer-wise recompute, or GPU-direct I/O is implied. `plugin_smoke.py` verifies lookup, missing keys, prefix length and data after a backend restart. `engine_smoke.py` tests independent live Engine instances. Use a private experiment cache directory; no automatic disk quota eviction is implemented by this adapter.
- `trace_model.py`: controlled offline experiment on the fork's actual model runner and all-layer KV tensors. Transfers before residual prefill are explicitly timed. The filesystem path and dynamic plugin use the same LMCache storage implementation; their scheduler paths and host buffers differ. Model timing numbers below come from this script, not from an HTTP server.

## Paths and results

- `transport-1249.jsonl`: unpaced comparisons, sizes 1, 8, 48, 128 MiB and depths 1, 2, 4, 8. Reported medians exclude one warmup. Buffered by pinned CPU tensors; filesystem opened with `O_DIRECT`. Peaks: host to GPU **25.25 GB/s**, GPU to host **26.06 GB/s**, GPU to host to SSD **3.72 GB/s**. These are decimal GB/s and measured application rates.
- `deep-reads-1253.jsonl`: each pass spans 8 GiB using `O_DIRECT`, one warmup plus three measured passes. At 32 MiB/depth 32, SSD to host **6.92 GB/s**, SSD to host to GPU **6.73 GB/s**. At depth 16: **6.89** and **6.56 GB/s**; at depth 4: **6.80** and **5.83 GB/s**. The process storage byte counter confirms each 8 GiB read. A plateau is local to this device and workload.
- `gdscheck.txt`, `gds-probe.json`: NVMe and NVMe P2PDMA both unsupported; compatibility mode enabled. `gds_probe.py` refuses to report host staging as GDS. No native NVMe-to-GPU latency or bandwidth is available for this node.

## Workloads and results

[Mooncake FAST'25](https://github.com/kvcache-ai/Mooncake/tree/main/FAST25-release) publishes one-hour anonymized conversation and tool/agent traces, including arrivals, input and output lengths and hashes for each 512-token prefix block. There is no original text. Two local copies are verified against official Git blob IDs on load. Token IDs for replay are deterministic placeholders shared across matching blocks. MoE router choices can differ from the original workload.

`trace_workload.py` models all 12,031 conversation and 23,608 tool/agent requests in order, counting cases that require an evicted prefix. It assumes ideal unbounded backing storage, deduplicated writes, LRU and prompt KV only. At a 4 GiB prefix-cache budget, 4,921 conversation and 7,189 tool/agent requests need at least one lower-tier block. At 16 GiB, these counts fall to 4,623 and 4,865. This is a capacity model, not a timed replay or observed cache-hit rate on an 80 GiB server.

`trace-model-1252.jsonl` (conversation) and `trace-model-1254.jsonl` (tool/agent) each have six configurations times 15 requests. The contiguous 12-request window per trace was selected for high restore volume subject to a 16K active-request limit, and keeps relative arrivals. The remaining three requests demonstrate a long displaced prefix, skipping intervening requests and gaps. Prefix residency is capped at 8 blocks (**384 MiB**, separate from the model's active KV arena), so this deliberately models memory pressure. The runner performs actual prefill and checks first-token argmax and logits against full recomputation. It does not benchmark output generation, continuous batching or an energy curve.

| Replay | Full recompute | GPU cache only | Host restore | SSD/LMCache restore |
| --- | ---: | ---: | ---: | ---: |
| Conversation, contiguous window mean, ms | 1443 | 1296 | 1254 | 1253 |
| Tool/agent, contiguous window mean, ms | 1202 | 680 | 282 | 328 |
| Conversation row 7343, ms | 3491 | 3490 | 168 | 420 |
| Tool/agent row 1554, ms | 3571 | 3573 | 253 | 511 |

Service-time column `ttft_s` runs from the start of prefix restore to the calculated first token; reset/input preparation, queueing and cache writeback are excluded. `arrival_to_first_s` includes queueing for contiguous rows; `publish_s` reports subsequent packing/eviction/writeback separately. These serial FCFS experiments do not measure production p95. Model routes use synchronized per-block or four-block transfers; lower-tier time includes final placement into SGLang's KV pool. GPU-cache hits likewise require copying into the runner's working arena.

On conversation row 7343, 31 blocks (15,872 tokens, **1.453 GiB**) are restored and 119 tokens computed. Sequential host restoration takes **71.6 ms** and compute **95.9 ms**; disk restoration takes **324.7 ms** and compute **95.0 ms**. Four-block grouping changes total service time from **167.5 to 163.8 ms** for host, and **419.7 to 431.7 ms** for disk. These case-level differences are single observations per strategy. The result establishes a transfer-dominated case, not a speedup from overlapping compute with I/O.

## Serving-engine validation

`engine-1257.json`: after restarting the engine with the same on-disk KV store, 4,096 of 4,097 prompt tokens were attributed by SGLang to `storage`, with zero host/device hits. Output token was 198 both times. This validates routing and correctness; engine first-call timings include startup effects and should not be used to estimate acceleration. The plugin aligns generic host pages to 4 KiB, with an extra CPU copy only when needed; the final run logged no filesystem alignment fallback.

`pressure-engine-1258.json`: a single running engine (GPU KV limit 17,000 tokens, 2 GiB host KV, storage page 128 tokens) served four consecutive FAST'25 ToolAgent rows 3690–3693 with lengths 6,175, 15,306, 14,869 and 6,168. All four have the same trace arrival timestamp; requests were submitted serially in order. No restart or explicit flush. The last request had 0 GPU, 0 CPU and **3,968 storage-hit tokens**, or 372 MiB, in 1.022 s total service time. This is real capacity-driven restoration with the specified budgets; the per-stage offline durations are not timings of this particular request.

`plot_results.py` generates `results/tiered-kv-summary.pdf` and `.png`. `engine_smoke.py --pressure` reproduces the live capacity experiment.

## Reproduction on this server

Set `R` to this directory on the host and `C` to its container path (`/workspace/MoE_sglang/.../lmcache-tiered`). Run from `$R`. Verified result files are named by Slurm job ID; jobs request one GPU without node exclusivity.

```bash
python3 trace_workload.py
CONTAINER=moe-energy sbatch -p gpu-test --gres=gpu:a800:1 -c 16 --mem=32G -t 00:25:00 \
  -o results/%j.out -e results/%j.err /home/lt/slurm/run-exec.sh \
  "$C/vendor/venv/bin/python" -u "$C/trace_model.py" --trace conversation
```

Replace the final script and arguments with `trace_model.py --trace toolagent`, `bandwidth.py`, `deep_reads.py`, or `engine_smoke.py` (`--mem=40G` for the latter). `gds_probe.py` reads the host GDS diagnostic; on supported hosts run inside a one-GPU allocation with cuFile available and compatibility mode disabled. GPU and SSD measurements should be collected sequentially, not in competing jobs. Keep the LMCache layout namespace separate for every model revision, KV dtype, page size and host layout.
