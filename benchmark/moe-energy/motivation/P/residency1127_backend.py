"""Synchronous TP1 replay on the project's SGLang one_batch ModelRunner.

Absolute input positions, half-open ranges: each forward returns the greedy
prediction *after* its last input. All inputs (including decode and later
turns) come from one immutable, seeded token stream per rid, not free running
model generation. Controller owns timing, turn boundaries and Slurm placement.

Construction/reset prefills A and B through history; D has no GPU slot. For
an independent serial oracle call serial_oracle(rid, ops) before measurements:
ops are ('prefill', lo, hi) or ('decode', pos), in uninterrupted request order,
starting at zero (include history). It returns one prediction per call and
resets A/B afterwards. Match prompt chunking and DECODE boundaries; BF16
EXTEND recompute of previous DECODE inputs need not give bit-identical logits.
Single caller, single process/model, ordinary contiguous BF16 K/V, no overlap.
"""
from __future__ import annotations

import random
from functools import wraps
from types import SimpleNamespace


def _runner(capacity, seed):
    from sglang.benchmark.one_batch import load_model
    from sglang.srt.entrypoints.engine import _set_envs_and_config
    from sglang.srt.layers.moe import initialize_moe_config
    from sglang.srt.layers.quantization.fp4_utils import initialize_fp4_gemm_config
    from sglang.srt.layers.quantization.fp8_utils import initialize_fp8_gemm_config
    from sglang.srt.server_args import PortArgs, ServerArgs

    args = ServerArgs(model_path='/models/Qwen/Qwen1.5-MoE-A2.7B-Chat',
                      dtype='bfloat16', tp_size=1, attention_backend='triton',
                      disable_cuda_graph=True, disable_overlap_schedule=True,
                      disable_radix_cache=True, page_size=1, mem_fraction_static=.9,
                      max_running_requests=2, max_total_tokens=2 * capacity,
                      chunked_prefill_size=512, max_prefill_tokens=capacity,
                      random_seed=seed, log_level='warning')
    _set_envs_and_config(args)
    initialize_moe_config(args)
    initialize_fp8_gemm_config(args)
    initialize_fp4_gemm_config(args)
    return load_model(args, PortArgs.init_new(args), 0, 0)[0].torch_runner


def _inference(method):
    @wraps(method)
    def inner(self, *args, **kwargs):
        with self.t.inference_mode():
            return method(self, *args, **kwargs)
    return inner


class Backend:
    """Two exclusive full-request arenas. release drops only GPU ownership."""

    def __init__(self, history: int, output: int, seed: int):
        import torch

        if history < 1 or output < 1:
            raise ValueError('history and output must be positive')
        self.history, self.output, self.seed = history, output, seed
        self.capacity = history + max(512, output)
        self.t = torch
        with torch.inference_mode():
            self.runner = _runner(self.capacity, seed)
        self.device = torch.device(self.runner.device)
        self.allocator = self.runner.token_to_kv_pool_allocator
        self.req_pool = self.runner.req_to_token_pool
        if (self.allocator.available_size() != 2 * self.capacity or
                self.capacity > self.runner.model_config.context_len):
            raise RuntimeError('model context or physical KV budget cannot fit two full arenas')
        pool = self.runner.token_to_kv_pool
        self.buffers = (*pool.k_buffer, *pool.v_buffer)
        if not all(z.ndim == 3 and z.shape == self.buffers[0].shape and
                   z.dtype == torch.bfloat16 for z in self.buffers):
            raise RuntimeError('requires uniform BF16 NHD K/V buffers')
        self.bytes_per_token = sum(z[0].numel() * z.element_size() for z in self.buffers)
        self.positions = torch.arange(self.capacity, dtype=torch.int64, device=self.device)
        self.tokens, self.live, self.host = {}, {}, {}
        for rid in ('A', 'B', 'D'):
            self._tokens(rid)
        self.reset()

    def _tokens(self, rid):
        if not isinstance(rid, str):
            raise TypeError('rid must be a stable string')
        if rid not in self.tokens:
            rng = random.Random(f'residency1127:{self.seed}:{rid}')
            self.tokens[rid] = self.t.tensor(rng.choices(range(100, 150000), k=self.capacity),
                                             dtype=self.t.int64, device=self.device)
        return self.tokens[rid]

    @_inference
    def attach(self, rid):
        """Allocate one physical SGLang row and full contiguous KV arena, empty."""
        if rid in self.live or len(self.live) >= 2:
            raise RuntimeError(f'cannot attach {rid!r}; current owners: {list(self.live)}')
        tokens = self._tokens(rid)
        req = SimpleNamespace(req_pool_idx=None)
        if self.req_pool.alloc([req]) is None:
            raise RuntimeError('request pool exhausted')
        slots = None
        try:
            slots = self.allocator.alloc(self.capacity)
            if slots is None:
                raise RuntimeError('KV pool exhausted')
            base = int(slots[0].item())
            if not self.t.equal(slots, self.positions + base):
                raise RuntimeError('fragmented KV arena')
            idx = req.req_pool_idx
            self.req_pool.req_to_token[idx, :self.capacity] = slots
            row = self.t.tensor([idx], dtype=self.t.int64, device=self.device)
            self.t.cuda.synchronize(self.device)
            self.live[rid] = SimpleNamespace(req=req, row=row, slots=slots, base=base,
                                             tokens=tokens, end=0, valid=bytearray(self.capacity))
        except BaseException:
            if slots is not None:
                self.allocator.free(slots)
            self.req_pool.free(req)
            raise

    @_inference
    def release(self, rid):
        s = self.live[rid]
        self.req_pool.req_to_token[s.req.req_pool_idx, :self.capacity].zero_()
        self.allocator.free(s.slots)
        self.req_pool.free(s.req)
        self.t.cuda.synchronize(self.device)
        del self.live[rid]

    def _mark(self, s, lo, hi):
        s.valid[lo:hi] = b'\1' * (hi - lo)
        if lo <= s.end < hi:
            hole = s.valid.find(0, hi)
            s.end = self.capacity if hole == -1 else hole

    def _forward(self, rid, lo, hi, decode):
        from sglang.srt.model_executor.forward_batch_info import CaptureHiddenMode, ForwardBatch, ForwardMode
        from sglang.srt.speculative.spec_info import SpeculativeAlgorithm

        s = self.live[rid]
        if not (0 <= lo < hi <= self.capacity and lo <= s.end):
            raise ValueError(f'{rid}: invalid input [{lo},{hi}), ready prefix {s.end}')
        t, n = self.t, hi - lo
        lens = t.tensor([hi], dtype=t.int64, device='cpu')
        def i32(v):
            return t.tensor([v], device=self.device, dtype=t.int32)
        extra = {} if decode else dict(extend_num_tokens=n, extend_seq_lens=i32(n),
                extend_prefix_lens=i32(lo), extend_start_loc=i32(0),
                extend_prefix_lens_cpu=[lo], extend_seq_lens_cpu=[n],
                extend_logprob_start_lens_cpu=[0], is_extend_in_batch=True)
        with t.inference_mode():
            fb = ForwardBatch(forward_mode=ForwardMode.DECODE if decode else ForwardMode.EXTEND,
                              batch_size=1, input_ids=s.tokens[lo:hi], req_pool_indices=s.row,
                              seq_lens=i32(hi), seq_lens_cpu=lens, out_cache_loc=s.slots[lo:hi],
                              seq_lens_sum=hi, positions=self.positions[lo:hi],
                              capture_hidden_mode=CaptureHiddenMode.NULL,
                              spec_algorithm=SpeculativeAlgorithm.NONE, num_token_non_padded_cpu=n,
                              **extra)
            logits = self.runner.forward(fb).logits_output.next_token_logits
            pred = int(logits.argmax(dim=-1).item())
        self._mark(s, lo, hi)
        return pred

    def prefill(self, rid, lo, hi) -> int:
        return self._forward(rid, lo, hi, False)

    def decode(self, rid, pos) -> int:
        return self._forward(rid, pos, pos + 1, True)

    @_inference
    def offload(self, rid, n):
        """Publish a pinned [0,n) snapshot. GPU allocation remains until release."""
        s = self.live[rid]
        if not 0 <= n <= s.end:
            raise ValueError(f'{rid}: cannot offload {n} tokens with ready prefix {s.end}')
        old = self.host.get(rid)
        ram = old[0] if old and old[0].size(1) >= n else self.t.empty(
            (len(self.buffers), n, *self.buffers[0].shape[1:]), dtype=self.buffers[0].dtype,
            device='cpu', pin_memory=True)
        for dst, src in zip(ram, self.buffers):
            dst[:n].copy_(src[s.base:s.base+n], non_blocking=True)
        self.t.cuda.synchronize(self.device)
        self.host[rid] = (ram, n)

    def restore(self, rid, lo, hi):
        s = self.live[rid]
        ram, n = self.host[rid]
        if not 0 <= lo <= hi <= n:
            raise ValueError(f'{rid}: range [{lo},{hi}) exceeds snapshot length {n}')
        with self.t.inference_mode():
            for src, dst in zip(ram, self.buffers):
                dst[s.base+lo:s.base+hi].copy_(src[lo:hi], non_blocking=True)
        self.t.cuda.synchronize(self.device)
        self._mark(s, lo, hi)

    def clear(self):
        """Drop all GPU leases and CPU snapshots, preserving the loaded model."""
        for rid in list(self.live):
            self.release(rid)
        self.host.clear()

    def reset(self):
        self.clear()
        for rid in ('A', 'B'):
            self.attach(rid)
            for lo in range(0, self.history, 512):
                self.prefill(rid, lo, min(lo + 512, self.history))

    def serial_oracle(self, rid, ops):
        """Destructive setup-only reference run; finishes in the reset state."""
        self.clear()
        try:
            self.attach(rid)
            out = []
            for mode, *args in ops:
                if mode not in ('prefill', 'decode'):
                    raise ValueError(mode)
                out.append(getattr(self, mode)(rid, *args))
            return out
        finally:
            self.reset()
