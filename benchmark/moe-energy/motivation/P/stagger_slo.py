"""Qwen1.5-MoE TP1 BF16: staggered two-request O_DIRECT KV experiment.

Use --self-test on CPU. Real mode must be launched by the operator in the
existing guarded allocation, with this directory's vendor/venv Python.
Each pair ends at the two greedy first tokens (no additional decode).
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, replace
from itertools import product
import json
import math
import os
from pathlib import Path
import random
import re
import shutil
import signal
import socket
import statistics
import subprocess
import tempfile
import threading
import time
from types import SimpleNamespace


POLICIES = ('all-load', 'arrival-lock', 'joint-dynamic')
HISTORY = 4096
WRITE_LIMIT = 1 << 30
COMPUTE, IO = 'compute', 'io'


def check(ok, message):
    if not ok:
        raise RuntimeError(message)


@dataclass
class Request:
    arrival: float
    high: int
    blocks: int
    low: int = 0
    cut: int = 0
    done: float = None
    token: int = None
    logits: object = None


@dataclass(frozen=True)
class Op:
    resource: str
    rid: str
    kind: str
    block: int


def next_op(resource, requests, busy, slo):
    """EDF within each resource; reservations are included in low/high."""
    for rid, r in sorted(requests.items(), key=lambda kv: (kv[1].arrival + slo, kv[0])):
        if r.done is not None:
            continue
        if resource == IO and r.high > r.cut:
            return Op(IO, rid, 'restore', r.high - 1)
        if resource == COMPUTE:
            if r.low < r.cut:
                return Op(COMPUTE, rid, 'recompute', r.low)
            if r.low == r.high and not any(op.rid == rid for op, _ in busy.values()):
                return Op(COMPUTE, rid, 'suffix', r.blocks)
    return None


def reserve(requests, op):
    r = requests[op.rid]
    if op.kind == 'restore':
        check(r.low <= r.cut < r.high and op.block == r.high - 1, 'invalid tail reservation')
        r.high -= 1
    elif op.kind == 'recompute':
        check(r.low < r.cut <= r.high and op.block == r.low, 'invalid head reservation')
        r.low += 1


def predict(requests, busy, now, slo, cost):
    """Roll out only arrived requests under the same non-preemptive EDF rule."""
    forecast = {rid: replace(r, logits=None) for rid, r in requests.items()}
    running = {res: (op, max(now, start + cost[op.kind]))
               for res, (op, start) in busy.items()}
    t = now
    while any(r.done is None for r in forecast.values()):
        for res in (COMPUTE, IO):
            if res not in running:
                op = next_op(res, forecast, running, slo)
                if op:
                    reserve(forecast, op)
                    running[res] = (op, t + cost[op.kind])
        check(running, 'forecast deadlock')
        t = min(end for _, end in running.values())
        for res, (op, end) in list(running.items()):
            if end <= t:
                if op.kind == 'suffix':
                    forecast[op.rid].done = end
                del running[res]
    return {rid: r.done for rid, r in forecast.items() if requests[rid].done is None}


def choose(policy, requests, busy, arrived, now, slo, cost):
    """Small grid, minimize deadline misses/tardiness, then I/O and makespan."""
    live = {rid: r for rid, r in requests.items() if r.done is None}
    old = {rid: r.cut for rid, r in live.items()}
    grid = []
    for rid, r in live.items():
        if policy == 'all-load':
            grid.append([0])
        elif policy == 'arrival-lock' and rid != arrived:
            grid.append([r.cut])
        else:
            grid.append(sorted({r.low + (r.high - r.low) * i // 4 for i in range(5)} | {r.cut}))
    best = None
    for cuts in product(*grid):
        for r, cut in zip(live.values(), cuts):
            check(r.low <= cut <= r.high, 'attempted to revoke submitted work')
            r.cut = cut
        ends = predict(requests, busy, now, slo, cost)
        late = [max(0., end - live[rid].arrival - slo) for rid, end in ends.items()]
        score = (sum(x > 0 for x in late), sum(late),
                 sum(r.high - r.cut for r in live.values()), max(ends.values()), cuts)
        if best is None or score < best[0]:
            best = score, cuts, ends
    score, cuts, ends = best
    for r, cut in zip(live.values(), cuts):
        r.cut = cut
    return dict(old=old, cuts=dict(zip(live, cuts)), estimate_done_s=ends,
                predicted_feasible=score[0] == 0, predicted_misses=score[0],
                predicted_tardiness_s=score[1])


class Infeasible(RuntimeError):
    def __init__(self, message, detail):
        super().__init__(message)
        self.detail = detail


def run_pair(backend, policy, blocks, offset, slo, cost):
    start = backend.now()
    busy, requests, events = {}, {}, []
    future = iter((('A', 0.), ('B', offset)))
    arrival = next(future)
    pending = []
    while len(requests) != 2 or any(r.done is None for r in requests.values()):
        now, delivered = backend.poll(start)
        pending.extend(delivered)
        pending.sort(key=lambda event: event[0])
        if pending and (arrival is None or pending[0][0] <= arrival[1]):
            at, op, result, error = pending.pop(0)
            if error is not None:
                raise error
            check(busy.pop(op.resource)[0] == op, 'completion without matching reservation')
            if op.kind == 'suffix':
                r = requests[op.rid]
                r.done, (r.token, r.logits) = at, result
            events.append(dict(event='complete', at_s=at, **vars(op)))
            continue
        if arrival is not None and arrival[1] <= now:
            rid, due = arrival
            state = {k: dict(low_reserved=r.low, high_reserved=r.high, cut=r.cut,
                             completed_s=r.done,
                             valid_head_end=r.low - sum(op.rid == k and op.kind == 'recompute'
                                                        for op, _ in busy.values()),
                             valid_tail_begin=r.high + sum(op.rid == k and op.kind == 'restore'
                                                           for op, _ in busy.values()))
                     for k, r in requests.items()}
            snapshot = dict(event='arrive', request=rid, at_s=due, observed_s=now, state=state,
                            inflight=[dict(**vars(op), submitted_s=t) for op, t in busy.values()])
            events.append(snapshot)
            if rid == 'B' and requests['A'].done is not None:
                raise Infeasible('A completed before B arrived: no staggered overlap', dict(events=events))
            requests[rid] = Request(due, blocks, blocks)
            plan = choose(policy, requests, busy, rid, now, slo, cost)
            events.append(dict(event='decision', request=rid, at_s=backend.now() - start, **plan))
            arrival = next(future, None)
            continue
        dispatched = False
        for res in (COMPUTE, IO):
            if res in busy:
                continue
            op = next_op(res, requests, busy, slo)
            if op is None:
                continue
            deadline = None if arrival is None else start + arrival[1]
            # The backend atomically checks the next arrival and pending completions
            # before accepting one operation. Scheduler never sees B/cost for B early.
            stamp = backend.submit(op, deadline)
            if stamp is not None:
                reserve(requests, op)
                busy[res] = op, stamp - start
                events.append(dict(event='submit', at_s=stamp - start, **vars(op)))
            dispatched = True
            break  # ingest observations before the next submission
        if not dispatched:
            check(busy or arrival is not None, 'scheduler deadlock')
            backend.wait(None if arrival is None else start + arrival[1])
    result = {}
    for rid, r in requests.items():
        check(r.low == r.high == r.cut, 'suffix did not cover full KV')
        ttft = r.done - r.arrival
        result[rid] = dict(arrival_s=r.arrival, first_token=r.token, ttft_s=ttft,
                           slo_hit=ttft <= slo, recompute_blocks=r.cut, restore_blocks=blocks-r.cut)
    return dict(requests=result, events=events, both_done_s=max(r.done for r in requests.values())), {
        rid: r.logits for rid, r in requests.items()}


class ThreadBackend:
    """Publish device-synchronized completions under the same lock as submits."""
    now = staticmethod(time.perf_counter)

    def __init__(self, pools, action):
        self.cv = threading.Condition()
        self.ready = []
        self.pools, self.action = pools, action

    def poll(self, start):
        with self.cv:
            out, self.ready = self.ready, []
            return self.now() - start, [(at-start, *payload) for at, *payload in out]

    def submit(self, op, arrival):
        def work():
            result = error = None
            try:
                result = self.action(op)
            except BaseException as exc:
                error = exc
            with self.cv:
                self.ready.append((self.now(), op, result, error))
                self.cv.notify()

        with self.cv:
            now = self.now()
            if self.ready or (arrival is not None and now >= arrival):
                return None
            self.pools[op.resource].submit(work)
            return now

    def wait(self, arrival):
        with self.cv:
            if not self.ready:
                self.cv.wait(None if arrival is None else max(0., arrival-self.now()))


@contextmanager
def snapshot_files(root, byte_counts, reserve):
    dev = subprocess.check_output(['findmnt', '-n', '-o', 'MAJ:MIN', '-T', str(root)],
                                  text=True).strip()
    check(re.fullmatch(r'nvme\d+n\d+(?:p\d+)?', (Path('/sys/dev/block') / dev).resolve().name),
          f'cannot verify NVMe backing for {root}: {dev}')
    check(all(0 < n <= WRITE_LIMIT for n in byte_counts.values()),
          f'per-request stage write exceeds 1 GiB: {byte_counts}')
    check(shutil.disk_usage(root).free >= reserve + sum(byte_counts.values()),
          'snapshot allocation would leave less than 24 GiB free')
    with tempfile.TemporaryDirectory(dir=root, prefix='.stagger-slo-') as td, ExitStack() as stack:
        fds = {}
        for rid, size in byte_counts.items():
            path = Path(td) / rid
            fd = os.open(path, os.O_RDWR | os.O_CREAT | os.O_EXCL | os.O_DIRECT, 0o600)
            stack.callback(os.close, fd)
            path.unlink()
            os.posix_fallocate(fd, 0, size)
            fds[rid] = fd
        check(shutil.disk_usage(root).free >= reserve, 'disk reserve exhausted')
        yield fds


def real_run(args, overnight, write):
    import sys

    uuids, minors = overnight.guard(1)  # no CUDA imports or mapping changes before this
    check(set(minors) <= {4, 5}, f'expected current A800 physical minor 4 or 5: {minors}')
    check(Path(sys.prefix).resolve() == (overnight.ROOT / 'vendor/venv').resolve(),
          'use vendor/venv/bin/python')
    import pynvml as nv
    import torch
    from ratio_energy import disk
    from trace_model import SGLangCakeSession

    page, suffix = overnight.PAGE, overnight.SUFFIX
    blocks = HISTORY // page
    torch.set_num_threads(1)
    nv.nvmlInit()
    with ExitStack() as stack:
        stack.callback(nv.nvmlShutdown)
        handle = nv.nvmlDeviceGetHandleByUUID(uuids[0])
        name = nv.nvmlDeviceGetName(handle)
        if isinstance(name, bytes):
            name = name.decode()
        check('A800' in name, f'expected A800, got {name}')

        def energy():
            return nv.nvmlDeviceGetTotalEnergyConsumption(handle) / 1000.

        energy()  # fail early if the NVML counter is unsupported
        torch.cuda.set_device(0)
        with socket.socket() as sock:
            sock.bind(('127.0.0.1', 0))
            port = sock.getsockname()[1]
        runner = overnight.model(SimpleNamespace(model='q15', tp=1, batch=2, history=HISTORY), 0, port)
        stack.enter_context(torch.inference_mode())
        sessions = {}
        tokens = {}
        for i, rid in enumerate(('A', 'B')):
            s = SGLangCakeSession(runner, HISTORY + suffix, coordinated=True)
            stack.callback(s.close)
            sessions[rid] = s
            tokens[rid] = random.Random(args.seed + i).choices(range(100, 32000), k=HISTORY+suffix)
        s = sessions['A']
        buffers = [v for pair in zip(s.keys, s.values) for v in pair]
        check(all(z.dtype == torch.bfloat16 and z.shape[1:] == buffers[0].shape[1:]
                  for z in buffers), 'expected uniform BF16 KV layout')
        shape = (len(buffers), page, *buffers[0].shape[1:])
        stage = torch.empty(shape, dtype=torch.bfloat16, pin_memory=True)
        stage_bytes = stage.nbytes
        check(stage.data_ptr() % 4096 == stage_bytes % 4096 == 0, 'unaligned O_DIRECT page')
        check(all(s.bytes_per_token * page == stage_bytes for s in sessions.values()), 'KV size mismatch')
        stage_view = memoryview(stage.view(torch.uint8).numpy()).cast('B')
        sizes = {rid: blocks * stage_bytes for rid in sessions}
        fds = stack.enter_context(snapshot_files(overnight.ROOT, sizes, overnight.RESERVE))
        copy_stream = torch.cuda.Stream()
        pools = {res: stack.enter_context(ThreadPoolExecutor(max_workers=1, thread_name_prefix=res))
                 for res in (COMPUTE, IO)}

        @torch.inference_mode()
        def action(op):
            with torch.cuda.device(0):
                s = sessions[op.rid]
                lo = op.block * page
                if op.kind == 'restore':
                    check(lo < HISTORY, 'restore outside history')
                    check(os.preadv(fds[op.rid], [stage_view], op.block * stage_bytes) == stage_bytes,
                          'short O_DIRECT read')
                    with torch.cuda.stream(copy_stream):
                        for j, z in enumerate(buffers):
                            z[s.base+lo:s.base+lo+page].copy_(stage[j], non_blocking=True)
                        copy_stream.synchronize()
                elif op.kind == 'recompute':
                    s.compute(lo, lo+page)
                elif op.kind == 'suffix':
                    s.compute(HISTORY, HISTORY+suffix)
                    with torch.cuda.stream(s.compute_stream):
                        logits = s.last_logits.reshape(-1, s.last_logits.shape[-1])[-1].detach()
                        token = int(logits.argmax().item())
                    return token, logits
                else:
                    raise ValueError(op)

        def sync_action(rid, kind, block):
            res = IO if kind == 'restore' else COMPUTE
            return pools[res].submit(action, Op(res, rid, kind, block)).result()

        refs = {}
        for rid, s in sessions.items():
            s.reset(tokens[rid], poison=True)
            # Independent full recompute uses a different chunking from all plans.
            for lo in range(0, HISTORY, 512):
                pools[COMPUTE].submit(s.compute, lo, lo+512).result()
            token, logits = sync_action(rid, 'suffix', blocks)
            refs[rid] = token, logits.float().cpu()
            for block in range(blocks):
                lo = s.base + block * page
                for j, z in enumerate(buffers):
                    stage[j].copy_(z[lo:lo+page], non_blocking=True)
                torch.cuda.synchronize()
                check(os.pwritev(fds[rid], [stage_view], block * stage_bytes) == stage_bytes,
                      'short O_DIRECT write')
            os.fsync(fds[rid])
        check(shutil.disk_usage(overnight.ROOT).free >= overnight.RESERVE, 'disk reserve exhausted')

        # Independent short calibration on A only, after kernel/IO initialization.
        samples = {kind: [] for kind in ('restore', 'recompute', 'suffix')}
        for _ in range(2):
            sessions['A'].reset(tokens['A'], poison=True)
            for b in range(blocks-1, -1, -1):
                t = time.perf_counter()
                sync_action('A', 'restore', b)
                samples['restore'].append(time.perf_counter()-t)
            for b in range(8):
                t = time.perf_counter()
                sync_action('A', 'recompute', b)
                samples['recompute'].append(time.perf_counter()-t)
            for _ in range(4):
                t = time.perf_counter()
                sync_action('A', 'suffix', blocks)
                samples['suffix'].append(time.perf_counter()-t)
        cost = {k: statistics.median(v) for k, v in samples.items()}
        load_only = blocks * cost['restore'] + cost['suffix']
        optimistic = blocks / (1/cost['restore'] + 1/cost['recompute']) + cost['suffix']
        offset = args.offset_ms / 1000 if args.offset_ms is not None else .25 * optimistic
        slo = args.slo_ms / 1000 if args.slo_ms is not None else 1.25 * load_only
        backend = ThreadBackend(pools, action)
        order = list(POLICIES)
        random.Random(args.seed).shuffle(order)
        write(dict(type='configuration', model='Qwen1.5-MoE-A2.7B-Chat', tp=1, dtype='bfloat16',
                   gpu=name, physical_gpu_ids=minors, uuids=uuids, history=HISTORY, suffix=suffix,
                   page=page, staged_bytes=sizes, seed=args.seed, calibration_s=cost, samples_s=samples,
                   slo_s=slo, offset_s=offset, policy_order=order,
                   default_offset='0.25 * optimistic isolated overlap estimate',
                   default_slo='1.25 * calibrated isolated all-load TTFT',
                   optimizer='arrival-only quarter-grid heuristic, EDF; misses/tardiness/IO/makespan'))

        def trial(policy, phase):
            try:
                return run_pair(backend, policy, blocks, offset, slo, cost)
            except Infeasible as exc:
                exc.detail.update(policy=policy, phase=phase)
                raise

        serial = {}

        def oracle(rid, cut):
            key = rid, cut
            if key not in serial:
                sessions[rid].reset(tokens[rid], poison=True)
                for b in range(cut):
                    sync_action(rid, 'recompute', b)
                for b in range(blocks-1, cut-1, -1):
                    sync_action(rid, 'restore', b)
                token, logits = sync_action(rid, 'suffix', blocks)
                serial[key] = token, logits.float().cpu()
            return serial[key]

        def compare(observed, reference):
            score = float(torch.nn.functional.cosine_similarity(observed, reference, dim=0))
            return score if math.isfinite(score) else None

        def window(policy):
            # A poisoned correctness run is outside the energy window. The timed
            # pairs overwrite every history slot before suffix; no extra reset kernels.
            for rid, s in sessions.items():
                s.reset(tokens[rid], poison=True)
            sample, logits = trial(policy, 'correctness')
            # Keep one logit vector per (request, final cut) for cosine checks;
            # the timed path does not copy logits to CPU or run validation forwards.
            plan_samples = {(rid, x['recompute_blocks']): (x, logits[rid])
                            for rid, x in sample['requests'].items()}
            t = time.perf_counter()
            while time.perf_counter()-t < 2.:
                trial(policy, 'warmup')
            warm_s = time.perf_counter()-t
            pairs = []
            b0 = disk()
            e0 = energy()
            t = time.perf_counter()
            while time.perf_counter()-t < 10.:
                pair_e0 = energy()
                pair, logits = trial(policy, 'measurement')
                pair['gpu_J'] = energy() - pair_e0
                pairs.append(pair)
                for rid, x in pair['requests'].items():
                    plan_samples.setdefault((rid, x['recompute_blocks']), (x, logits[rid]))
            wall_s = time.perf_counter()-t
            joules = energy()-e0
            actual_bytes = disk()-b0
            expected_bytes = sum(x['restore_blocks'] * stage_bytes for pair in pairs
                                 for x in pair['requests'].values())
            for pair in [sample, *pairs]:
                for rid, x in pair['requests'].items():
                    token, _ = oracle(rid, x['recompute_blocks'])
                    x['serial_token'] = token
                    x['serial_token_match'] = x['first_token'] == token
                    x['reference_token'] = refs[rid][0]
                    x['reference_token_match'] = x['first_token'] == refs[rid][0]
            for (rid, cut), (x, logits) in plan_samples.items():
                obs = logits.float().cpu()
                same_cos = compare(obs, serial[rid, cut][1])
                ref_cos = compare(obs, refs[rid][1])
                x.update(serial_cosine=same_cos, reference_cosine=ref_cos,
                         serial_match=x['serial_token_match'] and same_cos is not None and same_cos > .999,
                         reference_match=x['reference_token_match'] and ref_cos is not None and ref_cos > .999)
            io_ok = actual_bytes == expected_bytes
            energy_ok = (math.isfinite(joules) and joules > 0 and
                         all(math.isfinite(pair['gpu_J']) and pair['gpu_J'] >= 0 for pair in pairs))
            for pair in pairs:
                if not math.isfinite(pair['gpu_J']):
                    pair['gpu_J'] = None
            serial_ok = (all(x['serial_match'] for x, _ in plan_samples.values()) and
                         all(x['serial_token_match'] for pair in pairs for x in pair['requests'].values()))
            ref_ok = (all(x['reference_match'] for x, _ in plan_samples.values()) and
                      all(x['reference_token_match'] for pair in pairs for x in pair['requests'].values()))
            valid = io_ok and energy_ok and serial_ok
            write(dict(type='window', policy=policy, valid=valid, independent_reference_match=ref_ok,
                       same_plan_match=serial_ok, warmup_s=warm_s, wall_s=wall_s, pair_count=len(pairs),
                       gpu_total_J=joules if energy_ok else None,
                       gpu_mean_J_per_pair=joules / len(pairs) if energy_ok else None,
                       ssd_read_bytes=actual_bytes, expected_ssd_read_bytes=expected_bytes,
                       slo_hits={rid: sum(p['requests'][rid]['slo_hit'] for p in pairs) for rid in sessions},
                       correctness_sample=sample, pairs=pairs))
            return valid

        all_valid = True
        for policy in order:
            try:
                all_valid &= window(policy)
            except Infeasible as exc:
                # A was already complete, so this trial has no in-flight work.
                # Keep the same offset for the other policies and save the evidence.
                write(dict(type='infeasible', valid=False, reason=str(exc), **exc.detail))
        check(all_valid, 'one or more windows failed energy, O_DIRECT, or same-plan validation')


def self_test():
    """Deterministic clock + real condition-variable/thread CPU smoke test."""
    cost = dict(recompute=2., restore=1., suffix=.5)

    class Fake:
        def __init__(self):
            self.t, self.queued = 0., []
            self.valid = {rid: set() for rid in ('A', 'B')}

        def now(self):
            return self.t

        def submit(self, op, arrival):
            if arrival is not None and self.t >= arrival:
                return None
            check(not any(other.resource == op.resource for _, other in self.queued), 'worker overlap')
            valid = self.valid[op.rid]
            if op.kind in ('suffix', 'recompute'):
                check(set(range(op.block)) <= valid, 'read invalid prefix KV')
            if op.kind == 'suffix':
                check(valid == set(range(op.block)), 'missing tail KV')
            self.queued.append((self.t + cost[op.kind], op))
            return self.t

        def wait(self, arrival):
            self.t = min([t for t, _ in self.queued] + ([] if arrival is None else [arrival]))

        def poll(self, start):
            due = []
            for end, op in self.queued[:]:
                if end > self.t:
                    continue
                self.queued.remove((end, op))
                valid = self.valid[op.rid]
                if op.kind != 'suffix':
                    check(op.block not in valid, 'duplicate KV operation')
                    valid.add(op.block)
                due.append((end-start, op, (ord(op.rid), None) if op.kind == 'suffix' else None, None))
            return self.t-start, due

    changed = False
    for offset, slo in product((.5, 1., 2.5), (5., 8., 12., 25.)):
        for policy in POLICIES:
            pair, _ = run_pair(Fake(), policy, 8, offset, slo, cost)
            events = pair['events']
            choices = [e for e in events if e['event'] == 'decision']
            b = next(e for e in events if e['event'] == 'arrive' and e['request'] == 'B')
            check(b['state']['A']['completed_s'] is None, 'test did not stagger')
            check(all(e['at_s'] >= offset for e in events if e.get('rid') == 'B'), 'early B submit')
            isolated, _ = run_pair(Fake(), policy, 8, offset/2, slo, cost)
            check(choices[0] == isolated['events'][1] and set(choices[0]['cuts']) == {'A'},
                  'first decision depended on future arrival')
            if policy == 'arrival-lock':
                check(choices[1]['cuts']['A'] == choices[0]['cuts']['A'], 'arrival lock moved')
            if policy == 'joint-dynamic':
                changed |= choices[1]['cuts']['A'] != choices[0]['cuts']['A']
            if policy == 'all-load':
                check(all(x['restore_blocks'] == 8 for x in pair['requests'].values()), 'all-load recomputed')
    check(changed, 'test cases did not exercise joint replanning')
    try:
        run_pair(Fake(), 'all-load', 8, 9., 10., cost)
    except Infeasible as exc:
        check(exc.detail['events'][-1]['state']['A']['completed_s'] == 8.5, 'incorrect late-arrival state')
    else:
        raise RuntimeError('non-overlapping pair accepted')

    def action(op):
        time.sleep(.025)
        return (ord(op.rid), None) if op.kind == 'suffix' else None

    with ThreadPoolExecutor(1) as compute, ThreadPoolExecutor(1) as io:
        backend = ThreadBackend({COMPUTE: compute, IO: io}, action)
        pair, _ = run_pair(backend, 'joint-dynamic', 4, .01, .2, {k: .025 for k in cost})
        check([x['first_token'] for x in pair['requests'].values()] == [65, 66], 'bad threaded result')
    print('CPU self-test passed: 36 fake-clock runs, non-overlap rejection, threaded scheduler')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--self-test', action='store_true', help='CPU only; no CUDA or Slurm')
    parser.add_argument('--seed', type=int, default=1126)
    parser.add_argument('--offset-ms', type=float)
    parser.add_argument('--slo-ms', type=float)
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return
    for key in ('offset_ms', 'slo_ms'):
        value = getattr(args, key)
        if value is not None and not (math.isfinite(value) and value > 0):
            parser.error(f'--{key.replace("_", "-")} must be positive and finite')
    import overnight1126_worker as overnight

    job = os.environ.get('SLURM_JOB_ID', '')
    check(re.fullmatch(r'[0-9]+', job), 'real mode requires a numeric job ID')
    check(shutil.disk_usage(overnight.ROOT).free >= overnight.RESERVE,
          'less than 24 GiB free; will not write results')
    output = overnight.ROOT / 'results' / f'stagger-slo-{job}' / 'windows.jsonl'
    output.parent.mkdir(parents=True, exist_ok=True)

    def stop(*_):
        raise KeyboardInterrupt('received SIGTERM')

    signal.signal(signal.SIGTERM, stop)
    with output.open('x') as f:
        def write(record):
            print(json.dumps(dict(job_id=job, **record), allow_nan=False), file=f, flush=True)
            os.fsync(f.fileno())

        try:
            real_run(args, overnight, write)
        except (Exception, KeyboardInterrupt) as exc:
            write(dict(type='error', valid=False, reason=str(exc), error_type=type(exc).__name__))
            raise
    print(output)


if __name__ == '__main__':
    main()
