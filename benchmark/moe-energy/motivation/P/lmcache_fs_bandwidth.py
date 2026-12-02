"""Benchmark LMCache FSL2Adapter completions, not raw disk or GPU copies."""
import argparse
import json
import mmap
import os
from pathlib import Path
import random
import select
import tempfile
from time import perf_counter
from types import SimpleNamespace

from lmcache.v1.distributed.api import ObjectKey
from lmcache.v1.distributed.l2_adapters.fs_l2_adapter import FSL2Adapter, FSL2AdapterConfig
from lmcache.v1.platform.event_notifier import consume_fd

ROOT = Path(__file__).resolve().parent / 'results'
MIB = 2**20


def io_bytes():
    return {k: int(v) for k, v in (line.split(': ') for line in Path('/proc/self/io').read_text().splitlines())}


def transfer(fs, keys, objects, width, batch, write, size):
    fd = fs.get_store_event_fd() if write else fs.get_load_event_fd()
    poll = select.poll()
    poll.register(fd, select.POLLIN)
    pending = {}
    cursor = 0
    start = perf_counter()
    before = io_bytes()
    while cursor < len(keys) or pending:
        while cursor < len(keys) and len(pending) < width:
            slots = next(i for i in range(width) if i not in pending.values())
            k = keys[cursor:cursor + batch]
            obj = objects[slots * batch:(slots + 1) * batch]
            task = (fs.submit_store_task if write else fs.submit_load_task)(k, obj)
            pending[task] = slots
            cursor += batch
        if not poll.poll(60000):
            raise TimeoutError(f'LMCache {pending}')
        consume_fd(fd)
        if write:
            for task, result in fs.pop_completed_store_tasks().items():
                assert result.is_successful() and result.bytes_transferred() == batch * size
                del pending[task]
        else:
            for task in list(pending):
                result = fs.query_load_result(task)
                if result is not None:
                    assert all(result.test(i) for i in range(batch))
                    del pending[task]
    elapsed = perf_counter() - start
    after = io_bytes()
    return elapsed, after['read_bytes'] - before['read_bytes'], after['write_bytes'] - before['write_bytes']


def run(out, rounds, smoke):
    cases = [(k, c, 1) for k in (128, 512, 1536, 4096, 12288, 24576, 32768) for c in (1, 2, 4, 8)]
    cases += [(k, 1, 4) for k in (128, 512, 1536, 4096, 12288, 24576, 32768)]
    if smoke:
        cases = [(128, 2, 1), (128, 1, 4)]
    rng = random.Random(20261130)
    with out.open('x', buffering=1) as log:
        for rep in range(rounds + 1):
            rng.shuffle(cases)
            for kib, width, batch in cases:
                size = kib * 1024
                quantum = width * batch
                count = quantum * max(1, min(1024, (128 * MIB) // size) // quantum)
                data = random.Random(kib).randbytes(size)
                maps = [mmap.mmap(-1, size) for _ in range(quantum)]
                objects = [SimpleNamespace(byte_array=memoryview(m)) for m in maps]
                for m in maps:
                    m[:] = data
                keys = [ObjectKey(chunk_hash=i.to_bytes(8, 'big'), model_name='fs-bandwidth', kv_rank=0)
                        for i in range(count)]
                with tempfile.TemporaryDirectory(dir=ROOT, prefix='lmcache-fs-bw-') as directory:
                    fs = FSL2Adapter(FSL2AdapterConfig(directory, use_odirect=True))
                    try:
                        for write in (True, False):
                            if not write:
                                zeros = bytes(size)
                                for m in maps:
                                    m[:] = zeros
                            elapsed, read, written = transfer(fs, keys, objects, width, batch, write, size)
                            if not write:
                                assert read == count * size, (read, count * size)
                                assert all(m[:] == data for m in maps), 'round-trip payload mismatch'
                            print(json.dumps(dict(round=rep, chunk_KiB=kib, inflight_tasks=width,
                                                  objects_per_task=batch, direction='write' if write else 'read',
                                                  count=count, bytes=count * size, elapsed_s=elapsed,
                                                  GBps=count * size / elapsed / 1e9,
                                                  physical_read_bytes=read, process_write_bytes=written)), file=log)
                    finally:
                        fs.close()
                for obj, m in zip(objects, maps):
                    obj.byte_array.release()
                    m.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--rounds', type=int, default=3)
    args = parser.parse_args()
    suffix = 'smoke' if args.smoke else os.environ.get('SLURM_JOB_ID', str(os.getpid()))
    run(ROOT / f'lmcache-fs-bandwidth-{suffix}.jsonl', 0 if args.smoke else args.rounds, args.smoke)
