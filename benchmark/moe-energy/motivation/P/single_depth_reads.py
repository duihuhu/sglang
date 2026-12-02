"""Matched synchronous QD1 bandwidth sweep with aligned direct I/O."""
import json
import os
from pathlib import Path
from statistics import median
import tempfile
from time import perf_counter

import torch

from matched_reads import disk_bytes

ROOT = Path(__file__).resolve().parent / 'results'
K = 1024
SIZES = (4, 16, 64, 128, 256, 512, 1024, 1536, 2048, 4096, 8192, 16384, 32768)
TARGET = 384 * K * K  # Divisible by all test sizes; disk footprint under 0.4 GiB.


def main():
    job = os.environ['SLURM_JOB_ID']
    assert torch.cuda.device_count() == 1
    torch.cuda.init()
    raw = torch.empty(max(SIZES) * K + 4096, dtype=torch.uint8, pin_memory=True)
    aligned = raw[-raw.data_ptr() % 4096:]
    dev = torch.empty(max(SIZES) * K, dtype=torch.uint8, device='cuda')
    stream = torch.cuda.Stream()
    with tempfile.NamedTemporaryFile(dir=ROOT) as tmp, (ROOT / f'single-depth-{job}.jsonl').open('x', buffering=1) as out:
        fd = os.open(tmp.name, os.O_DIRECT | os.O_RDWR)
        try:
            tile = aligned[:max(SIZES) * K]
            tile.fill_(37)
            tile_view = memoryview(tile.numpy())
            for offset in range(0, TARGET, len(tile_view)):
                assert os.pwritev(fd, [tile_view], offset) == len(tile_view)
            os.fdatasync(fd)
            with torch.cuda.stream(stream):
                dev.zero_()
                for kib in SIZES:
                    n = kib * K
                    host, gpu = aligned[:n], dev[:n]
                    view = [memoryview(host.numpy())]
                    # Match bytes and repetitions across paths at each size. Cap tiny-call counts.
                    count = min(TARGET // n, 8192)
                    for route in ('host_gpu', 'ssd_only', 'ssd_host_gpu'):
                        host.fill_(23 if route == 'host_gpu' else 0)
                        stream.synchronize()
                        rates, actual, seconds = [], [], []
                        for _ in range(4):
                            before = disk_bytes()
                            start = perf_counter()
                            for i in range(count):
                                if route != 'host_gpu':
                                    assert os.preadv(fd, view, i * n) == n
                                if route != 'ssd_only':
                                    gpu.copy_(host, non_blocking=True)
                                    stream.synchronize()
                            elapsed = perf_counter() - start
                            observed = disk_bytes() - before
                            assert observed == (0 if route == 'host_gpu' else count * n), (route, kib, observed)
                            if route != 'ssd_only':
                                assert int(gpu[0]) == (23 if route == 'host_gpu' else 37)
                            else:
                                assert int(host[0]) == 37
                            rates.append(count * n / elapsed / 1e9)
                            actual.append(observed)
                            seconds.append(elapsed)
                        print(json.dumps(dict(route=route, chunk_KiB=kib, depth=1, count=count,
                                              bytes=count*n, GBps=median(rates[1:]), repeats=rates[1:],
                                              seconds=seconds[1:], physical_read_bytes=actual)), file=out)
        finally:
            os.close(fd)


if __name__ == '__main__':
    main()
