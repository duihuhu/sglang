"""Matched synchronous QD1 bandwidth sweep with aligned direct I/O."""
import json
import os
import random
import math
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


def disk_state(dev):
    return tuple(map(int, (Path('/sys/dev/block') / dev / 'stat').read_text().split()[:11]))


def main():
    job = os.environ['SLURM_JOB_ID']
    assert torch.cuda.device_count() == 1
    torch.cuda.init()
    raw = torch.empty(max(SIZES) * K + 4096, dtype=torch.uint8, pin_memory=True)
    aligned = raw[-raw.data_ptr() % 4096:]
    dev = torch.empty(max(SIZES) * K, dtype=torch.uint8, device='cuda')
    stream = torch.cuda.Stream()
    device = ROOT.stat().st_dev
    disk = f'{os.major(device)}:{os.minor(device)}'
    cases = [(kib, route) for kib in SIZES for route in ('host_gpu', 'ssd_only', 'ssd_host_gpu')]
    rng = random.Random(2488)
    with tempfile.NamedTemporaryFile(dir=ROOT) as tmp, (ROOT / f'single-depth-retest-{job}.jsonl').open('x', buffering=1) as out:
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
                for rep in range(8):
                    rng.shuffle(cases)
                    for kib, route in cases:
                        n = kib * K
                        host, gpu = aligned[:n], dev[:n]
                        view = [memoryview(host.numpy())]
                        count = min(TARGET // n, 8192)
                        host.fill_(23 if route == 'host_gpu' else 0)
                        stream.synchronize()
                        before = disk_bytes()
                        d0 = disk_state(disk)
                        start = prev = perf_counter()
                        times = []
                        for i in range(count):
                            if route != 'host_gpu':
                                assert os.preadv(fd, view, i * n) == n
                            if route != 'ssd_only':
                                gpu.copy_(host, non_blocking=True)
                                stream.synchronize()
                            now = perf_counter()
                            times.append(now - prev)
                            prev = now
                        elapsed = prev - start
                        d1 = disk_state(disk)
                        observed = disk_bytes() - before
                        assert observed == (0 if route == 'host_gpu' else count * n), (route, kib, observed)
                        if route != 'ssd_only':
                            assert int(gpu[0]) == (23 if route == 'host_gpu' else 37)
                        else:
                            assert int(host[0]) == 37
                        p95 = sorted(times)[math.ceil(.95 * count) - 1]
                        print(json.dumps(dict(route=route, chunk_KiB=kib, depth=1, round=rep,
                                              count=count, bytes=count*n, GBps=count*n/elapsed/1e9,
                                              elapsed_s=elapsed, median_us=median(times)*1e6,
                                              p95_us=p95*1e6, max_us=max(times)*1e6,
                                              physical_read_bytes=observed, device=disk,
                                              disk_read_bytes=(d1[2]-d0[2])*512,
                                              disk_write_bytes=(d1[6]-d0[6])*512,
                                              inflight_before=d0[8], inflight_after=d1[8])), file=out)
        finally:
            os.close(fd)


if __name__ == '__main__':
    main()
