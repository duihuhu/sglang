"""Unpaced restore/spill transport ceiling, not an inference benchmark."""
import concurrent.futures as cf
import json
import mmap
import os
import statistics
import tempfile
import time
from pathlib import Path
import torch

ROOT=Path(__file__).resolve().parent
M=1<<20


def run():
    assert os.environ["SLURM_JOB_ID"] and torch.cuda.device_count()==1
    out=ROOT/"results"/("transport-"+os.environ["SLURM_JOB_ID"]+".jsonl")
    with tempfile.NamedTemporaryFile(dir=ROOT/"results") as f, out.open("x",buffering=1) as log:
        fd=os.open(f.name,os.O_RDWR|os.O_DIRECT)
        try:
            for size in (1,8,48,128):
                n=size*M
                for q in (1,2,4,8):
                    # Allocate the host and GPU tensors outside measured windows.
                    raw=[torch.empty(n+4096,dtype=torch.uint8,pin_memory=True) for _ in range(q)]
                    host=[a[(-a.data_ptr())%4096:][:n] for a in raw]
                    views=[memoryview(a.numpy()) for a in host]
                    dev=[torch.empty_like(a,device="cuda") for a in host]
                    streams=[torch.cuda.Stream() for _ in host]
                    for i,h in enumerate(host): h.fill_(17+i)
                    extent=2*1024*M
                    for off in range(0,extent,n):
                        assert os.pwritev(fd,[views[(off//n)%q]],off)==n
                    os.fsync(fd)
                    # 48 MiB does not evenly divide 2 GiB; offsets use whole chunks.
                    slots=(extent//n//q)*q
                    for route in ("host_gpu","ssd_host_gpu"):
                        def transfer(i,k,direction):
                            off=((k*q+i)%slots)*n
                            if direction=="read" and route=="ssd_host_gpu":
                                assert os.preadv(fd,[views[i]],off)==n
                            with torch.cuda.stream(streams[i]):
                                if direction=="read": dev[i].copy_(host[i],non_blocking=True)
                                else: host[i].copy_(dev[i],non_blocking=True)
                                streams[i].synchronize()
                            if direction=="write" and route=="ssd_host_gpu":
                                assert os.pwritev(fd,[views[i]],off)==n
                        with cf.ThreadPoolExecutor(q) as pool:
                            for direction in ("read","write"):
                                rates=[]
                                for rep in range(4):
                                    start=time.perf_counter();k=0
                                    while time.perf_counter()-start<.45 or k<2:
                                        fut=[pool.submit(transfer,i,k,direction) for i in range(q)]
                                        for x in fut:x.result()
                                        k+=1
                                    if direction=="write" and route=="ssd_host_gpu":os.fdatasync(fd)
                                    rates.append(k*q*n/(time.perf_counter()-start)/1e9)
                                assert all(int(a[0])==17+i and int(a[-1])==17+i for i,a in enumerate(dev))
                                row=dict(route=route,direction=direction,chunk_MiB=size,depth=q,
                                         GBps=statistics.median(rates[1:]),repeats=rates[1:])
                                print(json.dumps(row),file=log)
                    del views,dev,streams,host,raw
        finally:os.close(fd)


if __name__=="__main__":run()
