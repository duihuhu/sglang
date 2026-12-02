"""Matched 8 GiB read-path sweep on one assigned GPU."""
import concurrent.futures as cf
import json
import os
import re
import statistics
import tempfile
import time
from pathlib import Path
import torch

ROOT=Path(__file__).resolve().parent
M=2**20


def disk_bytes():
    return int(re.search(r"(?m)^read_bytes: (\d+)",Path("/proc/self/io").read_text())[1])


def main():
    import pynvml as nv
    nv.nvmlInit()
    assert torch.cuda.device_count()==1 and os.environ["SLURM_JOB_ID"]
    gpu=nv.nvmlDeviceGetHandleByUUID(os.environ["CUDA_VISIBLE_DEVICES"])
    assert not nv.nvmlDeviceGetComputeRunningProcesses(gpu)
    out=ROOT/"results"/f"matched-reads-{os.environ['SLURM_JOB_ID']}.jsonl"
    with tempfile.NamedTemporaryFile(dir=ROOT/"results") as tmp,out.open("x",buffering=1) as log:
        fd=os.open(tmp.name,os.O_DIRECT|os.O_RDWR)
        try:
            total=8192*M
            for mb in (32,):
                n=mb*M
                raw=[torch.empty(n+4096,dtype=torch.uint8,pin_memory=True) for _ in range(32)]
                hosts=[x[-x.data_ptr()%4096:][:n] for x in raw]
                views=[memoryview(x.numpy()) for x in hosts]
                dev=[torch.empty(n,dtype=torch.uint8,device="cuda") for _ in hosts]
                streams=[torch.cuda.Stream() for _ in hosts]
                for i,h in enumerate(hosts):h.fill_(23+i)
                for idx in range(total//n):
                    assert os.pwritev(fd,[views[idx%32]],idx*n)==n
                os.fdatasync(fd)
                for d in dev: d.zero_()
                torch.cuda.synchronize()
                for q in (4,8,16,32):
                    for route in ("host_gpu","ssd_only","ssd_host_gpu"):
                        if route == "host_gpu":
                            # SSD reads may have overwritten these buffers.
                            for i, h in enumerate(hosts[:q]):
                                h.fill_(23+i)
                        def worker(lane,offset):
                            if route!="host_gpu":
                                assert os.preadv(fd,[views[lane]],offset)==n
                            if route!="ssd_only":
                                with torch.cuda.stream(streams[lane]):
                                    dev[lane].copy_(hosts[lane],non_blocking=True)
                                    streams[lane].synchronize()
                        rates=[];actual=[]
                        with cf.ThreadPoolExecutor(q) as pool:
                            for rep in range(4):
                                before=disk_bytes();t=time.perf_counter();b=0
                                while b<total:
                                    tasks=[pool.submit(worker,i,b+i*n) for i in range(q)]
                                    for task in tasks:task.result()
                                    b+=q*n
                                rates.append(b/(time.perf_counter()-t)/1e9)
                                actual.append(disk_bytes()-before)
                                assert actual[-1] == (0 if route=="host_gpu" else total), actual
                                if route!="ssd_only":
                                    for i in range(q):
                                        expected = i if route=="host_gpu" else (total//n-q+i)%32
                                        value = int(dev[i][0])
                                        assert value==23+expected, (route,q,rep,i,value,23+expected)
                        print(json.dumps(dict(route=route,chunk_MiB=mb,depth=q,extent_bytes=total,
                            GBps=statistics.median(rates[1:]),repeats=rates[1:],physical_read_bytes=actual)),file=log)
                del views,hosts,raw,dev,streams
        finally:os.close(fd)


if __name__=="__main__":main()
