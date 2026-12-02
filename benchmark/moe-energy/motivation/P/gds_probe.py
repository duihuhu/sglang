"""Fail closed if gdscheck cannot substantiate a direct path; never credit a CPU bounce."""
import json
import os
import re
import statistics
import subprocess
import tempfile
import time
from pathlib import Path

ROOT=Path(__file__).resolve().parent
if __name__=="__main__":
    report=subprocess.check_output(["/usr/local/cuda/gds/tools/gdscheck","-p"],text=True)
    direct=bool(re.search(r"(?im)^\s*NVMe(?: P2PDMA)?\s*:\s*Supported\b",report))
    compat_off=bool(re.search(r"(?im)^\s*properties.use_compat_mode\s*:\s*false\b",report))
    if not direct or not compat_off:
        print(json.dumps(dict(status="skipped",nvme_supported=direct,compat_disabled=compat_off)))
    else:
        import torch
        from torch.cuda import gds
        assert os.environ["SLURM_JOB_ID"] and torch.cuda.device_count()==1
        with tempfile.TemporaryDirectory(dir=ROOT/"results") as temp:
            f=gds.GdsFile(os.path.join(temp,"kv"),os.O_CREAT|os.O_RDWR)
            a=torch.arange(128*2**20,device="cuda",dtype=torch.uint8)
            b=torch.empty_like(a)
            for x in (a,b):gds.gds_register_buffer(x.untyped_storage())
            try:
                torch.cuda.synchronize()
                for i in range(64):f.save_storage(a.untyped_storage(),i*a.numel())
                os.fsync(f.fd)
                rates=[]
                for _ in range(4):
                    t=time.perf_counter()
                    for i in range(64):f.load_storage(b.untyped_storage(),i*a.numel())
                    torch.cuda.synchronize();rates.append(64*a.numel()/(time.perf_counter()-t)/1e9)
                assert torch.equal(a,b)
                print(json.dumps(dict(status="measured",GBps=statistics.median(rates[1:]),repeats=rates[1:])))
            finally:
                for x in (a,b):gds.gds_deregister_buffer(x.untyped_storage())
