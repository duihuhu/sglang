"""Slurm batch entry. Sample the allocated physical GPU outside the container."""
import json
import os
import subprocess
import sys
import time
from pathlib import Path
import pynvml as nv

def main():
    root=Path.cwd();jid=os.environ["SLURM_JOB_ID"]
    nv.nvmlInit()
    ordinal=int(os.environ["SLURM_JOB_GPUS"])
    # Slurm gres.conf maps its indices to /dev/nvidiaN (minor numbers).
    h=next(h for h in (nv.nvmlDeviceGetHandleByIndex(i) for i in range(nv.nvmlDeviceGetCount()))
           if nv.nvmlDeviceGetMinorNumber(h)==ordinal)
    uuid=nv.nvmlDeviceGetUUID(h)
    if isinstance(uuid,bytes):uuid=uuid.decode()
    r=root/"results"
    with (r/f"host-guard-{jid}.jsonl").open("x",buffering=1) as out:
        first=set(x.pid for x in nv.nvmlDeviceGetComputeRunningProcesses(h))
        print(json.dumps(dict(uuid=uuid,index=ordinal,initial=sorted(first))),file=out)
        assert not first
        cmd=["/home/lt/slurm/run-exec.sh",*sys.argv[1:]]
        proc=subprocess.Popen(cmd)
        owners=set();valid=True
        while proc.poll() is None:
            ps=set(x.pid for x in nv.nvmlDeviceGetComputeRunningProcesses(h))
            for pid in ps-owners:
                # Only classify; never record foreign command lines.
                try:args=Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\0")
                except OSError:args=[]
                if os.fsencode(sys.argv[2]) in args:owners.add(pid)
            foreign=ps-owners
            valid=valid and not foreign and len(owners)<=1
            print(json.dumps([time.time(),sorted(ps),sorted(foreign)]),file=out)
            time.sleep(.2)
        print(json.dumps(dict(exit=proc.returncode,valid=bool(valid and len(owners)==1),owners=sorted(owners))),file=out)
        if proc.returncode or not valid or len(owners)!=1:raise SystemExit(1)

if __name__=="__main__":main()
