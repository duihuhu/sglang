import json
import os
from pathlib import Path
import subprocess
import sys
import time
import pynvml as nv

def main():
    nv.nvmlInit()
    ids=set()
    for seg in os.environ["SLURM_JOB_GPUS"].split(","):
        a,*rest=seg.split("-");ids.update(range(int(a),int(rest[0] if rest else a)+1))
    hs=[h for h in (nv.nvmlDeviceGetHandleByIndex(i) for i in range(nv.nvmlDeviceGetCount())) if nv.nvmlDeviceGetMinorNumber(h) in ids]
    assert len(hs)==int(sys.argv[3])
    uu=[nv.nvmlDeviceGetUUID(h) for h in hs];uu=[x.decode() if isinstance(x,bytes) else x for x in uu]
    procs=lambda:[[x.pid for x in nv.nvmlDeviceGetComputeRunningProcesses(h)] for h in hs]
    assert not any(procs())
    valid=True;known=set();seen=set();samples=0
    p=subprocess.Popen(["/home/lt/slurm/run-exec.sh",*sys.argv[1:]])
    while p.poll() is None:
        for i,ls in enumerate(procs()):
            for pid in ls:
                if pid not in known:
                    try:args=Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\0")
                    except FileNotFoundError:continue
                    if os.fsencode(sys.argv[2]) in args:known.add(pid)
                    else:valid=False
                seen.add(i)
        samples+=1;time.sleep(.2)
    good=valid and len(seen)==len(hs) and p.returncode==0
    Path(f"results/matrix-guard-{os.environ['SLURM_JOB_ID']}.json").write_text(json.dumps(dict(valid=good,no_foreign=valid,uuids=uu,samples=samples,exit=p.returncode)))
    sys.exit(0 if good else 1)
if __name__=="__main__":main()
