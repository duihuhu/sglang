"""Same two trace requests, unpaced SSD, synchronized TTFT and energy windows."""
import concurrent.futures as cf
import json
import os
import random
import re
import tempfile
import time
import sys
from pathlib import Path

import pynvml as nv
import torch
from trace_model import FS,SGLangCakeSession,create_runner,tokens
from trace_workload import ROOT,load,BLOCK,BYTES

N=31
GRID=(0,1,2,3,4,8,16,24,31)

def disk():
    return int(re.search(r"(?m)^read_bytes: (\d+)",Path("/proc/self/io").read_text())[1])

def zones():
    out={}
    for p in Path("/sys/class/powercap").glob("intel-rapl:*"):
        try:
            key=p.name+"_"+(p/"name").read_text().strip()
            f=p/"energy_uj"
            int(f.read_text());out[key]=(f,int((p/"max_energy_range_uj").read_text()))
        except OSError:pass
    return out

@torch.inference_mode()
def main():
    global N
    scale="--scale" in sys.argv
    N=63 if scale else 31
    assert os.environ["SLURM_JOB_ID"] and torch.cuda.device_count()==1
    nv.nvmlInit();h=nv.nvmlDeviceGetHandleByUUID(os.environ["CUDA_VISIBLE_DEVICES"])
    pids=lambda:{x.pid for x in nv.nvmlDeviceGetComputeRunningProcesses(h)}
    assert not pids(),"assigned GPU occupied"
    gpu=lambda:nv.nvmlDeviceGetTotalEnergyConsumption(h)/1000
    z=zones();rapl=lambda:{k:int(v[0].read_text()) for k,v in z.items()}
    runner,_=create_runner("/models/Qwen3-30B-A3B",33500 if scale else 17000,"triton",.9)
    s=SGLangCakeSession(runner,32768 if scale else 16384);owner=pids();buf=[b for pair in zip(s.keys,s.values) for b in pair]
    shape=(len(buf),BLOCK,*buf[0].shape[1:])
    stage=torch.empty(shape,dtype=buf[0].dtype,pin_memory=True)
    assert stage.data_ptr()%4096==0 and stage.nbytes==BYTES
    cases={};out=ROOT/"results"/f"ratio-energy-{os.environ['SLURM_JOB_ID']}.jsonl"
    clock=time.perf_counter
    def forward(a,b):
        for pos in range(a,b,BLOCK):s.compute(pos,min(pos+BLOCK,b))
    with tempfile.TemporaryDirectory(dir=ROOT/"results") as tmp,cf.ThreadPoolExecutor(1) as pool,out.open("x",buffering=1) as log:
        for ds,row in (("conversation",7343),("toolagent",1554)):
            r=load(ds)[row];ids=tokens(r,row)
            if scale:
                # Controlled length stress, preserving the original suffix and true causal KV.
                prefix=ids[:31*BLOCK]
                ids=prefix+prefix+prefix[:BLOCK]+ids[31*BLOCK:]
            s.reset(ids,True);forward(0,len(ids))
            gold=s.last_logits.detach().float().clone()
            path=Path(tmp)/ds;path.mkdir();fs=FS(path)
            keys=list(range(N)) if scale else r["hash_ids"][:N]
            for i,k in enumerate(keys):
                for j,d in enumerate(buf):stage[j].copy_(d[s.base+i*BLOCK:s.base+(i+1)*BLOCK],non_blocking=True)
                torch.cuda.synchronize();fs.move(k,stage,False)
            cases[ds]=(ids,keys,fs,gold)

        @torch.inference_mode()
        def restore(k,keys,fs):
            rd=cp=0.;start=clock()
            with torch.cuda.device(s.device),torch.cuda.stream(s.copy_stream):
                for i in range(k,N):
                    t=clock();fs.move(keys[i],stage,True);rd+=clock()-t;t=clock()
                    for j,d in enumerate(buf):
                        d[s.base+i*BLOCK:s.base+(i+1)*BLOCK].copy_(stage[j],non_blocking=True)
                    s.copy_stream.synchronize()
                    cp+=clock()-t
            return (rd,cp,start,clock())
        def once(ds,k,mode):
            ids,keys,fs,gold=cases[ds];t=clock()
            if mode=="parallel":
                task=pool.submit(restore,k,keys,fs)
                ct=clock();forward(0,k*BLOCK);ce=clock()
                rd,cp,rs,re=task.result()
            else:
                ct=clock();forward(0,k*BLOCK);ce=clock()
                rd,cp,rs,re=restore(k,keys,fs) if k<N else (0,0,ce,ce)
            suffix=clock()
            forward(N*BLOCK,len(ids))
            token=int(s.last_logits.argmax().item())
            end=clock()
            return end-t,token,[rd,cp,ce-ct,max(0,min(re,ce)-max(rs,ct)),end-suffix]
        grid=(0,2,4,6,8) if scale else GRID
        cells=[(ds,k,m) for ds in cases for k in grid for m in (
            ["load"] if k==0 else ["recompute"] if k==N else ["serial","parallel"])]
        for epoch in range(3):
            random.Random(2601+epoch).shuffle(cells)
            for ds,k,m in cells:
                ids,_,_,gold=cases[ds]
                s.reset(ids,True)
                _,token,_=once(ds,k,m)
                cos=float(torch.nn.functional.cosine_similarity(gold,s.last_logits.float()).item())
                assert token==gold.argmax().item() and cos>.999,(ds,k,m,cos)
                assert pids()==owner
                a=disk();ra=rapl();ga=gpu();t=clock();times=[];stages=[]
                while clock()-t<4.5:
                    dt,pred,st=once(ds,k,m);stages.append(st)
                    assert pred==token
                    times.append(dt)
                wall=clock()-t;gb=gpu();rb=rapl();b=disk()
                assert pids()==owner
                expected=len(times)*(N-k)*BYTES
                assert b-a==expected,(ds,k,m,b-a,expected)
                print(json.dumps(dict(ds=ds,k=k,mode=m,epoch=epoch,repeats=len(times),times_s=times,
                    window_s=wall,read_bytes=b-a,gpu_J=gb-ga,cos=cos,token=token,N=N,stages_s=stages,
                    gpu_uuid=os.environ["CUDA_VISIBLE_DEVICES"],shared_rapl_J={key:((rb[key]-v)%z[key][1])/1e6 for key,v in ra.items()})),file=log)
        for _,_,fs,_ in cases.values():fs.close()

if __name__=="__main__":main()
