"""Rank-local real KV restores, one contiguous recompute forward, TP-wide joules."""
import concurrent.futures as cf
import json
import math
import os
import random
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace

ROOT=Path(__file__).resolve().parent
CASES={"conversation":[(10181,10054,7),(3105,3017,15),(7343,7066,31)],
       "toolagent":[(9071,8853,7),(9558,6361,15),(1554,None,31)]}
MODEL="/models/Qwen3-30B-A3B"
clock=time.perf_counter

def worker(tp,rank,port,out):
    import torch
    import pynvml as nv
    torch.cuda.set_device(rank)
    torch.set_num_threads(1)
    from trace_model import FS,create_runner,SGLangCakeSession,tokens
    from trace_workload import load,BLOCK,BYTES
    from ratio_energy import disk
    nv.nvmlInit()
    uuids=os.environ["CUDA_VISIBLE_DEVICES"].split(",")
    handles=[nv.nvmlDeviceGetHandleByUUID(u) for u in uuids]
    energy=lambda:[nv.nvmlDeviceGetTotalEnergyConsumption(h)/1000 for h in handles]
    runner,_=create_runner(MODEL,17000,"triton",.9,tp,rank,port)
    s=SGLangCakeSession(runner,16384,coordinated=True)
    dist=torch.distributed
    group=dist.new_group(backend="gloo") if tp>1 else None
    def sync():
        if group:dist.barrier(group)
    def gather(obj):
        if not group:return [obj]
        vals=[None]*tp;dist.all_gather_object(vals,obj,group=group);return vals
    buf=[b for pair in zip(s.keys,s.values) for b in pair]
    shape=(len(buf),BLOCK,*buf[0].shape[1:]);dt=buf[0].dtype
    stage=torch.empty(shape,dtype=dt,pin_memory=True)
    assert stage.data_ptr()%4096==0 and stage.nbytes*tp==BYTES*max(1,tp//4)
    done=set()
    if parent:=os.environ.get("MATRIX_RESUME"):
        audit=json.loads((out.parent/f"matrix-guard-{parent}.json").read_text())
        assert audit["no_foreign"] and audit["samples"]>1
        for line in (out.parent/f"matrix-{parent}/windows.jsonl").read_text().splitlines():
            w=json.loads(line);assert w["tp"]==tp and set(w["uuids"])==set(audit["uuids"])
            done.add((w["ds"],w["row"],w["epoch"],w["k"],w["route"]))
    cases=[(ds,j,prev,n) for ds,vs in CASES.items() for j,prev,n in vs]
    with torch.inference_mode(),cf.ThreadPoolExecutor(1) as pool:
        for ds,j,prev,n in cases:
            grid=sorted({round(n*f) for f in (0,.0625,.125,.25,.375,.5,.75,1)})
            if all((ds,j,e,k,path) in done for e in range(2) for k in grid for path in ("nvme","cpu")):continue
            rr=load(ds);r=rr[j];keys=r["hash_ids"][:n];ids=tokens(r,j)
            if prev is None:prev=next(i for i in range(j-1,-1,-1) if rr[i]["hash_ids"][:n]==keys and rr[i]["input_length"]>=n*BLOCK)
            assert rr[prev]["hash_ids"][:n]==keys and 0<len(ids)-n*BLOCK<=BLOCK
            s.reset(ids,True)
            for a in range(0,len(ids),BLOCK):s.compute(a,min(len(ids),a+BLOCK))
            gold=s.last_logits.float().clone();ref=int(gold.argmax().item())
            with tempfile.TemporaryDirectory(dir=out) as td:
                fs=FS(td);ram=[]
                try:
                    for idx,key in enumerate(keys):
                        page=torch.empty_like(stage,pin_memory=True)
                        for l,b in enumerate(buf):page[l].copy_(b[s.base+idx*BLOCK:s.base+(idx+1)*BLOCK],non_blocking=True)
                        torch.cuda.synchronize()
                        obj=SimpleNamespace(byte_array=memoryview(page.view(torch.uint8).numpy()).cast("B"))
                        tid=fs.store.submit_store_task([fs.key(key)],[obj]);deadline=clock()+90
                        while (res:=fs.store.pop_completed_store_tasks().get(tid)) is None:
                            if clock()>deadline:raise TimeoutError(tid)
                            time.sleep(.0002)
                        assert res.is_successful() and res.bytes_transferred()==stage.nbytes
                        ram.append(page)
                    @torch.inference_mode()
                    def reader(k,route):
                        with torch.cuda.device(rank),torch.cuda.stream(s.copy_stream):
                            t=clock()
                            for i in range(k,n):
                                page=ram[i] if route=="cpu" else stage
                                if route=="nvme":fs.move(keys[i],stage,True)
                                for l,b in enumerate(buf):b[s.base+i*BLOCK:s.base+(i+1)*BLOCK].copy_(page[l],non_blocking=True)
                                s.copy_stream.synchronize()
                            return clock()-t
                    def once(k,route):
                        t=clock();f=pool.submit(reader,k,route) if 0<k<n else None;a=clock()
                        if k:s.compute(0,k*BLOCK)
                        c=clock()-a
                        rd=f.result() if f else reader(0,route) if not k else 0.
                        s.compute(n*BLOCK,len(ids));tok=int(s.last_logits.argmax().item())
                        return clock()-t,c,rd,tok
                    grid=sorted({round(n*f) for f in (0,.0625,.125,.25,.375,.5,.75,1)})
                    oracles={}
                    for epoch in range(2):
                        pairs=[(k,route) for k in grid for route in ("cpu","nvme")]
                        random.Random(j+epoch).shuffle(pairs)
                        for k,route in pairs:
                            if (ds,j,epoch,k,route) in done:continue
                            if k not in oracles:
                                s.reset(ids,True)
                                if k:s.compute(0,k*BLOCK)
                                for i in range(k,n):
                                    for l,b in enumerate(buf):
                                        b[s.base+i*BLOCK:s.base+(i+1)*BLOCK].copy_(ram[i][l],non_blocking=True)
                                torch.cuda.synchronize()
                                s.compute(n*BLOCK,len(ids))
                                oracles[k]=s.last_logits.float().clone()
                            s.reset(ids,True);sync();est,_,_,tok=once(k,route)
                            cos=float(torch.nn.functional.cosine_similarity(gold,s.last_logits.float()).item())
                            oracle=oracles[k]
                            oracle_cos=float(torch.nn.functional.cosine_similarity(oracle,s.last_logits.float()).item())
                            assert tok==int(oracle.argmax().item()) and oracle_cos>.999,(ds,j,k,route,tok,ref,cos,oracle_cos)
                            est=max(gather(est))
                            count=max(2,math.ceil(3.5/est))
                            sync();d0=disk();e0=energy() if rank==0 else [];sync()
                            tm=[];cp=[];rd=[]
                            for rep in range(count):
                                t,c,d,pred=once(k,route);assert pred==tok
                                tm.append(t);cp.append(c);rd.append(d)
                            sync();e1=energy() if rank==0 else [];d1=disk()
                            expected=count*(n-k)*stage.nbytes if route=="nvme" else 0
                            assert d1-d0==expected,(rank,route,k,n,d1-d0,expected)
                            data=gather(dict(t=tm,c=cp,r=rd,b=d1-d0,cos=cos,tok=tok,ref=ref,oracle_cos=oracle_cos))
                            if rank==0:
                                assert len({z["tok"] for z in data})==1
                                rec=dict(ds=ds,row=j,prev=prev,n=n,input=len(ids),k=k,route=route,tp=tp,
                                    epoch=epoch,count=count,rank_block_bytes=stage.nbytes,uuids=uuids,
                                    gpu_J=[b-a for a,b in zip(e0,e1)],ranks=data)
                                with (out/"windows.jsonl").open("a") as f:print(json.dumps(rec),file=f)
                finally:fs.close()
                del ram
        sync()

def main():
    if "--resume" in sys.argv:
        idx=sys.argv.index("--resume");parent=sys.argv[idx+1];assert parent.isdigit()
        os.environ["MATRIX_RESUME"]=parent;del sys.argv[idx:idx+2]
    import pynvml as nv
    tp=int(sys.argv[1]);out=ROOT/"results"/f"matrix-{os.environ['SLURM_JOB_ID']}"
    if len(sys.argv)>2:
        worker(tp,int(sys.argv[2]),int(sys.argv[3]),out);return
    nv.nvmlInit();uuids=os.environ["CUDA_VISIBLE_DEVICES"].split(",")
    assert len(set(uuids))==tp and all(not nv.nvmlDeviceGetComputeRunningProcesses(nv.nvmlDeviceGetHandleByUUID(u)) for u in uuids)
    out.mkdir();procs=[]
    if parent:=os.environ.get("MATRIX_RESUME"):(out/"parent-job").write_text(parent)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1",0));port=sock.getsockname()[1]
    try:
        for rank in range(tp):
            procs.append(subprocess.Popen([sys.executable,__file__,str(tp),str(rank),str(port)]))
        while any(p.poll() is None for p in procs):
            if any(p.poll() not in (0,None) for p in procs):raise RuntimeError("TP rank failed")
            time.sleep(.5)
        assert all(p.returncode==0 for p in procs)
    finally:
        for p in procs:
            if p.poll() is None:p.terminate()
        for p in procs:p.wait()
if __name__=="__main__":main()
