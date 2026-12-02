"""Fixed Conversation #7343. Change only leading 2048-token prefill granularity."""
import concurrent.futures as cf
import json
import os
import random
import tempfile
import time

import pynvml as nv
import torch
from ratio_energy import disk
from trace_model import FS,SGLangCakeSession,create_runner,tokens
from trace_workload import BLOCK,BYTES,ROOT,load

clock=time.perf_counter

@torch.inference_mode()
def main():
    job=os.environ["SLURM_JOB_ID"]; uuid=os.environ["CUDA_VISIBLE_DEVICES"]
    nv.nvmlInit();h=nv.nvmlDeviceGetHandleByUUID(uuid)
    assert torch.cuda.device_count()==1 and not nv.nvmlDeviceGetComputeRunningProcesses(h)
    runner,_=create_runner("/models/Qwen3-30B-A3B",17000,"triton",.9)
    s=SGLangCakeSession(runner,16384)
    row=load("conversation")[7343];ids=tokens(row,7343);keys=row["hash_ids"][:31]
    assert len(ids)==15991 and len(keys)==31
    s.reset(ids,True)
    for lo in range(0,len(ids),BLOCK):
        s.compute(lo,min(lo+BLOCK,len(ids)))
        if lo+BLOCK==2048:gold_prefix=s.last_logits.float().clone()
    gold=s.last_logits.float().clone()
    bufs=[t for kv in zip(s.keys,s.values) for t in kv]
    stage=torch.empty((len(bufs),BLOCK,*bufs[0].shape[1:]),dtype=bufs[0].dtype,pin_memory=True)
    assert stage.data_ptr()%4096==0 and stage.nbytes==BYTES
    configs=[("pure",512),("pure",2048),("parallel",512),("parallel",2048),("load",0)]
    path=ROOT/"results"/f"chunk2048-{job}.jsonl"
    with tempfile.TemporaryDirectory(dir=ROOT/"results") as td,cf.ThreadPoolExecutor(1) as pool,path.open("x",buffering=1) as out:
        fs=FS(td)
        try:
            for i,key in enumerate(keys):
                for j,b in enumerate(bufs):stage[j].copy_(b[s.base+i*BLOCK:s.base+(i+1)*BLOCK],non_blocking=True)
                torch.cuda.synchronize();fs.move(key,stage,False)
            @torch.inference_mode()
            def read(start):
                t=clock();io=0
                with torch.cuda.device(s.device),torch.cuda.stream(s.copy_stream):
                    for i in range(start,31):
                        a=clock();fs.move(keys[i],stage,True);io+=clock()-a
                        for j,b in enumerate(bufs):
                            b[s.base+i*BLOCK:s.base+(i+1)*BLOCK].copy_(stage[j],non_blocking=True)
                        s.copy_stream.synchronize()
                return clock()-t,io
            def once(mode,step):
                start=clock();f=pool.submit(read,4) if mode=="parallel" else None
                a=clock()
                if step:
                    for lo in range(0,2048,step):s.compute(lo,lo+step)
                comp=clock()-a if step else 0.
                read_s,io=f.result() if f else read(0) if mode=="load" else (0.,0.)
                j=clock()
                if mode!="pure":s.compute(31*BLOCK,len(ids))
                token=int(s.last_logits.argmax().item())
                return dict(compute_s=comp,read_s=read_s,io_s=io,join_s=j-start,total_s=clock()-start,token=token)
            for epoch in range(5):
                order=configs.copy();random.Random(210+epoch).shuffle(order)
                for mode,step in order:
                    s.reset(ids,True);warm=once(mode,step)
                    target=gold_prefix if mode=="pure" else gold
                    cosine=torch.nn.functional.cosine_similarity(target,s.last_logits.float()).item()
                    assert warm["token"]==target.argmax().item() and cosine>.999,(mode,step,cosine)
                    before=disk();e=nv.nvmlDeviceGetTotalEnergyConsumption(h);t=clock();samples=[]
                    while clock()-t<4.5:
                        sample=once(mode,step);assert sample["token"]==warm["token"];samples.append(sample)
                    wall=clock()-t;joules=(nv.nvmlDeviceGetTotalEnergyConsumption(h)-e)/1000
                    nread=disk()-before
                    assert nread==len(samples)*{"pure":0,"parallel":27,"load":31}[mode]*BYTES
                    print(json.dumps(dict(epoch=epoch,mode=mode,step=step,samples=samples,cosine=cosine,
                        uuid=uuid,seconds=wall,read_bytes=nread,gpu_J=joules)),file=out)
        finally:fs.close()

if __name__=="__main__":main()
