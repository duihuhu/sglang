"""TP1 offline SGLang, real all-layer KV, LMCache 0.5.8 FS L2, native pinned H2D."""
import gc
import argparse
import json
import os
import random
import sys
import tempfile
import time
from collections import OrderedDict
from pathlib import Path
from types import SimpleNamespace
from trace_workload import ROOT,BLOCK,BYTES,load,select,keys,pressure_rows

sys.path.insert(0,str(ROOT.parent/"Cake-rebuild/cake_sglang"))
import torch
from cake_rebuild.sglang_adapter import create_runner,SGLangCakeSession


class FS:
    def __init__(self,path):
        from lmcache.v1.distributed.l2_adapters.fs_l2_adapter import FSL2Adapter,FSL2AdapterConfig
        from lmcache.v1.distributed.api import ObjectKey
        self.store=FSL2Adapter(FSL2AdapterConfig(str(path),use_odirect=True))
        self.key=lambda k:ObjectKey(chunk_hash=k.to_bytes(8,"big"),model_name="Qwen3-30B-A3B",kv_rank=0)
    def move(self,k,t,reading):
        obj=SimpleNamespace(byte_array=memoryview(t.view(torch.uint8).numpy()).cast("B"))
        key=[self.key(k)]
        if reading:
            task=self.store.submit_load_task(key,[obj])
            query=lambda:self.store.query_load_result(task)
        else:
            task=self.store.submit_store_task(key,[obj])
            query=lambda:self.store.pop_completed_store_tasks().get(task)
        deadline=time.monotonic()+60
        while (result:=query()) is None:
            if time.monotonic()>deadline:raise TimeoutError(task)
            time.sleep(.0002)
        if reading: assert result.test(0)
        else: assert result.is_successful() and result.bytes_transferred()==BYTES
    def close(self):self.store.close()
    def load_many(self,ks,ts):
        objs=[SimpleNamespace(byte_array=memoryview(t.view(torch.uint8).numpy()).cast("B")) for t in ts]
        task=self.store.submit_load_task([self.key(k) for k in ks],objs)
        deadline=time.monotonic()+60
        while (result:=self.store.query_load_result(task)) is None:
            if time.monotonic()>deadline:raise TimeoutError(task)
            time.sleep(.0002)
        assert all(result.test(i) for i in range(len(ts)))


def tokens(r,i):
    values=[]
    for k in r["hash_ids"]:
        rng=random.Random(k);values.extend(rng.choices(range(100,150000),k=BLOCK))
    assert len(values)>=r["input_length"]
    return values[:r["input_length"]]


@torch.inference_mode()
def main():
    assert os.environ["SLURM_JOB_ID"] and torch.cuda.device_count()==1
    import pynvml as nv
    nv.nvmlInit()
    handle=nv.nvmlDeviceGetHandleByUUID(os.environ["CUDA_VISIBLE_DEVICES"])
    if nv.nvmlDeviceGetComputeRunningProcesses(handle):
        raise RuntimeError("Assigned GPU already occupied; benchmark not started")
    parser=argparse.ArgumentParser()
    parser.add_argument("--trace",choices=("conversation","toolagent"),default="conversation")
    dataset=parser.parse_args().trace
    all_rows=load(dataset)
    start,rows=select(all_rows)
    # Real long prefix pair, with the immediately preceding request as displacement.
    row_ids=list(range(start,start+len(rows)))+([7066,7342,7343] if dataset=="conversation" else pressure_rows(all_rows))
    rows=[all_rows[i] for i in row_ids]
    runner,_=create_runner("/models/Qwen3-30B-A3B",17000,"triton",.9)
    s=SGLangCakeSession(runner,16384)
    buffers=[buf for pair in zip(s.keys,s.values) for buf in pair]
    shape=(len(buffers),BLOCK,*s.keys[0].shape[1:])
    dtype=s.keys[0].dtype
    assert BYTES==s.bytes_per_token*BLOCK
    def host():return torch.empty(shape,dtype=dtype,pin_memory=True)
    ids=[tokens(r,i) for i,r in enumerate(rows)]
    base={}
    out=ROOT/"results"/("trace-model-"+os.environ["SLURM_JOB_ID"]+".jsonl")
    with out.open("x",buffering=1) as f:
        for route in ("recompute","gpu_only","host","lmcache_fs","host_batch","lmcache_fs_batch"):
            ram={};backed=set();gpu=OrderedDict();stage=host()
            batched=route.endswith("_batch")
            slab=torch.empty((4,*shape),dtype=dtype,device="cuda") if batched else None
            stages=[host() for _ in range(4)] if route=="lmcache_fs_batch" else []
            with tempfile.TemporaryDirectory(dir=ROOT/"results") as td:
                fs=FS(td) if route.startswith("lmcache_fs") else None
                try:
                    epoch=time.perf_counter()
                    for i,r in enumerate(rows):
                        if i<12:
                            due=epoch+(r["timestamp"]-rows[0]["timestamp"])/1000
                            time.sleep(max(0,due-time.perf_counter()))
                        else:due=None
                        arrived=time.perf_counter()
                        ks=keys(r)
                        s.reset(ids[i],True)
                        torch.cuda.synchronize()
                        t=time.perf_counter();load_s=0;from_hbm=restored=0; lo=0
                        b=0
                        while b<len(ks):
                            k=ks[b]
                            if route=="recompute" or k not in gpu and k not in backed:break
                            l=time.perf_counter()
                            if batched and k not in gpu:
                                group=[]
                                for key in ks[b:b+4]:
                                    if key in gpu or key not in backed:break
                                    group.append(key)
                                n=len(group)
                                if fs:fs.load_many(group,stages[:n])
                                for a,key in enumerate(group):
                                    slab[a].copy_(stages[a] if fs else ram[key],non_blocking=True)
                                for j,d in enumerate(buffers):
                                    dest=d[s.base+lo:s.base+lo+n*BLOCK]
                                    dest.view(n,BLOCK,*d.shape[1:]).copy_(slab[:n,j])
                                torch.cuda.synchronize()
                                restored+=n;lo+=n*BLOCK;b+=n
                                load_s+=time.perf_counter()-l
                                continue
                            if k in gpu:packed=gpu[k];from_hbm+=1
                            else:
                                if fs:fs.move(k,stage,True);packed=stage
                                else:packed=ram[k]
                                restored+=1
                            for j,d in enumerate(buffers):
                                d[s.base+lo:s.base+lo+BLOCK].copy_(packed[j],non_blocking=True)
                            torch.cuda.synchronize()
                            if k not in gpu:load_s+=time.perf_counter()-l
                            lo+=BLOCK
                            b+=1
                        compute=time.perf_counter()
                        for pos in range(lo,len(ids[i]),512):s.compute(pos,min(len(ids[i]),pos+512))
                        token=int(s.last_logits.argmax().item())
                        end=time.perf_counter()
                        if route=="recompute":base[i]=s.last_logits.detach().float().cpu().clone()
                        cos=torch.nn.functional.cosine_similarity(base[i],s.last_logits.detach().float().cpu()).item()
                        assert int(base[i].argmax())==token and cos>.999,(i,route,cos)
                        write=time.perf_counter();spilled=0
                        if route!="recompute":
                            for b,k in enumerate(ks):
                                if k not in gpu:
                                    gpu[k]=torch.stack([v[s.base+b*BLOCK:s.base+(b+1)*BLOCK] for v in buffers])
                                gpu.move_to_end(k)
                                if len(gpu)>8:
                                    old,buf=gpu.popitem(last=False)
                                    if route!="gpu_only" and old not in backed:
                                        dest=stage if fs else host()
                                        dest.copy_(buf)
                                        if fs:fs.move(old,stage,False)
                                        else:ram[old]=dest
                                        backed.add(old);spilled+=1
                        torch.cuda.synchronize()
                        print(json.dumps(dict(dataset=dataset,route=route,row=row_ids[i],sample="contiguous" if i<12 else "pressure",
                            arrival_ms=r["timestamp"],queue_s=max(0,arrived-due) if due is not None else None,
                            arrival_to_first_s=end-due if due is not None else None,input=len(ids[i]),
                            cached_hbm=from_hbm,restored=restored,spilled=spilled,ttft_s=end-t,
                            lower_load_s=load_s,compute_s=end-compute,publish_s=time.perf_counter()-write,
                            cosine=cos,output=token)),file=f)
                finally:
                    if fs:fs.close()
            del gpu,ram,stage,slab,stages;gc.collect()


if __name__=="__main__":main()
