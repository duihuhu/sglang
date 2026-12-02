"""Two-turn session working-set sweep. New and old models share tier byte budgets."""
import json
import os
import random
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT=Path(__file__).resolve().parent
MODELS={"q15":("/models/Qwen/Qwen1.5-MoE-A2.7B-Chat",192*1024),
        "q3":("/models/Qwen3-30B-A3B",96*1024)}

def run(name,gib,count,order):
    from sglang import Engine
    path,bpt=MODELS[name]
    assert shutil.disk_usage(ROOT).free > 24*2**30
    with tempfile.TemporaryDirectory(dir=ROOT/"results") as td:
        cfg=dict(backend_name="lmcache_fs",module_path="hicache_lmcache_fs",
                 class_name="LMCacheHiCacheFS",cache_dir=td,layout_id=f"{name}-bf16-128")
        eng=Engine(model_path=path,dtype="bfloat16",tp_size=1,page_size=128,
                   enable_hierarchical_cache=True,hicache_size=8,hicache_io_backend="direct",
                   hicache_mem_layout="page_first_direct",hicache_storage_backend="dynamic",
                   hicache_storage_backend_extra_config=json.dumps(cfg),hicache_write_policy="write_through",
                   hicache_storage_prefetch_policy="wait_complete",attention_backend="triton",
                   context_length=8192,max_total_tokens=gib*2**30//bpt,mem_fraction_static=.9,
                   enable_cache_report=True,disable_cuda_graph=True,chunked_prefill_size=2048,log_level="warning")
        try:
            opts=dict(max_new_tokens=1,temperature=0)
            sessions=[random.Random(7100+i).choices(range(100,150000),k=4096) for i in range(count)]
            for ids in sessions:
                eng.generate(input_ids=ids,sampling_params=opts)
            out=ROOT/"results"/f"capacity-{os.environ['SLURM_JOB_ID']}.jsonl"
            indices=list(range(count))
            if order=="shuffle":random.Random(7701).shuffle(indices)
            for rank,i in enumerate(indices):
                ids=sessions[i]
                t=time.perf_counter()
                meta=eng.generate(input_ids=ids+[101+i],sampling_params=opts)["meta_info"]
                rec=dict(model=name,gpu_budget_gib=gib,host_budget_gib=8,sessions=count,session=i,rank=rank,order=order,
                         seconds=time.perf_counter()-t,cached=meta.get("cached_tokens"),
                         tiers=meta.get("cached_tokens_details"))
                with out.open("a") as f:print(json.dumps(rec),file=f)
        finally:eng.shutdown()

if __name__=="__main__":
    if len(sys.argv)==5:
        run(sys.argv[1],int(sys.argv[2]),int(sys.argv[3]),sys.argv[4])
    else:
        env=dict(os.environ,PYTHONPATH=str(ROOT.parent)+os.pathsep+os.environ.get("PYTHONPATH",""))
        for n in (12,14,10,18,20):
            for order in ("fifo","shuffle"):
                subprocess.run([sys.executable,__file__,"q15","3",str(n),order],env=env,check=True)
