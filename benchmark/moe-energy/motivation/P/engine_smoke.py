"""Two fresh SGLang engines, one private on-disk cache. Check actual L3 hit tokens."""
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import time

ROOT=Path(__file__).resolve().parent

def engine(path,mode):
    from sglang import Engine
    extra=dict(backend_name="lmcache_fs",module_path="hicache_lmcache_fs",
               class_name="LMCacheHiCacheFS",cache_dir=str(path),layout_id="qwen30-bf16-page128-v1")
    e=Engine(model_path="/models/Qwen3-30B-A3B",tp_size=1,page_size=128,enable_hierarchical_cache=True,
             hicache_size=2,hicache_io_backend="direct",hicache_mem_layout="page_first_direct",
             hicache_storage_backend="dynamic",hicache_storage_backend_extra_config=json.dumps(extra),
             hicache_write_policy="write_through",hicache_storage_prefetch_policy="wait_complete",
             attention_backend="triton",context_length=16384 if mode=="pressure" else 8192,
             max_total_tokens=17000 if mode=="pressure" else 8192,mem_fraction_static=.9,
             enable_cache_report=True,disable_cuda_graph=True,chunked_prefill_size=2048,
             log_level="warning")
    try:
        if mode=="pressure":
            from trace_workload import load
            rows=load("toolagent")[3690:3694]
            start=time.perf_counter();records=[]
            for i,r in enumerate(rows):
                ts=[]
                for k in r["hash_ids"]:ts.extend(random.Random(k).choices(range(100,150000),k=512))
                due=start+(r["timestamp"]-rows[0]["timestamp"])/1000
                time.sleep(max(0,due-time.perf_counter()))
                t=time.perf_counter()
                res=e.generate(input_ids=ts[:r["input_length"]],sampling_params=dict(max_new_tokens=1,temperature=0))
                meta=res["meta_info"]
                records.append(dict(row=i+3690,input=r["input_length"],elapsed_s=time.perf_counter()-t,
                    cached_tokens=meta.get("cached_tokens"),details=meta.get("cached_tokens_details")))
            return records
        prompt=random.Random(20261124).choices(range(1000,9000),k=4097)
        t=time.perf_counter()
        res=e.generate(input_ids=prompt,sampling_params=dict(temperature=0,max_new_tokens=1))
        meta=res["meta_info"]
        record=dict(mode=mode,elapsed_s=time.perf_counter()-t,cached_tokens=meta.get("cached_tokens"),
                    details=meta.get("cached_tokens_details"),text=res.get("text"),output_ids=res.get("output_ids"))
        if mode=="seed":
            deadline=time.monotonic()+30
            while sum(f.stat().st_size for f in path.rglob("*.data"))<4096*98304 and time.monotonic()<deadline:
                # Let the scheduler drain write-through acknowledgments.
                e.generate(input_ids=[101,102],sampling_params=dict(max_new_tokens=1,temperature=0))
                time.sleep(.2)
        return record
    finally:e.shutdown()

if __name__=="__main__":
    if sys.argv[1:]==["--pressure"]:
        import pynvml as nv
        nv.nvmlInit()
        assert os.environ["SLURM_JOB_ID"] and not nv.nvmlDeviceGetComputeRunningProcesses(nv.nvmlDeviceGetHandleByUUID(os.environ["CUDA_VISIBLE_DEVICES"]))
        with tempfile.TemporaryDirectory(dir=ROOT/"results") as temp:
            env=os.environ.copy();env["PYTHONPATH"]=str(ROOT)+os.pathsep+env.get("PYTHONPATH","")
            subprocess.run([sys.executable,__file__,"pressure",str(Path(temp)/"cache")],env=env,check=True)
            (ROOT/"results"/f"pressure-engine-{os.environ['SLURM_JOB_ID']}.json").write_bytes((Path(temp)/"pressure.json").read_bytes())
    elif len(sys.argv)>1:
        path=Path(sys.argv[2]);record=engine(path,sys.argv[1])
        (path.parent/(sys.argv[1]+".json")).write_text(json.dumps(record))
    else:
        import pynvml as nv
        nv.nvmlInit()
        assert os.environ["SLURM_JOB_ID"] and not nv.nvmlDeviceGetComputeRunningProcesses(nv.nvmlDeviceGetHandleByUUID(os.environ["CUDA_VISIBLE_DEVICES"]))
        with tempfile.TemporaryDirectory(dir=ROOT/"results") as temp:
            path=Path(temp)/"cache"
            env=os.environ.copy();env["PYTHONPATH"]=str(ROOT)+os.pathsep+env.get("PYTHONPATH","")
            records=[]
            for name in ("seed","restore"):
                subprocess.run([sys.executable,__file__,name,str(path)],env=env,check=True)
                records.append(json.loads((path.parent/(name+".json")).read_text()))
            out=ROOT/"results"/f"engine-{os.environ['SLURM_JOB_ID']}.json"
            out.write_text(json.dumps(records,indent=2))
            assert records[0]["cached_tokens"]==0 and records[1]["details"]["storage"]>=4096
            assert records[0]["output_ids"]==records[1]["output_ids"] and records[0]["text"]==records[1]["text"]
