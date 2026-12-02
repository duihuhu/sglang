"""Fixed total tokens, simultaneous independent returning sessions, TP1."""
import concurrent.futures as cf
import json
import math
import os
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace

root=Path(__file__).resolve().parent
sys.path.insert(0,str(root.parent))
MODEL="/models/Qwen/Qwen1.5-MoE-A2.7B-Chat"
clock=time.perf_counter

def model(cap,b):
    from sglang.srt.server_args import ServerArgs,PortArgs
    from sglang.srt.entrypoints.engine import _set_envs_and_config
    from sglang.srt.layers.moe import initialize_moe_config
    from sglang.srt.layers.quantization.fp8_utils import initialize_fp8_gemm_config
    from sglang.srt.layers.quantization.fp4_utils import initialize_fp4_gemm_config
    from sglang.benchmark.one_batch import load_model
    args=ServerArgs(model_path=MODEL,dtype="bfloat16",tp_size=1,
        attention_backend="triton",disable_cuda_graph=True,disable_overlap_schedule=True,
        disable_radix_cache=True,page_size=1,mem_fraction_static=.9,max_total_tokens=cap+1024,
        max_running_requests=max(b,2),chunked_prefill_size=512,max_prefill_tokens=cap,
        random_seed=101,log_level="warning")
    _set_envs_and_config(args)
    initialize_moe_config(args);initialize_fp8_gemm_config(args);initialize_fp4_gemm_config(args)
    return load_model(args,PortArgs.init_new(args),0,0)[0].torch_runner

def run(b,total,seed):
    import torch
    import pynvml as nv
    from trace_model import FS,SGLangCakeSession
    from ratio_energy import disk
    from sglang.srt.model_executor.forward_batch_info import ForwardBatch,ForwardMode,CaptureHiddenMode
    from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
    torch.set_num_threads(1);nv.nvmlInit()
    gpu=nv.nvmlDeviceGetHandleByUUID(os.environ["CUDA_VISIBLE_DEVICES"])
    energy=lambda:nv.nvmlDeviceGetTotalEnergyConsumption(gpu)/1000
    h=total//b;new=1024//b;p=256;assert h*b==total and h%p==0
    out=root/"results"/("return-batch-"+os.environ["SLURM_JOB_ID"]);out.mkdir(exist_ok=True)
    with torch.inference_mode(),tempfile.TemporaryDirectory(dir=out) as td,cf.ThreadPoolExecutor(1) as workers:
        runner=model(total+1024,b);sessions=[SGLangCakeSession(runner,h+new) for _ in range(b)]
        assert sessions[0].bytes_per_token==192*1024
        rng=random.Random(seed);hist=rng.choices(range(100,150000),k=total);suffix=rng.choices(range(100,150000),k=1024)
        for i,s in enumerate(sessions):s.reset(hist[i*h:(i+1)*h]+suffix[i*new:(i+1)*new],True)
        req=torch.cat([s.req_tensor for s in sessions])
        templates={}
        def forward(lo,hi):
            if (lo,hi) not in templates:
                n=hi-lo;lens=torch.tensor([hi]*b,dtype=torch.int64)
                templates[lo,hi]=ForwardBatch(forward_mode=ForwardMode.EXTEND,batch_size=b,
                    input_ids=torch.cat([s.tokens[lo:hi] for s in sessions]),req_pool_indices=req,
                    seq_lens=lens.to("cuda",dtype=torch.int32),seq_lens_cpu=lens,
                    out_cache_loc=torch.cat([s.slots[lo:hi] for s in sessions]),seq_lens_sum=b*hi,
                    positions=torch.cat([s.indices[lo:hi] for s in sessions]),extend_num_tokens=n*b,
                    extend_seq_lens=torch.full((b,),n,device="cuda",dtype=torch.int32),
                    extend_prefix_lens=torch.full((b,),lo,device="cuda",dtype=torch.int32),
                    extend_start_loc=torch.arange(b,device="cuda",dtype=torch.int32)*n,
                    extend_prefix_lens_cpu=[lo]*b,extend_seq_lens_cpu=[n]*b,
                    extend_logprob_start_lens_cpu=[0]*b,capture_hidden_mode=CaptureHiddenMode.NULL,
                    spec_algorithm=SpeculativeAlgorithm.NONE,num_token_non_padded_cpu=n*b,is_extend_in_batch=True)
            logits=runner.forward(templates[lo,hi]).logits_output.next_token_logits
            torch.cuda.current_stream().synchronize()
            assert logits.shape[0]==b
            return logits
        # Bound history-generation scratch independently of the timed single forward.
        step=max(1,2048//b)
        for lo in range(0,h,step):forward(lo,min(h,lo+step))
        reference=forward(h,h+new).float().clone()
        buf=[z for pair in zip(sessions[0].keys,sessions[0].values) for z in pair]
        shape=(len(buf),p,*buf[0].shape[1:]);host=lambda:torch.empty(shape,dtype=buf[0].dtype,pin_memory=True)
        stage=host();stream=torch.cuda.Stream();fs=FS(td);pages=[]
        from lmcache.v1.distributed.api import ObjectKey
        fs.key=lambda k:ObjectKey(chunk_hash=k.to_bytes(8,"big"),model_name=MODEL.split("/")[-1],kv_rank=0)
        for i,s in enumerate(sessions):
            for lo in range(0,h,p):
                ram=host();base=s.base+lo
                for l,z in enumerate(buf):ram[l].copy_(z[base:base+p],non_blocking=True)
                torch.cuda.synchronize();key=len(pages)+1
                obj=SimpleNamespace(byte_array=memoryview(ram.view(torch.uint8).numpy()).cast("B"))
                tid=fs.store.submit_store_task([fs.key(key)],[obj]);deadline=clock()+90
                while (res:=fs.store.pop_completed_store_tasks().get(tid)) is None:
                    if clock()>deadline:raise TimeoutError(tid)
                    time.sleep(.0002)
                assert res.is_successful() and res.bytes_transferred()==ram.nbytes
                pages.append((lo,base,key,ram,None))
        @torch.inference_mode()
        def read(selected,route):
            with torch.cuda.device(0),torch.cuda.stream(stream):
                for _,base,key,ram,pref in selected:
                    page=ram if route=="cpu" else pref if route=="prefetch" else stage
                    if route=="cold":fs.move(key,stage,True)
                    for l,z in enumerate(buf):z[base:base+p].copy_(page[l],non_blocking=True)
                    stream.synchronize()
        def once(k,path):
            selected=[z for z in pages if z[0]>=k];t0=clock()
            arrived=clock()
            if path=="cold_serial":
                forward(0,k);read(selected,"cold")
            elif k and selected:
                f=workers.submit(read,selected,path);forward(0,k);f.result()
            elif k:forward(0,k)
            else:read(selected,path)
            logits=forward(h,h+new);pred=logits.argmax(-1).tolist()
            end=clock()
            return end-arrived,arrived-t0,pred,logits
        grid=[h*i//8 for i in range(9)]
        assert all(k%p==0 for k in grid)
        oracles={}
        for k in grid:
            if k:forward(0,k)
            read([z for z in pages if z[0]>=k],"cpu")
            oracles[k]=forward(h,h+new).float().clone()
        for epoch in range(2):
            cells=[(k,route) for k in grid for route in ("cpu","cold")]+[(h//2,"cold_serial")]
            random.Random(892+seed+b+epoch).shuffle(cells)
            for k,route in cells:
                for s in sessions:
                    for z in buf:z[s.base:s.base+h+new].fill_(float("nan"))
                torch.cuda.synchronize()
                tt,pre,pred,observed=once(k,route)
                cos=float(torch.nn.functional.cosine_similarity(observed.float(),oracles[k],dim=-1).min())
                assert pred==oracles[k].argmax(-1).tolist() and cos>.999,(k,route,cos)
                ref_cos=float(torch.nn.functional.cosine_similarity(observed.float(),reference,dim=-1).min())
                count=max(2,math.ceil(3/(tt+pre)))
                d0=disk();e0=energy();times=[];pres=[]
                for _ in range(count):
                    tt,pre,p2,_=once(k,route);assert p2==pred
                    times.append(tt);pres.append(pre)
                joules=energy()-e0;physical=disk()-d0
                expected=0 if route=="cpu" else count*b*(h-k)//p*stage.nbytes
                assert physical==expected,(physical,expected,route)
                with (out/"windows.jsonl").open("a") as f:
                    print(json.dumps(dict(model=MODEL,seed=seed,kv_bytes_per_token=sessions[0].bytes_per_token,batch=b,history=total,new=1024,k=k,ratio=k/h,route=route,epoch=epoch,count=count,
                        ttft=times,prefetch=pres,J=joules,ssd_bytes=physical,cos=cos,ref_cos=ref_cos,
                        ref_matches=sum(a==v for a,v in zip(pred,reference.argmax(-1).tolist())))),file=f)
        fs.close()

if __name__=="__main__":
    if len(sys.argv)==5:run(*map(int,sys.argv[2:]))
    else:
        seed=int(sys.argv[2])
        for total in (16384,8192,32768):
            subprocess.run([sys.executable,__file__,"cell","4",str(total),str(seed)],check=True)
