"""One offline Slurm allocation, one TP model, resumable measurement windows.

Run with vendor/venv/bin/python. --out is a JSONL file (or a directory for
windows.jsonl). ratio denotes the recomputed fraction, not the restored one.
The raw NVMe tier uses anonymous O_DIRECT files on this project's NVMe mount;
one rank-local packed KV page is staged through pinned host memory per read.
"""
import argparse
import concurrent.futures as cf
import contextlib
import fcntl
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import random
import re
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parent
MODELS = {"q15": "/models/Qwen/Qwen1.5-MoE-A2.7B-Chat", "q3": "/models/Qwen3-30B-A3B"}
PAGE, SUFFIX = 128, 128
FRACTIONS = (0, 1, 2, 4, 8)  # denominator 8
LIMIT, RESERVE = 3 << 30, 24 << 30
clock = time.perf_counter


def require(ok, msg):
    if not ok:
        raise RuntimeError(msg)


def guard(tp, allowed_minors):
    env = os.environ
    require(env.get("SLURM_JOB_ID", "").isdigit(), "requires a Slurm job")
    uu = env.get("CUDA_VISIBLE_DEVICES", "").split(",")
    require(len(uu) == len(set(uu)) == tp and all(re.fullmatch(
        r"GPU-[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}", u) for u in uu),
        "CUDA_VISIBLE_DEVICES must contain exactly TP full physical UUIDs")
    allocated = env.get("SLURM_EXEC_GPU_UUIDS")
    if allocated is not None:
        require(set(allocated.split(",")) == set(uu), "Slurm UUID allocation mismatch")
    import pynvml as nv
    nv.nvmlInit()
    try:
        hs = [nv.nvmlDeviceGetHandleByUUID(u) for u in uu]
        minors = [nv.nvmlDeviceGetMinorNumber(h) for h in hs]
        require(len(set(minors)) == tp and set(minors) <= allowed_minors,
                f"allocation outside permitted GPU minors {sorted(allowed_minors)}: {minors}")
        # In restricted containers NVML indices can be renumbered; the kernel
        # device minor is also the physical numbering used by the site wrapper.
        ids = env.get("SLURM_JOB_GPUS")
        if ids is not None:
            physical = set()
            for seg in ids.split(","):
                if seg.startswith("GPU-"):
                    physical.add(nv.nvmlDeviceGetMinorNumber(nv.nvmlDeviceGetHandleByUUID(seg)))
                else:
                    require(re.fullmatch(r"[0-9]+(?:-[0-9]+)?", seg), "unknown Slurm GPU format")
                    ends = [int(v) for v in seg.split("-")]
                    physical.update(range(ends[0], ends[-1]+1))
            require(physical == set(minors), "physical Slurm allocation mismatch")
        else:
            require(allocated is not None, "missing Slurm allocation evidence")
        for h in hs:
            require(not nv.nvmlDeviceGetComputeRunningProcesses(h) and
                    not nv.nvmlDeviceGetGraphicsRunningProcesses(h), "assigned GPU occupied")
    finally:
        nv.nvmlShutdown()
    return uu, minors


def model(a, rank, port):
    # q15 return_batch.model initialization, with multi_sweep's TP rank/port.
    from sglang.srt.server_args import ServerArgs, PortArgs
    from sglang.srt.entrypoints.engine import _set_envs_and_config
    from sglang.srt.layers.moe import initialize_moe_config
    from sglang.srt.layers.quantization.fp8_utils import initialize_fp8_gemm_config
    from sglang.srt.layers.quantization.fp4_utils import initialize_fp4_gemm_config
    from sglang.benchmark.one_batch import load_model
    cap = a.batch * (a.history + SUFFIX)
    args = ServerArgs(model_path=MODELS[a.model], dtype="bfloat16", tp_size=a.tp,
        attention_backend="triton", disable_cuda_graph=True, disable_overlap_schedule=True,
        disable_radix_cache=True, page_size=1, mem_fraction_static=.9, max_total_tokens=cap+1024,
        max_running_requests=max(a.batch,2), chunked_prefill_size=512, max_prefill_tokens=cap,
        random_seed=101, log_level="warning")
    _set_envs_and_config(args)
    initialize_moe_config(args); initialize_fp8_gemm_config(args); initialize_fp4_gemm_config(args)
    ports = PortArgs.init_new(args); ports.nccl_port = port
    return load_model(args, ports, rank, rank)[0].torch_runner


def batched(runner, sessions):
    # Same multi-request ForwardBatch construction as q15-extended-v2/return_batch.py.
    import torch
    from sglang.srt.model_executor.forward_batch_info import ForwardBatch,ForwardMode,CaptureHiddenMode
    from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
    b = len(sessions)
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
    return forward


def config(a):
    return dict(schema="overnight1126-v1", model=a.model, tp=a.tp, batch=a.batch,
                history=a.history, suffix=SUFFIX, seed=a.seed, page=PAGE)


def k_for(h, eighth):
    return ((h//PAGE * eighth + 4)//8)*PAGE


def worker(a, rank, port, uu, minors, todo, td):
    import torch
    import pynvml as nv
    from trace_model import SGLangCakeSession
    from ratio_energy import disk
    torch.set_num_threads(1)
    torch.cuda.set_device(rank)
    nv.nvmlInit()
    handles = [nv.nvmlDeviceGetHandleByUUID(u) for u in uu]
    def energy():
        return [nv.nvmlDeviceGetTotalEnergyConsumption(h)/1000 for h in handles]
    with torch.inference_mode(), cf.ThreadPoolExecutor(1) as pool, contextlib.ExitStack() as stack:
        runner = model(a, rank, port)
        dist = torch.distributed
        group = dist.new_group(backend="gloo") if a.tp > 1 else None
        def gather(obj):
            if group is None: return [obj]
            got = [None]*a.tp
            dist.all_gather_object(got, obj, group=group)
            return got
        def barrier():
            if group is not None: dist.barrier(group=group)
        h, b = a.history, a.batch
        rng = random.Random(a.seed)
        sessions = [SGLangCakeSession(runner,h+SUFFIX,coordinated=True) for _ in range(b)]
        for s in sessions:
            stack.callback(s.close)
            s.reset(rng.choices(range(100,150000), k=h+SUFFIX), True)
        forward = batched(runner, sessions)
        step = max(1,2048//b)
        for lo in range(0,h,step): forward(lo,min(h,lo+step))
        gold = forward(h,h+SUFFIX).float().clone()
        buf = [v for pair in zip(sessions[0].keys,sessions[0].values) for v in pair]
        local_bytes = sessions[0].bytes_per_token*b*h
        total = sum(gather(local_bytes))
        require(total <= LIMIT and shutil.disk_usage(td).free >= RESERVE+total,
                f"NVMe snapshot {total} exceeds budget or leaves <24 GiB free")
        barrier()
        # Unlink immediately: even a killed rank cannot leave a large file.
        filename = Path(td)/f"rank-{rank}"
        fd = os.open(filename,os.O_RDWR|os.O_CREAT|os.O_EXCL|os.O_DIRECT,0o600)
        stack.callback(os.close,fd); filename.unlink()
        os.posix_fallocate(fd,0,local_bytes)
        shape = (len(buf),PAGE,*buf[0].shape[1:])
        def host():
            p = torch.empty(shape,dtype=buf[0].dtype,pin_memory=True)
            require(p.data_ptr()%4096 == 0 and p.nbytes%4096 == 0,'unaligned O_DIRECT page')
            return p
        stage = host()
        def view(t): return memoryview(t.view(torch.uint8).numpy()).cast('B')
        stage_view = view(stage)
        pages = []
        for s in sessions:
            for lo in range(0,h,PAGE):
                p = host(); base = s.base+lo
                for j,z in enumerate(buf): p[j].copy_(z[base:base+PAGE],non_blocking=True)
                torch.cuda.synchronize()
                offset = len(pages)*p.nbytes
                require(os.pwritev(fd,[view(p)],offset) == p.nbytes,'short direct write')
                pages.append((lo,base,offset,p))
        os.fsync(fd)
        require(shutil.disk_usage(td).free >= RESERVE,'disk reserve exhausted')
        stream = torch.cuda.Stream()
        @torch.inference_mode()
        def restore(selected,route):
            with torch.cuda.device(rank), torch.cuda.stream(stream):
                for _,base,offset,p in selected:
                    if route == 'nvme':
                        require(os.preadv(fd,[stage_view],offset)==stage.nbytes,'short direct read')
                        p = stage
                    for j,z in enumerate(buf): z[base:base+PAGE].copy_(p[j],non_blocking=True)
                    stream.synchronize()
        def poison():
            for s in sessions:
                for z in buf: z[s.base:s.base+h+SUFFIX].fill_(float('nan'))
            torch.cuda.synchronize()
        for eighth,route in todo:
            k = k_for(h,eighth)
            selected = [p for p in pages if p[0]>=k]
            poison()
            if k: forward(0,k)
            restore(selected,'cpu')
            oracle = forward(h,h+SUFFIX).float().clone()
            pred = oracle.argmax(-1).tolist()
            def once():
                t = clock()
                pending = pool.submit(restore,selected,route) if k and selected else None
                if k: forward(0,k)
                if pending: pending.result()
                elif selected: restore(selected,route)
                logits = forward(h,h+SUFFIX)
                return clock()-t, logits
            poison()
            _,obs = once()
            cos = torch.nn.functional.cosine_similarity
            similarity = float(cos(obs.float(),oracle,dim=-1).min())
            ref_cos = float(cos(obs.float(),gold,dim=-1).min())
            require(similarity>.999 and obs.argmax(-1).tolist()==pred, 'restore correctness failed')
            def loop(seconds):
                # Every rank performs exactly the same forwards; control-plane
                # time is included in wall/energy, separately from request TTFT.
                times=[]; start=clock()
                while True:
                    elapsed, logits = once(); times.append(elapsed)
                    require(logits.argmax(-1).tolist()==pred,'unstable prediction')
                    if min(gather(clock()-start)) >= seconds: break
                return times,clock()-start
            barrier(); _,warm = loop(2.)
            barrier(); d0=disk(); e0=energy() if rank==0 else None; t0=clock(); barrier()
            times,active = loop(10.)
            barrier(); wall=clock()-t0; e1=energy() if rank==0 else None; actual=disk()-d0
            expected=len(times)*len(selected)*stage.nbytes if route=='nvme' else 0
            require(actual==expected,f'rank {rank} read_bytes {actual} != {expected}')
            ranks=gather(dict(rank=rank,count=len(times),active_s=active,warmup_s=warm,
                ttft_s=times,ssd_bytes=actual,expected_ssd_bytes=expected,oracle_cos=similarity,
                reference_cos=ref_cos,reference_matches=sum(x==y for x,y in zip(pred,gold.argmax(-1).tolist())),pred=pred))
            if rank==0:
                joules=[b-a for a,b in zip(e0,e1)]
                require(all(math.isfinite(j) and j>0 for j in joules),'invalid NVML energy')
                require(all(r['count']==len(times) and r['pred']==pred for r in ranks),'TP mismatch')
                record=dict(**config(a), valid=True, model_path=MODELS[a.model],route=route,
                    target_ratio=eighth/8,k=k,ratio=k/h,count=len(times),wall_s=wall,
                    warmup_s=min(r['warmup_s'] for r in ranks),gpu_J=joules,J=sum(joules),
                    ssd_bytes=sum(r['ssd_bytes'] for r in ranks),ranks=ranks,uuids=uu,
                    physical_gpu_ids=minors,job_id=os.environ['SLURM_JOB_ID'])
                with a.out.open('a') as f:
                    print(json.dumps(record,allow_nan=False),file=f); f.flush(); os.fsync(f.fileno())
            barrier()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model',choices=MODELS,required=True)
    parser.add_argument('--tp',type=int,choices=(1,2,4),required=True)
    for name in ('batch','history','seed'): parser.add_argument('--'+name,type=int,required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--eighths', type=int, nargs='+', choices=range(9), default=FRACTIONS)
    parser.add_argument('--routes', nargs='+', choices=('cpu','nvme'), default=('cpu','nvme'))
    parser.add_argument('--allowed-minors', type=int, nargs='+', default=(2,3,4,5))
    a=parser.parse_args()
    allowed_minors=set(a.allowed_minors)
    require(a.batch>0 and a.history>0 and a.history%PAGE==0,'history must be a positive multiple of 128 and batch > 0')
    uu,minors=guard(a.tp, allowed_minors)   # No CUDA imports, contexts or mapping changes before guard.
    require(Path(sys.prefix).resolve()==(ROOT/'vendor/venv').resolve(),'use vendor/venv/bin/python')
    if a.out.is_dir() or not a.out.suffix: a.out=a.out/'windows.jsonl'
    a.out.parent.mkdir(parents=True,exist_ok=True)
    with a.out.open('a+') as output:
        fcntl.flock(output,fcntl.LOCK_EX|fcntl.LOCK_NB)
        output.seek(0); done=set()
        for line in output:
            w=json.loads(line)
            if (all(w.get(k)==v for k,v in config(a).items()) and w.get('valid') is True
                    and w['warmup_s']>=2 and w['wall_s']>=10 and set(w['physical_gpu_ids'])<=allowed_minors):
                done.add((w['target_ratio'],w['route']))
        todo=[(e,r) for e in dict.fromkeys(a.eighths) for r in dict.fromkeys(a.routes) if (e/8,r) not in done]
        if not todo: return
        random.Random(a.seed).shuffle(todo)
        # Use the project mount, never /tmp, tmpfs, or an arbitrary --out mount.
        dev=subprocess.check_output(['findmnt','-n','-o','MAJ:MIN','-T',str(ROOT)],text=True).strip()
        require(re.fullmatch(r'nvme\d+n\d+(?:p\d+)?',(Path('/sys/dev/block')/dev).resolve().name),
                f'cannot verify NVMe backing for {ROOT}: {dev}')
        require(shutil.disk_usage(ROOT).free>=RESERVE,'less than 24 GiB free')
        def stop(*_): raise KeyboardInterrupt
        signal.signal(signal.SIGTERM,stop)
        with tempfile.TemporaryDirectory(dir=ROOT,prefix='.overnight1126-') as td:
            with socket.socket() as sock:
                sock.bind(('127.0.0.1',0)); port=sock.getsockname()[1]
            ctx=mp.get_context('spawn'); procs=[]
            try:
                for rank in range(a.tp):
                    p=ctx.Process(target=worker,args=(a,rank,port,uu,minors,todo,td)); p.start(); procs.append(p)
                while any(p.is_alive() for p in procs):
                    require(all(p.exitcode in (None,0) for p in procs),'TP rank failed'); time.sleep(.2)
                require(all(p.exitcode==0 for p in procs),'TP rank failed')
            finally:
                for p in procs:
                    if p.is_alive(): p.terminate()
                for p in procs:
                    p.join(3)
                    if p.is_alive(): p.kill(); p.join()


if __name__=='__main__': main()
