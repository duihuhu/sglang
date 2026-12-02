"""Full-trace input-prefix capacity study and a reproducible pressure slice."""
import hashlib
import json
from collections import OrderedDict
from pathlib import Path

ROOT=Path(__file__).resolve().parent
BLOCK=512
BYTES=BLOCK*48*2*4*128*2


def load(dataset="conversation"):
    names,digest={
        "conversation":(("conversation.verified.jsonl","conversation.jsonl"),"5a371794b81d7fc7487ec8a02a2c631bcc7fbdf8"),
        "toolagent":(("toolagent.jsonl",),"b765599d1e0828b37f68d481563c385d3c11de54"),
    }[dataset]
    paths=[ROOT/"traces"/x for x in names]
    data=next(p for p in paths if p.exists()).read_bytes()
    assert hashlib.sha1(f"blob {len(data)}\0".encode()+data).hexdigest()==digest
    return [json.loads(line) for line in data.splitlines()]


def keys(r):
    # A partial final hash is never a complete reusable cache block.
    return r["hash_ids"][:(r["input_length"]-1)//BLOCK]


def simulate(rows,cap):
    gpu=OrderedDict(); backing=set()
    restores=spills=hits=exposed=0
    for r in rows:
        ks=keys(r); current=0
        for k in ks:
            if k in gpu: hits+=1
            elif k in backing: current+=1
            else: break
        exposed+=bool(current); restores+=current
        for k in ks:
            gpu[k]=True;gpu.move_to_end(k)
            if len(gpu)>cap:
                old,_=gpu.popitem(last=False)
                if old not in backing:spills+=1;backing.add(old)
    return dict(cap_blocks=cap,restore_blocks=restores,spill_blocks=spills,
                gpu_prefix_blocks=hits,requests_with_restore=exposed,requests=len(rows))


def select(rows):
    # Max pressure in non-overlapping 12-request windows, with the active arena bounded.
    candidates=[]
    for start in range(0,len(rows)-11,12):
        batch=rows[start:start+12]
        if max(r["input_length"] for r in batch)>16384:continue
        score=simulate(batch,8)["restore_blocks"]
        candidates.append((score,-start))
    _,neg=max(candidates)
    return -neg,rows[-neg:-neg+12]

def pressure_rows(rows):
    seen={}; best=None
    for i,r in enumerate(rows):
        if r["input_length"]>16384:continue
        ks=keys(r)
        for n,k in enumerate(ks,1):
            old=seen.get((n,k))
            if (old is not None and old<i-1 and i>1 and
                4096<rows[i-1]["input_length"]<=16384 and
                not set(keys(rows[i-1])[-8:]).intersection(ks) and
                keys(rows[old])[:n]==ks[:n]):
                pick=(n,-i,old)
                if best is None or pick>best:best=pick
            seen[n,k]=i
    if best is None:raise ValueError("No displaced long-prefix candidate")
    n,neg,old=best
    return [old,-neg-1,-neg]


if __name__=="__main__":
    for dataset in ("conversation","toolagent"):
        rows=load(dataset);start,sample=select(rows)
        x=dict(dataset=dataset,block_bytes=BYTES,trace_rows=len(rows),slice_start_zero_based=start,
               slice_stats=simulate(sample,8),all=[simulate(rows,int(g*2**30/BYTES))|dict(budget_GiB=g) for g in (1,4,16,32)])
        name="trace-capacity" if dataset=="conversation" else "toolagent-capacity"
        path=ROOT/f"results/{name}.json";path.parent.mkdir(exist_ok=True);path.write_text(json.dumps(x,indent=2))
        print(json.dumps(x))
