"""Synchronous two-slot teacher-forced replay; import does not touch GPU."""
import argparse
import hashlib
import importlib
import itertools
import json
import math
import os
import statistics
import time
from pathlib import Path

POLICIES = ('resident', 'evict_restore', 'evict_dynamic')
RIDS = ('A', 'B', 'D')


def sha(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def check(ok, msg):
    if not ok:
        raise RuntimeError(msg)


class Virtual:
    def __init__(self): self.t = self.j = 0.
    def now(self): return self.t
    def energy(self): return self.j
    def sleep(self, dt): self.advance(dt, 10.)
    def advance(self, dt, watts):
        self.t += dt
        self.j += dt * watts


class Synthetic:
    """Read/write actual Python lists so erroneous restores change predictions."""
    def __init__(self, history, output, seed, clock):
        self.seed, self.clock, self.live, self.host = seed, clock, {}, {}

    def attach(self, r):
        check(r not in self.live and len(self.live) < 2, 'slot collision')
        self.live[r] = []

    def release(self, r): del self.live[r]

    def prefill(self, r, lo, hi):
        check(len(self.live[r]) == lo < hi, 'prefill hole')
        self.live[r].extend((self.seed + ord(r) + i) % 997 for i in range(lo, hi))
        self.clock.advance(.00008*(hi-lo) + .00000009*(hi-lo)**2, 90.)

    def decode(self, r, pos):
        self.prefill(r, pos, pos+1)
        self.clock.advance(.011, 55.)
        return sum(self.live[r]) % 997

    def offload(self, r, n):
        check(n == len(self.live[r]), 'wrong extent')
        self.host[r] = self.live[r][:n]
        self.clock.advance(.00015*n, 60.)

    def restore(self, r, lo, hi):
        check(len(self.live[r]) == lo < hi <= len(self.host[r]), 'restore hole')
        self.live[r].extend(self.host[r][lo:hi])
        self.clock.advance(.00016*(hi-lo), 70.)


class Hardware:
    now = staticmethod(time.perf_counter)
    sleep = staticmethod(time.sleep)

    def __init__(self, uuid):
        import pynvml as nv
        nv.nvmlInit()
        self.nv, self.handle = nv, nv.nvmlDeviceGetHandleByUUID(uuid)

    def energy(self): return self.nv.nvmlDeviceGetTotalEnergyConsumption(self.handle)/1000.


def trace(n, output, pressure, gap, seed):
    return dict(version=1, seed=seed, input='backend seeded fixed teacher-forced stream by rid and position',
                history=n, output=output, prompts=dict(A=n, B=n, D=min(n,32)),
                B_turn_ends=[n//2,n], lengths=dict(A=output,B=output,D=pressure),
                arrival_ms=dict(A=0,B=gap,D=0), initial=['A:ready','B:tool_wait'],
                eviction_trigger='D arrival at t=0 before first dispatch')


def oracle(b, tr):
    out = {}
    for r in RIDS:
        n = tr['prompts'][r]; b.attach(r)
        if r=='B': b.prefill(r,0,n//2); b.prefill(r,n//2,n)
        else: b.prefill(r,0,n)
        out[r] = [int(b.decode(r,n+i)) for i in range(tr['lengths'][r])]
        b.release(r)
    return out


def repair(b,n,k):
    if k: b.prefill('B',0,k)
    if k<n: b.restore('B',k,n)


def calibrate(b,c,n):
    b.attach('B'); b.prefill('B',0,n); b.offload('B',n); b.release('B')
    profiles=[]
    for k in sorted({0,n//2,n}):
        b.attach('B'); repair(b,n,k); b.release('B')
        batches=[]
        for _ in range(3):
            e=c.energy(); t=c.now(); count=0
            while c.now()-t<.25 or count<2:
                b.attach('B'); repair(b,n,k); b.release('B'); count+=1
            dt=c.now()-t; j=c.energy()-e
            check(j>0,'invalid calibration energy')
            batches.append(dict(ms=dt*1000/count,J=j/count,count=count))
        profiles.append(dict(k=k,ms=statistics.median(x['ms'] for x in batches),
                             J=statistics.median(x['J'] for x in batches),batches=batches))
    return profiles


def replay(b,c,tr,policy,profiles,ttft,itl,ref):
    n,prompt,length,arr = (tr[k] for k in ('history','prompts','lengths','arrival_ms'))
    live=set()
    def attach(r): b.attach(r); live.add(r)
    def release(r): b.release(r); live.remove(r)
    for r in ('A','B'):
        attach(r)
        if r=='B': b.prefill(r,0,n//2); b.prefill(r,n//2,n)
        else: b.prefill(r,0,n)
    pred={r:[] for r in RIDS}; times={r:[] for r in RIDS}; start={'A':0.}
    eviction=gate=last=None; ops=[]; max_decode=0.
    e0=c.energy(); t0=c.now()
    def ms(): return (c.now()-t0)*1000
    if policy!='resident' and len(live)==2:
        eviction=dict(rid='B',lo=0,hi=n,event='D@0',dispatch=0)
        t=ms(); b.offload('B',n); release('B'); ops.append(['D2H',t,ms(),n])
    while any(len(pred[r])<length[r] for r in RIDS):
        for r in ('D','B'):
            if r in start or ms()<arr[r] or (r not in live and len(live)==2): continue
            start[r]=ms()
            if r not in live:
                attach(r)
                if r=='D':
                    t=ms(); b.prefill(r,0,prompt[r]); ops.append(['D_prompt',t,ms(),prompt[r]])
                else:
                    rem=[ttft-(ms()-arr[r])]
                    for peer in live-{'B'}:
                        rem.append(itl-(ms()-times[peer][-1]) if times[peer] else ttft-(ms()-arr[peer]))
                    slack=min(rem)-(max_decode or itl)*len(live)
                    feasible=[p for p in profiles if p['ms']<=slack]
                    chosen=(min(feasible,key=lambda p:(p['J'],p['k'])) if feasible else
                            min(profiles,key=lambda p:(p['ms'],p['k'])))
                    k=chosen['k'] if policy=='evict_dynamic' else 0
                    gate=dict(slack_ms=slack,feasible=[p['k'] for p in feasible],prefix=k,
                              reason=('fixed_restore' if policy=='evict_restore' else
                                      'lowest_estimated_J' if feasible else 'fastest_fallback'))
                    if k:
                        t=ms(); b.prefill('B',0,k); ops.append(['recompute',t,ms(),k])
                    if k<n:
                        t=ms(); b.restore('B',k,n); ops.append(['H2D',t,ms(),n-k])
        ready=[r for r in RIDS if r in live and r in start]
        if not ready:
            check('B' not in start,'scheduler deadlock'); c.sleep(max(.000001,(arr['B']-ms())/1000)); continue
        order=RIDS if last is None else RIDS[RIDS.index(last)+1:]+RIDS[:RIDS.index(last)+1]
        r=next(r for r in order if r in ready); last=r
        pos=prompt[r]+len(pred[r]); t=ms(); tok=b.decode(r,pos); done=ms()
        times[r].append(done); pred[r].append(int(tok)); ops.append(['decode',t,done,r,pos]); max_decode=max(max_decode,done-t)
        if len(pred[r])==length[r]: release(r)
    end=ms(); e1=c.energy(); j=e1-e0
    first={r:times[r][0]-arr[r] for r in RIDS}
    gaps={r:[y-x for x,y in zip(times[r],times[r][1:])] for r in RIDS}
    work={r:[o[4] for o in ops if o[0]=='decode' and o[3]==r] for r in RIDS}
    return dict(policy=policy,trace_hash=sha(tr),eviction=eviction,gate=gate,ops=ops,
                admission_ms=start,token_ms=times,pred=pred,oracle_exact=pred==ref,
                oracle_mismatch={r:[i for i,(a,z) in enumerate(zip(pred[r],ref[r])) if a!=z] for r in RIDS},
                work=work,work_ok=all(work[r]==list(range(prompt[r],prompt[r]+length[r])) for r in RIDS),
                ttft_ms=first,itl_ms=gaps,ttft_pass={r:first[r]<=ttft for r in RIDS},
                itl_pass={r:all(x<=itl for x in gaps[r]) for r in RIDS},energy_start_J=e0,
                energy_end_J=e1,gpu_J=j,makespan_ms=end,energy_ok=math.isfinite(j) and j>0)


def pair_errors(rows,tr):
    by={x['policy']:x for x in rows}; errs=[]
    def require(ok,msg):
        if not ok: errs.append(msg)
    require(len(rows)==3 and set(by)==set(POLICIES),'missing policy')
    if errs: return errs
    for x in rows:
        for key in ('oracle_exact','work_ok','energy_ok'):
            require(x[key],x['policy']+':'+key)
        require(x['trace_hash']==sha(tr),'trace mismatch')
    base,fix,dyn=(by[p] for p in POLICIES)
    require(base['eviction'] is None and base['admission_ms']['D']>=base['token_ms']['A'][-1], 'baseline capacity')
    expected=dict(rid='B',lo=0,hi=tr['history'],event='D@0',dispatch=0)
    for row in (fix,dyn):
        require(row['eviction']==expected and row['ops'][0][0]=='D2H' and
                row['ops'][0][3]==tr['history'],'eviction signature')
        k=row['gate']['prefix']; n=tr['history']
        for op,num in [('D2H',n),('recompute',k),('H2D',n-k)]:
            require(sum(o[3] for o in row['ops'] if o[0]==op)==num,'repair work:'+op)
    require(fix['gate']['prefix']==0,'restore policy recomputed')
    require(base['work']==fix['work']==dyn['work'],'unpaired work')
    require(len({row['input_hash'] for row in rows})==1,'unpaired inputs')
    return errs


def write_json(path,data):
    with path.open('x') as f: json.dump(data,f,sort_keys=True,indent=2,allow_nan=False)


def append(path,data):
    with path.open('a') as f: print(json.dumps(data,sort_keys=True,allow_nan=False),file=f,flush=True)


def worker(a,uuid,groups,deadline):
    # Isolated model lifetime per seed: distributed runtime need not support reinit.
    if time.monotonic()>=deadline: return
    seed=groups[0]['trace']['seed']; n=a.history
    if a.dry_run:
        c=Virtual(); b=Synthetic(n,a.output,seed,c)
    else:
        c=Hardware(uuid); b=importlib.import_module(a.backend).Backend(n,a.output,seed)
        b.clear()  # real backend constructor starts A/B already attached
    if time.monotonic()>=deadline: return
    profiles=calibrate(b,c,n)
    append(a.out/'calibration.jsonl',dict(seed=seed,first_group=groups[0]['id'],profiles=profiles))
    longest=0.
    for group in groups:
        if time.monotonic()+longest>=deadline: break
        st=time.monotonic(); tr=group['trace']; ref=oracle(b,tr); rows=[]
        extents={r:tr['prompts'][r]+tr['lengths'][r] for r in RIDS}
        if a.dry_run:
            inputs={r:[(seed+ord(r)+i)%997 for i in range(extents[r])] for r in RIDS}
        else:
            inputs={r:b.tokens[r][:extents[r]].tolist() for r in RIDS}
        input_hash=sha(inputs)
        for policy in group['order']:
            if hasattr(b,'clear'): b.clear()  # equal cold pinned destination for both evictions
            row=replay(b,c,tr,policy,profiles,a.ttft_ms,a.itl_ms,ref)
            row['group']=group['id']; row['synthetic']=a.dry_run
            row['input_hash']=input_hash
            counts={op:sum(v[3] for v in row['ops'] if v[0]==op) for op in ('D2H','H2D','recompute')}
            size=getattr(b,'bytes_per_token',None)
            row['mechanism']=dict(tokens=counts, bytes_per_KV_token=size,
                copy_bytes={op:counts[op]*size if size else None for op in ('D2H','H2D')},
                queue_ms={r:row['admission_ms'][r]-tr['arrival_ms'][r] for r in RIDS})
            rows.append(row)
        errs=pair_errors(rows,tr)
        for row in rows:
            row['pair_valid']=not errs; append(a.out/'records.jsonl',row)
        append(a.out/'groups.jsonl',dict(id=group['id'],trace_hash=sha(tr),input_hash=input_hash,oracle=ref,valid=not errs,reasons=errs))
        print(group['id'],'discarded: '+str(errs) if errs else 'valid',flush=True)
        if errs and group['id'].startswith('smoke'): raise RuntimeError('smoke triplet failed; see groups.jsonl')
        longest=max(longest,time.monotonic()-st)


def args():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True); p.add_argument('--minutes',type=float,default=90)
    p.add_argument('--smoke',action='store_true',help='only 3 complete triplets; otherwise run smoke then main')
    p.add_argument('--dry-run',action='store_true',help='CPU virtual-clock backend, synthetic energy')
    p.add_argument('--backend',default='residency1127_backend'); p.add_argument('--history',type=int,default=512)
    p.add_argument('--output',type=int,default=32); csv=lambda s:[int(v) for v in s.split(',')]
    p.add_argument('--pressures',type=csv,default=[4,16,32],help='D output lengths, comma-separated')
    p.add_argument('--gaps-ms',type=csv,default=[40,250,800]); p.add_argument('--seeds',type=csv,default=[17,29])
    p.add_argument('--repeats',type=int,default=2); p.add_argument('--ttft-ms',type=float,default=250.)
    p.add_argument('--itl-ms',type=float,default=50.); a=p.parse_args()
    if not (all(math.isfinite(v) and v>0 for v in [a.minutes,a.ttft_ms,a.itl_ms]) and a.history>=2
            and a.output>=2 and 0<min(a.pressures)<=max(a.pressures)<=a.output and min(a.gaps_ms)>0
            and a.repeats>=2 and 2<=len(set(a.seeds))==len(a.seeds)<=3): p.error('invalid replay grid/budget/SLO')
    return a


def main():
    epoch=time.monotonic(); a=args(); deadline=epoch+60*a.minutes
    if not a.dry_run:
        from overnight1126_worker import guard
        uu,minor=guard(1); uuid=uu[0]
    else: uuid=None; minor=[]
    a.out.mkdir(exist_ok=True,parents=True)
    files=['manifest.json','groups.jsonl','records.jsonl','calibration.jsonl','summary.json']
    check(not any((a.out/name).exists() for name in files),'output already contains replay results')
    schedule=[]
    def group(phase,p,g,s):
        i=len(schedule); tr=trace(a.history,a.output,p,g,s)
        order=POLICIES[i%3:]+POLICIES[:i%3]
        schedule.append(dict(id=f'{phase}-{i:04d}',trace=tr,trace_hash=sha(tr),order=order))
    for i in range(3): group('smoke',a.pressures[i%len(a.pressures)],a.gaps_ms[i%len(a.gaps_ms)],a.seeds[0])
    if not a.smoke:
        for s in a.seeds:
            for rep in range(a.repeats):
                for i,(p,g) in enumerate(itertools.product(a.pressures,a.gaps_ms)):
                    group('main',p,g,s)
                    # Rotate within each repeated point even if grid size is a multiple of three.
                    k=(rep+i+a.seeds.index(s))%3; schedule[-1]['order']=POLICIES[k:]+POLICIES[:k]
    write_json(a.out/'manifest.json',dict(synthetic=a.dry_run,uuid=uuid,physical_minors=minor,
               job_id=os.getenv('SLURM_JOB_ID'),minutes=a.minutes,ttft_SLO_ms=a.ttft_ms,itl_SLO_ms=a.itl_ms,
               backend=a.backend,token_definition='each timed decode consumes one fixed input at prompt_len+i and emits its greedy next-token prediction; prompt predictions are not served',gate_candidates='0, floor(history/2), history',schedule=schedule,schedule_hash=sha(schedule)))
    import multiprocessing as mp
    for seed,batch in itertools.groupby(schedule,key=lambda x:x['trace']['seed']):
        if time.monotonic()>=deadline: break
        batch=list(batch)
        if a.dry_run: worker(a,uuid,batch,deadline)
        else:
            proc=mp.get_context('spawn').Process(target=worker,args=(a,uuid,batch,deadline)); proc.start(); proc.join()
            check(proc.exitcode==0,f'worker failed (seed {seed}, exit {proc.exitcode})')
        path=a.out/'groups.jsonl'
        if not path.exists() or json.loads(path.read_text().splitlines()[-1])['id']!=batch[-1]['id']: break
    groups=[json.loads(line) for line in (a.out/'groups.jsonl').read_text().splitlines()] if (a.out/'groups.jsonl').exists() else []
    write_json(a.out/'summary.json',dict(planned=len(schedule),completed=len(groups),valid=sum(x['valid'] for x in groups),
               discarded=sum(not x['valid'] for x in groups),elapsed_s=time.monotonic()-epoch,synthetic=a.dry_run,
               stop='grid_complete' if len(groups)==len(schedule) else 'budget'))


if __name__=='__main__': main()
