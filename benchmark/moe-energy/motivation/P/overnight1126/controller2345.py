import os,re,json,time,threading,subprocess as s,sys,ast,getpass
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
z=ZoneInfo("Asia/Shanghai"); end=datetime(2026,11,26,9,35,26,tzinfo=z).timestamp(); root=Path.cwd(); d=root/"overnight1126"; d.mkdir(exist_ok=True); state=d/"coverage.json"; inner="/workspace/"+str(root.relative_to("/mnt/nvme1/lt")); name="lt-overnight1126-2345"; uid=getpass.getuser(); ev=threading.Event()
def put(path,x):
 t=path.with_suffix(".tmp"); t.write_text(json.dumps(x,indent=2)+"\n"); t.replace(path)
def run(cmd,**kw): return s.check_output(cmd,timeout=12,text=True,stderr=s.STDOUT,**kw).strip()
def log(**kw):
 row=dict(ts=datetime.now(z).isoformat(),**kw); print(json.dumps(row),flush=True)
 with (d/"monitor.jsonl").open("a") as f: print(json.dumps(row),file=f)
site=json.loads(Path("/etc/slurm/gpu-test.json").read_text()); allow={x["gpu_uuid"] for x in site["gpus"] if x["gres_index"] in range(2,6)}; assert len(allow)==4
bpt={}; points=[]; skipped=[]
for m,p in [("q15","Qwen/Qwen1.5-MoE-A2.7B-Chat"),("q3","Qwen3-30B-A3B")]:
 c=json.loads(Path("/mnt/nvme1/models",p,"config.json").read_text()); bpt[m]=4*c["num_hidden_layers"]*c["num_key_value_heads"]*c.get("head_dim",c["hidden_size"]//c["num_attention_heads"])
for h in [2048,4096,8192]:
 for b in [1,2,4]:
  for tp in [4,2,1]:
   for m in bpt:
    key=f"{m}-tp{tp}-b{b}-h{h}"; kv=bpt[m]*b*(h+1024); p=dict(key=key,model=m,tp=tp,batch=b,history=h,seed=1126,kv_bytes=kv); (points if kv<3*2**30 else skipped).append(p)
put(d/"manifest.json",dict(allowed_uuids=sorted(allow),deadline=datetime.fromtimestamp(end,z).isoformat(),period_s=30,job_name=name,bytes_per_token=bpt,kv_formula="BF16 K+V all layers, batch*(history+1024), aggregate across all ranks",points=points,skipped=skipped,control_unit="overnight1126-2345.service")); st=json.loads(state.read_text()) if state.exists() else dict(jobs=[],done=[],tries={},failures=0); st["pid"]=os.getpid(); worker=root/"overnight1126_worker.py"; put(state,st)
guard="import os,sys,subprocess as s; g=os.environ[\"SLURM_EXEC_GPU_UUIDS\"].split(\",\"); assert len(set(g))==len(g)==int(sys.argv[1]) and set(g)<=set(sys.argv[2].split(\",\")) and os.environ[\"CUDA_VISIBLE_DEVICES\"]==\",\".join(g); assert not set(g).intersection(s.check_output([\"nvidia-smi\",\"--query-compute-apps=gpu_uuid\",\"--format=csv,noheader\"],text=True).splitlines()); os.execv(sys.argv[3],sys.argv[3:])"
def queue(): return dict(x.split("|") for x in run(["squeue","-h","-u",uid,"-n",name,"-o","%i|%T"]).splitlines() if x)
def tick():
 active=queue(); detail=re.search(r"GresUsed=(\S+)",run(["scontrol","show","node","-d","pm-b024"])).group(1); busy=set()
 for ids in re.findall(r"IDX:([0-9,\-]+)",detail):
  for part in ids.split(","):
   vals=list(map(int,part.split("-"))); busy.update(range(vals[0],vals[-1]+1))
 live={int(x.split(",")[0]):x.split(",")[1].strip() for x in run(["nvidia-smi","--query-gpu=index,uuid","--format=csv,noheader"]).splitlines()}; assert {live[i] for i in range(2,6)}==allow; legacy=set(run(["nvidia-smi","--query-compute-apps=gpu_uuid","--format=csv,noheader"]).splitlines()); free={live[i] for i in range(2,6) if i not in busy}; ready=False
 if worker.is_file():
  src=worker.read_text(); ast.parse(src); ready="__main__" in src and "--model" in src and "--out" in src
 st.update(active=active,worker_ready=ready,gres_used=detail,free_allowed=len(free),front_all_allocated=set(range(2))<=busy); pending=[j for j in st["jobs"] if not j.get("finished")]
 if pending and pending[-1]["id"] not in active:
  j=pending[-1]; rec=[x.split("|") for x in run(["sacct","-X","-nP","-j",j["id"],"-o","JobIDRaw,State,ExitCode"]).splitlines() if x.startswith(j["id"]+"|")];
  if rec and rec[0][1] not in ("RUNNING","PENDING","COMPLETING","CONFIGURING"):
   j["finished"]=rec[0][1]; ok=j["finished"]=="COMPLETED" and rec[0][2]=="0:0" and (Path(j["out"])/"windows.jsonl").is_file() and len({(w["route"],w["target_ratio"]) for w in map(json.loads,(Path(j["out"])/"windows.jsonl").read_text().splitlines()) if w.get("valid")})==10; j["success"]=ok; st["failures"]=0 if ok else st["failures"]+1
   if ok: st["done"].append(j["key"])
   pending=[]
 if active or pending: return "job_active_or_accounting"
 if not ready: return "waiting_worker"
 if st.get("uncertain") or st["failures"]>=3: return "failure_circuit_open"
 if not set(range(2))<=busy: return "waiting_front_all_allocated_no_index_selector"
 if free&legacy: return "waiting_foreign_process"
 if time.time()>end-120: return "deadline_near"
 eligible=[p for p in points if p["tp"]<=len(free) and p["key"] not in st["done"] and st["tries"].get(p["key"],0)<2]; eligible.sort(key=lambda p:(st["tries"].get(p["key"],0),p["batch"]==4,p["history"],-p["tp"],p["batch"],p["model"]==(st["jobs"][-1]["model"] if st["jobs"] else "q3")))
 if not eligible: return "no_eligible_point"
 p=eligible[0]; k=p["key"]; n=st["tries"].get(k,0)+1; out=d/(k+f"-a{n}"); env=dict(os.environ,CONTAINER="moe-energy",EXEC_ALLOWED_GPUS=",".join(sorted(allow)),EXEC_WORKDIR=inner); opts=[i for a in ("model","tp","batch","history","seed") for i in ("--"+a,str(p[a]))]+["--out",inner+"/"+str(out.relative_to(root))]; cmd=["sbatch","--parsable","--no-requeue","-p","gpu-test","-J",name,"--gres=gpu:a800:"+str(p["tp"]),"--gres-flags=enforce-binding","-c","16","--mem=32G","-t",str(min(60,int((end-time.time())//60))),"-o",str(d/"slurm-%j.out"),"-e",str(d/"slurm-%j.err"),"/home/lt/slurm/run-exec.sh","python3","-c",guard,str(p["tp"]),",".join(sorted(allow)),inner+"/vendor/venv/bin/python",inner+"/"+worker.name,*opts]; st["uncertain"]=True; put(state,st); jid=run(cmd,env=env).split(";")[0]; assert jid.isdecimal(); st["uncertain"]=False; st["tries"][k]=n; st["jobs"].append(dict(id=jid,key=k,model=p["model"],out=str(out))); return "submitted_"+jid
while time.time()<end:
 t=time.monotonic()
 try: st["status"]=tick()
 except Exception as err: st["status"]="monitor_error"; st["error"]=repr(err)
 st["ts"]=datetime.now(z).isoformat(); put(state,st); log(status=st["status"],pid=st["pid"],worker_ready=st.get("worker_ready"),active=st.get("active"),gres_used=st.get("gres_used"),finished=len(st["done"]),error=st.get("error")); ev.wait(max(0,min(30-time.monotonic()+t,end-time.time())))
for retry in range(3):
 try:
  a=queue(); ids=[j["id"] for j in st["jobs"] if j["id"] in a];
  if ids: run(["scancel","-u",uid,"-n",name,*ids]); log(cancelled=ids)
  break
 except Exception as err: log(cleanup_error=repr(err)); ev.wait(2)
st["status"]="deadline"; put(state,st); log(status="deadline")
