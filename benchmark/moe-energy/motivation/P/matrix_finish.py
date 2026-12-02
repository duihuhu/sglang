"""Submit missing-window continuations followed by the verified PDF build."""
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys

root = Path(__file__).resolve().parent
os.chdir(root)
results = root / "results"
inner = "/workspace/" + str(root).split("/mnt/nvme1/lt/", 1)[1]
os.environ["CONTAINER"] = "moe-energy"
final_jobs = []
prior = None

def submit(opts, args):
    command = ["sbatch", "--parsable", "-p", "gpu-test", "-o", "results/%j.out",
               "-e", "results/%j.err", *opts, "--wrap=" + shlex.join(args)]
    job = subprocess.check_output(command, text=True).strip()
    assert job.isdecimal()
    return job

for item in sys.argv[1:]:
    tp, source = item.split(":")
    audit = json.loads((results / f"matrix-guard-{source}.json").read_text())
    if audit["valid"]:
        final_jobs.append(source)
        continue
    usable = audit["no_foreign"] and (results / f"matrix-{source}/windows.jsonl").exists()
    args = ["python3", "matrix_guard.py", inner + "/vendor/venv/bin/python", inner + "/multi_sweep.py", tp]
    if usable:
        args += ["--resume", source]
    opts = ([f"--dependency=afterany:{prior}"] if prior else []) + [
        f"--gres=gpu:a800:{tp}", "-c", str(4+4*int(tp)), f"--mem={20+20*int(tp)}G",
        "-t", "01:05:00", "-J", "lt-matrix-finish"+tp]
    prior = submit(opts, args)
    final_jobs.append(prior)
    print("resume" if usable else "rerun", tp, source, prior, flush=True)
    submit([f"--dependency=afterany:{prior}", "-c", "1", "--mem=2G", "-t", "00:05:00", "-J", "lt-matrix-subplot"],
           ["docker", "exec", "-w", inner, "moe-energy", "vendor/venv/bin/python", "matrix_report.py", "--snapshot", prior])

plot = submit(([f"--dependency=afterany:{prior}"] if prior else []) +
              ["-c", "1", "--mem=2G", "-t", "00:05:00", "-J", "lt-matrix-final"],
              ["docker", "exec", "-w", inner, "moe-energy", "vendor/venv/bin/python", "matrix_report.py", *final_jobs])
print("final sources:", *final_jobs, "report job:", plot, flush=True)
