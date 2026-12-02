#!/bin/bash
set -euo pipefail
export CONTAINER=moe-energy
here="$PWD"
inside="/workspace/${here#/mnt/nvme1/lt/}"
py="${inside%/*}/vendor/venv/bin/python"
case "$1" in
  recovery)
    python3 ../matrix_guard.py "$py" "$inside/return_batch.py" 1
    docker exec "$CONTAINER" "$py" "$inside/return_batch_report.py" "$SLURM_JOB_ID"
    ;;
  capacity)
    /home/lt/slurm/run-exec.sh "$py" "$inside/capacity.py"
    ;;
  *) exit 2 ;;
esac
