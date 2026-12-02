#!/bin/bash
set -euo pipefail
export CONTAINER=moe-energy
here="$PWD"
inside="/workspace/${here#/mnt/nvme1/lt/}"
py="${inside%/*}/vendor/venv/bin/python"
if [[ $1 == capacity ]]; then
  /home/lt/slurm/run-exec.sh "$py" "$inside/capacity.py"
else
  python3 ../matrix_guard.py "$py" "$inside/return_batch.py" 1 "$1"
fi
