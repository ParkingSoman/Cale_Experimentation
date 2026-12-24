#!/bin/bash
set -eu
cd "$(dirname "$0")"
export PATHWAYS_ROOT="$PWD" QWEN_LAB="$PWD" QWEN_CACHE="$PWD/cache" OMP_NUM_THREADS=6
# Coordinate with the other study on this VM without changing its files or processes.
if [ -d /content/pathways ]; then
    exec 9>/content/pathways/.gpu.lock
else
    exec 9>.gpu.lock
fi
flock -w 1200 9 || exit 75
for ((i=0;i<240;i++)); do
    if [ "$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)" -gt 77000 ] &&
       [ "$(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits | head -1)" -le 2 ]; then
        exec python3 -u experiment.py "$@"
    fi
    sleep 5
done
exit 75
