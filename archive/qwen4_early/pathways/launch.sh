#!/bin/sh
set -eu
cd "$(dirname "$0")"
export OMP_NUM_THREADS=6
# An idle Colab kernel can retain a CUDA context even when no model is loaded.
exec 9>.gpu.lock
flock 9
while [ "$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)" -lt 77000 ] ||
      [ "$(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits | head -1)" -gt 2 ]; do
    sleep 5
done
exec python3 -u "$@"
