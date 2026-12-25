#!/usr/bin/env bash
# Fast Laptop <-> Mac Studio HyperLab controller (`studio_ctl.sh`).
# Auto-prefers `studio-lan` (fast local LAN) and falls back to Tailscale `studio`.
set -euo pipefail

REPO_LOCAL="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
REPO_REMOTE="~/Cale_Experimentation"
PY_REMOTE="${REPO_REMOTE}/labs/decomposition/out/fast/env/bin/python"
DAEMON_LOG="${REPO_REMOTE}/labs/decomposition/out/neuron_tree/nt_fast/hyperlab/daemon.log"

pick_host() {
  if [[ -n "${STUDIO_HOST:-}" ]]; then
    echo "${STUDIO_HOST}"
    return
  fi
  if ssh -n -o BatchMode=yes -o ConnectTimeout=2 studio-lan "true" 2>/dev/null; then
    echo "studio-lan"
  else
    echo "studio"
  fi
}

HOST="$(pick_host)"

cmd_sync() {
  echo "[studio_ctl] Syncing source code to ${HOST}..."
  rsync -az --prune-empty-dirs \
    --exclude '.git/' \
    --exclude '__pycache__/' \
    --exclude '.pytest_cache/' \
    --exclude '.venv/' \
    --exclude 'out/' \
    --exclude 'kit/' \
    --exclude 'models/' \
    --exclude '.local_backups/' \
    --exclude '.neon-jobs/' \
    --include '*/' \
    --include '*.py' \
    --include '*.sh' \
    --include '*.md' \
    --include '*.cpp' \
    --include '*.c' \
    --include '*.h' \
    --include '*.txt' \
    --include '*.toml' \
    --include '*.json' \
    --exclude '*' \
    "${REPO_LOCAL}/labs/" "${HOST}:${REPO_REMOTE}/labs/"
  rsync -az "${REPO_LOCAL}/AGENTS.md" "${REPO_LOCAL}/README.md" "${HOST}:${REPO_REMOTE}/"
  echo "[studio_ctl] Sync complete."
}

cmd_daemon() {
  local action="${1:-status}"
  shift || true
  case "${action}" in
    start)
      cmd_sync
      ssh -o BatchMode=yes "${HOST}" "cd ${REPO_REMOTE}/labs/decomposition && ${PY_REMOTE} -Bu -m hyperlab.cli daemon start $*"
      ;;
    status)
      ssh -o BatchMode=yes "${HOST}" "cd ${REPO_REMOTE}/labs/decomposition && ${PY_REMOTE} -Bu -m hyperlab.cli daemon status $*"
      ;;
    stop)
      ssh -o BatchMode=yes "${HOST}" "cd ${REPO_REMOTE}/labs/decomposition && ${PY_REMOTE} -Bu -m hyperlab.cli daemon stop $*"
      ;;
    logs)
      ssh -o BatchMode=yes "${HOST}" "tail -n 80 ${DAEMON_LOG}"
      ;;
    *)
      echo "Usage: $0 daemon {start|status|stop|logs} [extra args]" >&2
      exit 1
      ;;
  esac
}

cmd_run() {
  cmd_sync
  echo "[studio_ctl] Running on ${HOST}: $*"
  ssh -o BatchMode=yes -t "${HOST}" "cd ${REPO_REMOTE} && ${PY_REMOTE} -Bu $*"
}

cmd_gpu_status() {
  ssh -o BatchMode=yes "${HOST}" "sysctl iogpu.wired_limit_mb hw.memsize; vm_stat | head -n 12; ${PY_REMOTE} -c 'import json, os, sys; sys.path.insert(0, os.path.expanduser(\"~/Cale_Experimentation/labs/decomposition\")); from hyperlab.hardware_profile import get_hardware_profile; print(json.dumps(get_hardware_profile().to_dict(), indent=2))'"
}

cmd_bench() {
  cmd_sync
  ssh -o BatchMode=yes -t "${HOST}" "cd ${REPO_REMOTE} && ${PY_REMOTE} -Bu labs/decomposition/hyperlab/m5_recovery_dagger_lab.py --parity-ab"
}

cmd_roofline() {
  cmd_sync
  ssh -o BatchMode=yes -t "${HOST}" "cd ${REPO_REMOTE} && ${PY_REMOTE} -Bu labs/decomposition/hyperlab/bench_studio_roofline.py $*"
}

cmd_warm_cache() {
  cmd_sync
  ssh -o BatchMode=yes -t "${HOST}" "cd ${REPO_REMOTE} && ${PY_REMOTE} -Bu labs/decomposition/hyperlab/studio_cache.py $*"
}

cmd_law() {
  local law_name="${1:-depth_quad}"
  shift || true
  cmd_sync
  ssh -o BatchMode=yes -t "${HOST}" "cd ${REPO_REMOTE} && ${PY_REMOTE} -Bu labs/decomposition/hyperlab/neuron_law_lab.py --law ${law_name} $*"
}

sub="${1:-help}"
shift || true
case "${sub}" in
  sync)       cmd_sync "$@" ;;
  daemon)     cmd_daemon "$@" ;;
  run)        cmd_run "$@" ;;
  gpu-status) cmd_gpu_status "$@" ;;
  bench)      cmd_bench "$@" ;;
  roofline)   cmd_roofline "$@" ;;
  warm-cache) cmd_warm_cache "$@" ;;
  law)        cmd_law "$@" ;;
  ssh)        exec ssh "${HOST}" "$@" ;;
  *)
    cat <<EOF
Usage: $(basename "$0") <command> [args...]
  sync                          Fast rsync of labs/ & docs to ${HOST} (excludes out/)
  daemon {start|status|stop|logs}  Manage resident multi-slot HyperLab daemon on Studio
  run <script.py [args...]>     Sync code and run Python script on Studio with live output
  gpu-status                    Show Studio GPU wired cap, memory stats, and hardware profile
  bench                         Run 30s 4-bit vs 6-bit child parity & speed benchmark on Studio
  roofline [args...]            Run M5 Max roofline micro-profiler (decode, MoE, OBS, MTP)
  warm-cache [args...]          Build flat Studio hot vault + exact invariant caches once
  law <name> [args...]          Run locked-pipeline neuron law trial (add --use-daemon for 0s boot!)
  ssh [args...]                 Open interactive SSH session on ${HOST}
EOF
    ;;
esac
