#!/bin/bash
# Keep generated programs away from the network, user documents and writable project files.
set -eu
cd "$(dirname "$0")"/../../../..
py=$PWD/.runtime/trace-audit-env/bin/python
base=$("$py" -c 'import sys;print(sys.base_prefix)')
dir=$PWD/labs/decomposition/hyperlab/trace_study
out=$PWD/labs/decomposition/out/neuron_tree/nt_fast/hyperlab/trace_study_v1
scratch=$(mktemp -d /private/tmp/cale-grade.XXXXXXXX)
trap 'rmdir "$scratch" 2>/dev/null || true' EXIT
export EVALPLUS_MAX_MEMORY_BYTES=-1 TMPDIR="$scratch" OPENBLAS_NUM_THREADS=1
profile="(version 1)
(allow default)
(deny network* process-exec* file-write* file-read-data)

(allow file-read-data (subpath \"/System\") (subpath \"/Library\") (subpath \"/usr\")
 (subpath \"/private/etc\") (subpath \"/dev\") (subpath \"$base\")
 (subpath \"$HOME/Library/Caches/evalplus\") (subpath \"$PWD/.runtime/trace-audit-env\")
 (subpath \"$dir\") (subpath \"$out\"))
(allow file-read-data file-read-metadata file-write* (subpath \"$scratch\") (literal \"/dev/null\"))"
STUDY_PROFILE="$profile" "$py" -IB "$dir/grade.py" "$@"
