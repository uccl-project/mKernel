#!/usr/bin/env bash
# Single-node launcher for shared machines, instead of torchrun: ranks meet through a
# file store and gloo/NCCL stay on loopback, so nothing listens on another interface.
# One failing rank takes the whole job down.
#
#   PYTHON=... bench/sm120/run_local.sh bench/sm120/run_sm120.py gemm_rs --check
#   make -f Makefile.sm120 check1 TORCHRUN=bench/sm120/run_local.sh PYTHON=...
set -u
N=${NPROC:-8}
PY=${PYTHON:-python3}
HERE=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$HERE/../../build"
DIR=$(mktemp -d "$HERE/../../build/store.XXXXXX") || exit 1
pids=()

stop_ranks() {
    kill "${pids[@]}" 2>/dev/null
    sleep 5
    kill -9 "${pids[@]}" 2>/dev/null
}
trap 'stop_ranks; rm -rf "$DIR"; exit 130' INT TERM HUP

for ((r = 0; r < N; r++)); do
    RANK=$r LOCAL_RANK=$r WORLD_SIZE=$N LOCAL_WORLD_SIZE=$N \
        MKERNEL_INIT_METHOD="file://$DIR/store" \
        GLOO_SOCKET_IFNAME=lo NCCL_SOCKET_IFNAME=lo NCCL_IB_DISABLE=1 \
        "$PY" "$HERE/file_store.py" "$@" &
    pids+=($!)
done

rc=0
for ((i = 0; i < N; i++)); do
    wait -n || { rc=$?; break; }
done
((rc)) && stop_ranks
wait 2>/dev/null
rm -rf "$DIR"
exit $rc
