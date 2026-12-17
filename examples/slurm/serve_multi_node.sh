#!/bin/bash
# Serve one model whose weights do not fit on a single node, by tensor-parallel
# sharding it across every GPU of every node in one Slurm allocation.
#
# Submit with:
#   sbatch examples/slurm/serve_multi_node.sh
#
# How this works, for readers new to Slurm:
#   * sbatch queues the script. When the scheduler grants the allocation, the
#     script runs once, on the first node of the allocation ("the batch host").
#   * srun starts a "job step" inside that allocation. With one task per node,
#     srun starts the same command once on each node and sets SLURM_NODEID in
#     each copy to that node's index, 0 for the first.
#   * SGLang expects exactly one server process per node. Each process starts
#     one scheduler subprocess per local GPU on its own, so Slurm's task count
#     is the node count, never the GPU count.
#   * The processes find each other through --dist-init-addr, the rendezvous
#     endpoint that rank 0 binds and every other rank connects to.
#   * Only the rank-0 process serves HTTP. The other ranks load their shard and
#     block. Clients therefore always talk to the first node.
#
# Every "EDIT ME" line below is cluster-specific and will not work unchanged.

# --- Resources ------------------------------------------------------------
#SBATCH --job-name=sglang-serve-mn
#SBATCH --nodes=2                      # EDIT ME: number of nodes
#SBATCH --ntasks-per-node=1            # one SGLang process per node; do not change
#SBATCH --cpus-per-task=32
#SBATCH --gres=gpu:8                   # EDIT ME: GPUs per node
#SBATCH --time=04:00:00                # EDIT ME: walltime
#SBATCH --partition=gpu                # EDIT ME: partition name on your cluster
# #SBATCH --account=my-project         # EDIT ME: uncomment if your site bills accounts
#SBATCH --exclusive                    # whole nodes: avoids port and NIC contention
#SBATCH --output=sglang-serve-mn-%j.out
#SBATCH --error=sglang-serve-mn-%j.err

set -euo pipefail

# --- Configuration --------------------------------------------------------
MODEL_PATH="${MODEL_PATH:-deepseek-ai/DeepSeek-R1}"
# Slurm sets SLURM_GPUS_ON_NODE from the GRES it actually granted, so editing
# --gres above is enough; the literal 8 is only a fallback for sites whose Slurm
# does not export it.
GPUS_PER_NODE="${GPUS_PER_NODE:-${SLURM_GPUS_ON_NODE:-8}}"
HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-30000}"

NNODES="$SLURM_JOB_NUM_NODES"
TP_SIZE="${TP_SIZE:-$(( NNODES * GPUS_PER_NODE ))}"

# SGLang requires tp_size * pp_size to be divisible by the node count, and
# gives each node tp_size / nnodes ranks, one per local GPU.
if (( TP_SIZE % NNODES != 0 )); then
    echo "[sglang] TP_SIZE=${TP_SIZE} is not divisible by ${NNODES} nodes" >&2
    exit 1
fi

# SLURM_NODEID is a task's node index within the step. With exactly one task per
# node it equals the SGLang node rank; with more, several tasks would share one.
if [[ "${SLURM_NTASKS:-$NNODES}" != "$NNODES" ]]; then
    echo "[sglang] need exactly one task per node; got ${SLURM_NTASKS} tasks on ${NNODES} nodes" >&2
    exit 1
fi

# Rank 0 is the only node that serves HTTP, and it has to be reachable from
# outside itself, so a loopback bind makes the whole job pointless.
if [[ "$HOST" == 127.* || "$HOST" == "localhost" ]]; then
    echo "[sglang] HOST=${HOST} binds loopback, so rank 0 would be unreachable; use 0.0.0.0" >&2
    exit 1
fi

# --- Cluster environment --------------------------------------------------
# Replace this block with whatever puts the `sglang` command on PATH here, or
# point SGLANG_ENV_SETUP at a file that does it. See README.md for container
# (Apptainer/Singularity, enroot/pyxis) variants.
if [[ -n "${SGLANG_ENV_SETUP:-}" ]]; then
    # shellcheck source=/dev/null
    source "$SGLANG_ENV_SETUP"
fi

# --- Model cache ----------------------------------------------------------
# This must resolve to the same shared directory on every node. A path that
# exists only on the batch host makes the other ranks re-download, or fail.
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"   # EDIT ME: use shared scratch
if [[ -z "${HF_TOKEN:-}" ]]; then
    echo "[sglang] HF_TOKEN is not set; only public repositories will download"
fi

# --- Resolve the head node -------------------------------------------------
# SLURM_JOB_NODELIST is compressed ("node[01-04]"), so expand it. The first
# entry is the node whose tasks get SLURM_NODEID=0, which is SGLang's rank 0.
mapfile -t NODES < <(scontrol show hostnames "$SLURM_JOB_NODELIST")
HEAD_NODE="${NODES[0]}"

# --dist-init-addr must be an address rank 0 can bind locally: rank 0 listens
# there for the torch.distributed rendezvous, and under attention data
# parallelism it also binds ZeroMQ sockets on the ports just above it. A node's
# forward DNS can point at a management alias that the node cannot bind, so read
# the address off the node itself.
#
# Set SGLANG_DIST_IFNAME to the cross-node interface (for example ib0 or a
# 200GbE NIC) when the node has several and the default route is the slow one.
if [[ -n "${SGLANG_DIST_IFNAME:-}" ]]; then
    HEAD_IP="$(srun --nodes=1 --ntasks=1 --nodelist="$HEAD_NODE" \
        ip -4 -o addr show "$SGLANG_DIST_IFNAME" \
        | awk 'NR == 1 { split($4, a, "/"); print a[1] }')"
else
    # --all-ip-addresses never reports loopback, unlike --ip-address, which on
    # some distributions answers 127.0.1.1 from /etc/hosts.
    HEAD_IP="$(srun --nodes=1 --ntasks=1 --nodelist="$HEAD_NODE" \
        hostname --all-ip-addresses | awk '{ print $1 }')"
fi

if [[ -z "$HEAD_IP" || "$HEAD_IP" == 127.* ]]; then
    echo "[sglang] resolved head node ${HEAD_NODE} to '${HEAD_IP}', which is not a usable address" >&2
    echo "[sglang] set SGLANG_DIST_IFNAME to the cross-node interface and resubmit" >&2
    exit 1
fi

# Rendezvous port. A fixed number collides when two jobs share a node, so derive
# it from the job id. Stay below 32768, the usual start of the ephemeral range,
# because the kernel hands out ports from there and would otherwise take it
# first. Leave at least 8 free ports above it: with attention data parallelism
# SGLang derives further endpoints from this port upwards.
DIST_PORT="${DIST_PORT:-$(( 20000 + SLURM_JOB_ID % 5000 ))}"
DIST_INIT_ADDR="${HEAD_IP}:${DIST_PORT}"

echo "[sglang] job ${SLURM_JOB_ID}, nodes: ${NODES[*]}"
echo "[sglang] head node ${HEAD_NODE} (${HEAD_IP}), rendezvous ${DIST_INIT_ADDR}"
echo "[sglang] model=${MODEL_PATH} tp_size=${TP_SIZE} nnodes=${NNODES}"
echo "[sglang] HF_HOME=${HF_HOME}"

# --- Launch one server per node --------------------------------------------
# The srun command body is single-quoted on purpose. Expanding it here would
# bake the batch host's SLURM_NODEID (always 0) into every task, and all nodes
# would claim --node-rank 0. Single quotes defer the expansion to each task,
# where SLURM_NODEID holds that node's index. The values the tasks need are
# exported instead.
#
# --trust-remote-code lets transformers execute the modeling code shipped inside
# the checkpoint, which DeepSeek checkpoints need. Drop it for models that do
# not, and never pass it for a checkpoint you do not trust.
export MODEL_PATH TP_SIZE NNODES DIST_INIT_ADDR HOST PORT HF_HOME

LOG_DIR="${LOG_DIR:-sglang-logs}"
mkdir -p "$LOG_DIR"

srun --nodes="$NNODES" --ntasks="$NNODES" --ntasks-per-node=1 \
    --output="${LOG_DIR}/%x-%j-node%t.out" \
    --error="${LOG_DIR}/%x-%j-node%t.err" \
    bash -c 'exec sglang serve \
        --model-path "$MODEL_PATH" \
        --tp-size "$TP_SIZE" \
        --nnodes "$NNODES" \
        --node-rank "$SLURM_NODEID" \
        --dist-init-addr "$DIST_INIT_ADDR" \
        --host "$HOST" \
        --port "$PORT" \
        --trust-remote-code' &
SRUN_PID=$!

cleanup() {
    kill "$SRUN_PID" 2>/dev/null || true
    wait "$SRUN_PID" 2>/dev/null || true
}
trap cleanup EXIT

# --- Wait until rank 0 answers ---------------------------------------------
# Only rank 0 runs the HTTP server, so probe the head node. /health runs a
# one-token generation, which means a 200 proves every rank finished loading and
# the collectives work. Large checkpoints on a shared filesystem take a while.
HEALTH_TIMEOUT="${HEALTH_TIMEOUT:-3600}"
deadline=$(( SECONDS + HEALTH_TIMEOUT ))
until curl -sf "http://${HEAD_IP}:${PORT}/health" >/dev/null; do
    if ! kill -0 "$SRUN_PID" 2>/dev/null; then
        echo "[sglang] a rank exited before the server became healthy; see ${LOG_DIR}/" >&2
        exit 1
    fi
    if (( SECONDS >= deadline )); then
        echo "[sglang] server did not become healthy within ${HEALTH_TIMEOUT}s" >&2
        echo "[sglang] if the ranks are stuck at 'Init torch distributed begin', the" >&2
        echo "[sglang] rendezvous endpoint ${DIST_INIT_ADDR} is not reachable from every node" >&2
        exit 1
    fi
    sleep 15
done

echo "[sglang] ready at http://${HEAD_NODE}:${PORT}"
echo "[sglang] from your workstation:"
echo "[sglang]   ssh -N -L ${PORT}:${HEAD_NODE}:${PORT} <login-node>"

curl -sS "http://${HEAD_IP}:${PORT}/v1/chat/completions" \
    -H "Content-Type: application/json" \
    -d "{\"model\": \"${MODEL_PATH}\", \"messages\": [{\"role\": \"user\", \"content\": \"What is the capital of France?\"}], \"max_tokens\": 32}"
echo

# Hold the allocation until the walltime runs out or a rank dies.
wait "$SRUN_PID"
