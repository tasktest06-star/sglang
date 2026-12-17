#!/bin/bash
# Serve one model from a single Slurm node.
#
# Submit with:
#   sbatch examples/slurm/serve_single_node.sh
#
# Every "EDIT ME" line below is cluster-specific and will not work unchanged.
# Everything else is portable.

# --- Resources ------------------------------------------------------------
# --nodes=1 and --ntasks-per-node=1: one sbatch script, one server process.
# The server process starts one scheduler subprocess per GPU itself, so you do
# not ask Slurm for one task per GPU.
#SBATCH --job-name=sglang-serve
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:1                   # EDIT ME: number of GPUs on this node
#SBATCH --time=02:00:00                # EDIT ME: walltime
#SBATCH --partition=gpu                # EDIT ME: partition name on your cluster
# #SBATCH --account=my-project         # EDIT ME: uncomment if your site bills accounts
#SBATCH --output=sglang-serve-%j.out   # %j is the job id, relative to the submit dir
#SBATCH --error=sglang-serve-%j.err

# sbatch refuses the job if the directory in --output does not already exist, so
# these patterns write into the submit directory rather than a subdirectory.

set -euo pipefail

# --- Configuration --------------------------------------------------------
# Override any of these from the submitting shell, for example:
#   MODEL_PATH=Qwen/Qwen3-8B TP_SIZE=2 sbatch examples/slurm/serve_single_node.sh
# sbatch copies the submitting environment into the job (--export=ALL default).
MODEL_PATH="${MODEL_PATH:-meta-llama/Llama-3.1-8B-Instruct}"
# The tensor-parallel size must equal the number of GPUs on the node. Slurm sets
# SLURM_GPUS_ON_NODE from the GRES it granted, so editing --gres above is enough;
# the literal 1 is only a fallback for sites whose Slurm does not export it.
TP_SIZE="${TP_SIZE:-${SLURM_GPUS_ON_NODE:-1}}"
HOST="${HOST:-0.0.0.0}"       # 0.0.0.0 so the login node can reach the server
PORT="${PORT:-30000}"         # SGLang's default HTTP port

# --- Cluster environment --------------------------------------------------
# Replace this block with whatever puts the `sglang` command on PATH here.
# Typical forms:
#   module load cuda/12.8 && source /shared/venvs/sglang/bin/activate
#   conda activate sglang
# Or point SGLANG_ENV_SETUP at a file that does it, and leave the script alone.
if [[ -n "${SGLANG_ENV_SETUP:-}" ]]; then
    # shellcheck source=/dev/null
    source "$SGLANG_ENV_SETUP"
fi

# --- Model cache ----------------------------------------------------------
# HF_HOME must be on a filesystem the compute nodes can read and write, or every
# job re-downloads the weights into a node-local directory that is then thrown
# away. Point it at your shared scratch.
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"   # EDIT ME: use shared scratch

# Gated repositories need a token. Export HF_TOKEN in the submitting shell, or
# keep it in a mode-600 file and source that here. Do not write it into this
# script and do not echo it.
if [[ -z "${HF_TOKEN:-}" ]]; then
    echo "[sglang] HF_TOKEN is not set; only public repositories will download"
fi

echo "[sglang] job ${SLURM_JOB_ID} on $(hostname)"
echo "[sglang] model=${MODEL_PATH} tp_size=${TP_SIZE} host=${HOST} port=${PORT}"
echo "[sglang] HF_HOME=${HF_HOME}"
nvidia-smi --query-gpu=index,name,memory.total --format=csv || true

# --- Launch ---------------------------------------------------------------
# `sglang serve` is the current entry point. `python3 -m sglang.launch_server`
# still works and takes the same flags, but warns that it is the older form.
sglang serve \
    --model-path "$MODEL_PATH" \
    --tp-size "$TP_SIZE" \
    --host "$HOST" \
    --port "$PORT" &
SERVER_PID=$!

# Stop the server when the job ends, including when Slurm sends SIGTERM at the
# walltime limit. Without this the server can outlive the script briefly and
# hold GPU memory while the next job starts.
cleanup() {
    kill "$SERVER_PID" 2>/dev/null || true
    wait "$SERVER_PID" 2>/dev/null || true
}
trap cleanup EXIT

# --- Wait until the server answers ----------------------------------------
# /health runs a one-token generation, so a 200 means the weights are loaded and
# the model actually runs. Loading a large checkpoint from a shared filesystem
# can take many minutes; raise HEALTH_TIMEOUT if your model is bigger.
HEALTH_TIMEOUT="${HEALTH_TIMEOUT:-1800}"
deadline=$(( SECONDS + HEALTH_TIMEOUT ))
until curl -sf "http://127.0.0.1:${PORT}/health" >/dev/null; do
    if ! kill -0 "$SERVER_PID" 2>/dev/null; then
        echo "[sglang] server exited before becoming healthy; see the .err file" >&2
        exit 1
    fi
    if (( SECONDS >= deadline )); then
        echo "[sglang] server did not become healthy within ${HEALTH_TIMEOUT}s" >&2
        exit 1
    fi
    sleep 10
done

echo "[sglang] ready at http://$(hostname):${PORT}"
echo "[sglang] from your workstation:"
echo "[sglang]   ssh -N -L ${PORT}:$(hostname):${PORT} <login-node>"
echo "[sglang]   curl http://127.0.0.1:${PORT}/v1/models"

# One real request, so the job log proves the deployment works end to end.
curl -sS "http://127.0.0.1:${PORT}/v1/chat/completions" \
    -H "Content-Type: application/json" \
    -d "{\"model\": \"${MODEL_PATH}\", \"messages\": [{\"role\": \"user\", \"content\": \"What is the capital of France?\"}], \"max_tokens\": 32}"
echo

# Hold the allocation until the walltime runs out or the server dies.
wait "$SERVER_PID"
