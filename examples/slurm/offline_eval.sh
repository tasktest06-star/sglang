#!/bin/bash
# Run an accuracy evaluation against a model and exit, releasing the GPUs.
#
# This is the usual shape of a cluster job: the allocation exists only for as
# long as the work takes, the job writes its result to disk, and its exit status
# tells you whether the evaluation passed. Nothing listens on a public port.
#
# Submit with:
#   sbatch examples/slurm/offline_eval.sh
#
# Every "EDIT ME" line below is cluster-specific and will not work unchanged.

# --- Resources ------------------------------------------------------------
#SBATCH --job-name=sglang-eval
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:1                   # EDIT ME: number of GPUs on this node
#SBATCH --time=01:00:00                # EDIT ME: walltime
#SBATCH --partition=gpu                # EDIT ME: partition name on your cluster
# #SBATCH --account=my-project         # EDIT ME: uncomment if your site bills accounts
#SBATCH --output=sglang-eval-%j.out
#SBATCH --error=sglang-eval-%j.err

set -euo pipefail

# --- Configuration --------------------------------------------------------
MODEL_PATH="${MODEL_PATH:-Qwen/Qwen3-8B}"
# Slurm sets SLURM_GPUS_ON_NODE from the GRES it granted, so editing --gres above
# is enough; the literal 1 is only a fallback for sites that do not export it.
TP_SIZE="${TP_SIZE:-${SLURM_GPUS_ON_NODE:-1}}"
PORT="${PORT:-30000}"
NUM_EXAMPLES="${NUM_EXAMPLES:-200}"

# The server only ever talks to this job, so bind loopback rather than every
# interface. Nothing outside the node can then reach it.
HOST="${HOST:-127.0.0.1}"

# --- Cluster environment --------------------------------------------------
if [[ -n "${SGLANG_ENV_SETUP:-}" ]]; then
    # shellcheck source=/dev/null
    source "$SGLANG_ENV_SETUP"
fi

export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"   # EDIT ME: use shared scratch
if [[ -z "${HF_TOKEN:-}" ]]; then
    echo "[sglang] HF_TOKEN is not set; only public repositories will download"
fi

echo "[sglang] job ${SLURM_JOB_ID} on $(hostname)"
echo "[sglang] model=${MODEL_PATH} tp_size=${TP_SIZE} num_examples=${NUM_EXAMPLES}"

# --- Start the server ------------------------------------------------------
sglang serve \
    --model-path "$MODEL_PATH" \
    --tp-size "$TP_SIZE" \
    --host "$HOST" \
    --port "$PORT" &
SERVER_PID=$!

cleanup() {
    kill "$SERVER_PID" 2>/dev/null || true
    wait "$SERVER_PID" 2>/dev/null || true
}
trap cleanup EXIT

HEALTH_TIMEOUT="${HEALTH_TIMEOUT:-1800}"
deadline=$(( SECONDS + HEALTH_TIMEOUT ))
until curl -sf "http://${HOST}:${PORT}/health" >/dev/null; do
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
echo "[sglang] server is healthy; starting the evaluation"

# --- Run the evaluation ----------------------------------------------------
# sgl-eval is a pinned dependency of sglang, so it is installed with it. See
# docs/docs/developer_guide/evaluating_new_models.mdx for the other suites
# (mmlu, gpqa, humaneval, ...) and their recommended arguments.
#
# `|| rc=$?` keeps the script going on a failing evaluation so the trap can shut
# the server down and the job can exit with the evaluation's own status.
rc=0
sgl-eval run gsm8k \
    --base-url "http://${HOST}:${PORT}/v1" \
    --num-examples "$NUM_EXAMPLES" || rc=$?

if (( rc != 0 )); then
    echo "[sglang] evaluation failed with status ${rc}" >&2
else
    echo "[sglang] evaluation finished"
fi
exit "$rc"
