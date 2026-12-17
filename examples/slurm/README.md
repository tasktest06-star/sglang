# Running SGLang on Slurm

Three `sbatch` scripts that cover the cases people actually submit on an HPC
cluster, plus the cluster-specific details you have to fill in.

| Script | What it does | Allocation |
| --- | --- | --- |
| [`serve_single_node.sh`](serve_single_node.sh) | Serves a model from one node and holds the allocation until the walltime runs out | 1 node |
| [`serve_multi_node.sh`](serve_multi_node.sh) | Shards one model tensor-parallel across every GPU of several nodes and serves it from the first node | N nodes |
| [`offline_eval.sh`](offline_eval.sh) | Starts a server, runs a GSM8K evaluation, shuts the server down and exits with the evaluation's status | 1 node |

All three are plain `#!/bin/bash` sbatch scripts. They do not depend on each
other, on a workflow manager, or on anything outside this directory.

## Slurm in one paragraph

`sbatch script.sh` queues a job. When the scheduler grants the allocation, the
script runs **once**, on the first node of the allocation. Inside the
allocation, `srun` starts a *job step*: the same command on every node (or every
task) at once, with `SLURM_NODEID` and `SLURM_PROCID` set per copy so each one
can tell which rank it is. The `#SBATCH` lines at the top of the script are the
resource request: `sbatch` reads them before the job starts, and the shell later
treats them as ordinary comments.

SGLang wants **one process per node**, not one per GPU: each process starts one
scheduler subprocess per local GPU itself. So `--ntasks-per-node=1` is correct
even on an 8-GPU node, and `--gres=gpu:8` is what gives that single process its
eight GPUs.

## Before you submit

1. **Edit the `#SBATCH` lines marked `EDIT ME`.** `--partition`, `--account`,
   `--gres` and `--time` are site-specific and the defaults here will be
   rejected or silently wrong on your cluster. Run `sinfo` to list partitions
   and `sacctmgr show assoc user=$USER` to find your account.
2. **Check how your site asks for GPUs.** `--gres=gpu:8` is the traditional
   form; newer configurations may prefer `--gpus-per-node=8`. Both appear in
   the wild, and some sites enforce one of them. The scripts read the GPU count
   back from `SLURM_GPUS_ON_NODE`, so `--gres` is the only place you write it.
   If your Slurm does not export that variable, set `TP_SIZE` (single node) or
   `GPUS_PER_NODE` (multi node) when you submit.
3. **Make the `sglang` command available on the compute nodes.** Each script has
   a *Cluster environment* block for this. Either edit it, or point
   `SGLANG_ENV_SETUP` at a file that does the work:

   ```bash
   cat > ~/sglang-env.sh <<'EOF'
   module load cuda/12.8
   source /shared/venvs/sglang/bin/activate
   EOF
   SGLANG_ENV_SETUP=~/sglang-env.sh sbatch examples/slurm/serve_single_node.sh
   ```

4. **Put the model cache on a shared filesystem.** `HF_HOME` must resolve to the
   same directory on every node of a multi-node job. A node-local path makes
   each rank download its own copy, or fail outright.
5. **Create any directory used by `#SBATCH --output`.** `sbatch` rejects a job
   whose output directory does not exist yet. The scripts here write to the
   submit directory for exactly that reason, and create `sglang-logs/` from
   inside the job for the per-node step logs.

## Secrets

Gated Hugging Face repositories need `HF_TOKEN`. `sbatch` copies the submitting
environment into the job by default, so exporting it in your shell is enough:

```bash
export HF_TOKEN=hf_...
sbatch examples/slurm/serve_single_node.sh
```

Keep it out of the script, out of git, and out of the job log. A token in a
mode-600 file sourced from `SGLANG_ENV_SETUP` is easier to rotate than one in
your shell profile:

```bash
install -m 600 /dev/null ~/.sglang-secrets
printf 'export HF_TOKEN=%s\n' "hf_..." >> ~/.sglang-secrets
```

If you need the server itself to require a key, pass `--api-key` and keep that
value out of the log the same way.

## Running them

```bash
# Single node, one GPU
sbatch examples/slurm/serve_single_node.sh

# Single node, four GPUs: edit --gres=gpu:4 in the script. The tensor-parallel
# size follows SLURM_GPUS_ON_NODE, so there is nothing else to change.
sbatch examples/slurm/serve_single_node.sh

# Two nodes of eight GPUs, tensor parallel across all sixteen
MODEL_PATH=deepseek-ai/DeepSeek-R1 sbatch examples/slurm/serve_multi_node.sh

# Accuracy check that exits when it is done
MODEL_PATH=Qwen/Qwen3-8B NUM_EXAMPLES=200 sbatch examples/slurm/offline_eval.sh
```

Then watch it:

```bash
squeue -u "$USER"                 # queue state
scontrol show job <jobid>         # why it is still pending, which nodes it got
tail -f sglang-serve-<jobid>.out  # the batch script's own log
tail -f sglang-logs/*node0.out    # rank 0 of a multi-node job
scancel <jobid>                   # stop it
```

## Reaching a serving job

The server runs on a compute node, which is usually not routable from your
workstation. Tunnel through the login node:

```bash
ssh -N -L 30000:<compute-node>:30000 <login-node>
curl http://127.0.0.1:30000/v1/models
```

The serving scripts print the exact command with the node they landed on.
Multi-node jobs serve HTTP from rank 0 only; the other ranks load their shard
and block, so always point the tunnel at the first node.

## Adapting to a container runtime

Many clusters run SGLang from a container rather than a virtualenv. The scripts
stay the same; only the command changes. Wrap the `sglang serve` invocation.

Apptainer/Singularity, with the image and cache on shared storage:

```bash
apptainer exec --nv \
    --bind /shared/hf-cache:/hf-cache \
    --env HF_HOME=/hf-cache \
    /shared/images/sglang.sif \
    sglang serve --model-path "$MODEL_PATH" --tp-size "$TP_SIZE" ...
```

enroot/pyxis, which plugs into `srun` instead:

```bash
srun --container-image=/shared/images/sglang.sqsh \
     --container-mounts=/shared/hf-cache:/hf-cache \
     sglang serve --model-path "$MODEL_PATH" --tp-size "$TP_SIZE" ...
```

Two things to get right either way:

- The container needs host networking (or at least the rendezvous and HTTP
  ports) so ranks on different nodes can reach each other. Apptainer uses the
  host network by default; `docker run` does not, and needs `--network host`.
- `--nv` (Apptainer) or the equivalent device flags must be present, or the
  container sees no GPUs.

## Benchmarking instead of evaluating

`offline_eval.sh` runs an accuracy suite. For throughput and latency, SGLang
ships a benchmark that launches its own server, so you do not need the health
loop at all:

```bash
python3 -m sglang.benchmark.server_batch \
    --model-path "$MODEL_PATH" \
    --tp-size "$TP_SIZE" \
    --batch-size 1 16 64 \
    --input-len 1024 \
    --output-len 8 \
    --result-filename "result-${SLURM_JOB_ID}.jsonl" \
    --show-report
```

To drive load against a server that is already running, use
`python3 -m sglang.benchmark.server_traffic` with `--base-url`.

## Debugging the usual failures

### The job sits in PENDING

`scontrol show job <jobid>` prints a `Reason`. `Resources` and `Priority` mean
you are queued behind other work. `PartitionConfig` or `QOSMax*` mean the
request itself is impossible: too many nodes, too much walltime, or a partition
your account cannot use.

### Ranks hang at "Init torch distributed begin"

Every rank logs this and then stops. The rendezvous endpoint is unreachable, and
after ten minutes you get:

```text
[c10d] The client socket has timed out after 600000ms while trying to connect to (node01, 20123)
```

Work through, in order:

- **Is the address bindable on rank 0?** `--dist-init-addr` is where rank 0
  *listens*. A hostname that resolves to a management alias the node cannot bind
  produces this exact hang. `serve_multi_node.sh` therefore reads the address
  off the head node itself and rejects loopback.
- **Is the right interface being used?** Nodes with both a slow management NIC
  and a fast fabric often default to the slow one, and some clusters firewall
  it. Set `SGLANG_DIST_IFNAME` so the script resolves the head address on the
  fabric, and pin the collectives to the same interface:

  ```bash
  export NCCL_SOCKET_IFNAME=ib0
  export GLOO_SOCKET_IFNAME=ib0
  ```

  `ip -o link show` on a compute node lists the candidates. Add
  `NCCL_DEBUG=INFO` to see which interface NCCL actually chose.
- **Can the nodes reach each other at all?** From inside the allocation:

  ```bash
  srun --nodes=1 --ntasks=1 --nodelist=<worker> \
      bash -c 'getent hosts <head>; nc -zv <head-ip> <dist-port>'
  ```

- **Did every rank get the same `--dist-init-addr` and a distinct
  `--node-rank`?** The classic mistake is expanding `$SLURM_NODEID` in the
  `sbatch` script instead of inside the `srun` command: the batch host's value
  is `0`, so every node claims rank 0 and the group never forms. This is why
  the `srun` body in `serve_multi_node.sh` is single-quoted.

### Port already in use

Two jobs on one node, or a previous job's server that outlived its script. The
HTTP port shows up as a warning followed by a uvicorn bind failure:

```text
Could not reserve 0.0.0.0:30000 for the HTTP server: [Errno 98] Address already in use
```

The rendezvous and derived ZeroMQ ports are precheck failures instead:

```text
ValueError: dist_init_port at 20123 is not available in 30 seconds.
```

`serve_multi_node.sh` derives the rendezvous port from the job id to avoid the
first case. The HTTP port is still fixed at 30000, so pass `PORT=<something>`
when you share a node. Keep both below 32768: above that the kernel hands out
ephemeral ports and may take yours first. Leave at least eight free ports above
the rendezvous port, because SGLang derives further endpoints from it upwards
when attention data parallelism is on.

If a stale process is holding the port, find it with
`srun --nodelist=<node> --overlap bash -c 'ss -ltnp | grep 30000'`.

### Model path not visible on all nodes

One rank loads and the others fail with a missing file, or the download starts
again on each node. `HF_HOME`, `--model-path` and `--download-dir` must all
point at paths that exist on every node. Check with:

```bash
srun --ntasks="$SLURM_JOB_NUM_NODES" --ntasks-per-node=1 \
    bash -c 'echo "$(hostname): $(ls -d "$HF_HOME" 2>&1)"'
```

A local checkpoint directory is safer than a repo id for a large model: it rules
out one rank racing another through a half-written cache.

### Out of memory while loading

Lower `--mem-fraction-static`. It sets the share of GPU memory used for the
weights and the KV cache pool; a smaller value leaves more headroom at the cost
of a smaller cache. Check that no other process holds memory on the node first,
which happens when a previous job was killed without its container being
cleaned up.

### The job ends the moment it starts

Read the `.err` file. A `--gres` your partition does not offer, an unreadable
`--output` directory, or a missing `sglang` on PATH all look the same from
`squeue`: the job appears, runs for a second and completes.

## Verified flags

Every SGLang flag used by these scripts, with the file and line that defines it.
`ServerArgs` assembles its namespaces from `python/sglang/srt/arg_groups/fields/`
(see `python/sglang/srt/server_args.py:591`) and registers them with argparse in
`ServerArgs.add_cli_args` (`python/sglang/srt/server_args.py:406`), so a field
named `tp_size` becomes `--tp-size`.

| Flag | Defined at | Meaning |
| --- | --- | --- |
| `--model-path` | `arg_groups/fields/model.py:73` | Local folder or Hugging Face repo id. Alias: `--model` |
| `--trust-remote-code` | `arg_groups/fields/model.py:128` | Allow custom modeling code from the checkpoint |
| `--host` | `arg_groups/fields/serving.py:74` | HTTP bind address. Default `127.0.0.1` |
| `--port` | `arg_groups/fields/serving.py:75` | HTTP port. Default `30000` |
| `--api-key` | `arg_groups/fields/serving.py:171` | Require this key on API requests |
| `--dist-init-addr` | `arg_groups/fields/parallel.py:37` | `host:port` rank 0 binds for the rendezvous. Alias: `--nccl-init-addr` |
| `--nnodes` | `arg_groups/fields/parallel.py:48` | Number of nodes. Default `1` |
| `--node-rank` | `arg_groups/fields/parallel.py:49` | This node's index, `0` for the head node |
| `--tp-size` | `arg_groups/fields/parallel.py:50` | Tensor-parallel size. Alias: `--tensor-parallel-size` |
| `--mem-fraction-static` | `arg_groups/fields/schedule.py:42` | Share of GPU memory for weights and KV cache |
| `--download-dir` | `arg_groups/fields/model.py:441` | Where weights are downloaded |

Two constraints come from `python/sglang/srt/arg_groups/validation_hook.py`:

- `tp_size * pp_size` must be divisible by `nnodes`
  (`validation_hook.py:399`). Each node then runs `tp_size / nnodes` ranks.
- `--dp-size` above 1 is rejected when `nnodes` is not 1
  (`validation_hook.py:462`). Multi-node data parallelism is `--attn-dp-size`
  (`arg_groups/fields/parallel.py:86`), not `--dp-size`.

`sglang serve` is the current entry point. `python3 -m sglang.launch_server`
accepts the same flags and still works, but warns that it is the older form
(`python/sglang/launch_server.py:60`).

## Related reading

- [Multi-node deployment](../../docs/docs/references/multi_node_deployment/multi_node.mdx)
- [Running SGLang on Slurm](../../docs/docs/references/multi_node_deployment/slurm.mdx)
- [Evaluating new models](../../docs/docs/developer_guide/evaluating_new_models.mdx)
- Upstream issues: [sgl-project/sglang#3244](https://github.com/sgl-project/sglang/issues/3244),
  [sgl-project/sglang#3206](https://github.com/sgl-project/sglang/issues/3206)
