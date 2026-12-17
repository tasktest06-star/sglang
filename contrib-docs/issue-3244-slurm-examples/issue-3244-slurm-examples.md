# Add examples for running SGLang on Slurm

## Summary

Upstream issue 3244 asks for examples of running SGLang on Slurm clusters. Until
now the repository had a single inline Slurm snippet inside one documentation
page and nothing under `examples/`, and that snippet expanded `$SLURM_NODEID` in
the wrong shell, so every node claimed `--node-rank 0`. This branch adds a
self-contained `examples/slurm/` directory with three commented `sbatch` scripts
(single-node serving, multi-node tensor-parallel serving, batch evaluation) and
a README covering prerequisites, container runtimes and the failures people
actually hit; adds a `docs/docs/references/multi_node_deployment/slurm.mdx`
page registered in the site navigation; and repairs the rank-expansion and
bind-address defects in the existing snippet.

| Field | Value |
| --- | --- |
| Issue | sgl-project/sglang#3244 — `[Feature] Add examples for running SGLang on Slurm` |
| Upstream link | https://github.com/sgl-project/sglang/issues/3244 |
| Related | sgl-project/sglang#3206, sgl-project/sglang#29991 (closed, not merged) |
| Branch | `doc/issue-3244-slurm-examples` |
| Type | Doc |
| Affected modules | `examples/slurm/` (new), `docs/docs/references/multi_node_deployment/`, `docs/docs.json` |
| Runtime code changed | None |

## Background

### What Slurm is, for readers who have not used it

Slurm is the batch scheduler most HPC clusters use to hand out compute nodes.
Three of its concepts matter here.

- **The allocation.** `sbatch script.sh` queues a job. The resource request lives
  in `#SBATCH` lines at the top of the script, which `sbatch` parses before the
  shell ever reaches them (to the shell they are comments). When the scheduler
  grants the allocation, the script runs **once**, on the first node of the
  allocation — the "batch host".
- **The job step.** `srun <command>` inside an allocation starts a job step: the
  same command on every node, or every task, at the same time. Slurm sets
  `SLURM_NODEID` and `SLURM_PROCID` separately in each copy, so each copy can
  tell which rank it is. This is the only way to get a process onto the second
  and later nodes of an allocation.
- **The environment.** `sbatch` copies the submitting shell's environment into
  the job by default, which is how `HF_TOKEN` and friends reach the compute
  node. `SLURM_JOB_NODELIST` holds the allocated nodes in a compressed form
  (`node[01-04]`), which `scontrol show hostnames` expands.

### How SGLang maps onto an allocation

SGLang runs **one server process per node**. That process starts one scheduler
subprocess per local GPU itself, which is why the Slurm task count must equal
the node count and not the GPU count. `python/sglang/srt/entrypoints/engine.py`
makes this explicit:

```python
# python/sglang/srt/entrypoints/engine.py:2135
    parallel = get_parallel()
    nnodes = parallel.nnodes
    pp_size_per_node = max(parallel.pp_size // nnodes, 1)
    nnodes_per_pp_rank = max(nnodes // parallel.pp_size, 1)
```

and, a few lines down, gives each node `tp_size // nnodes` tensor-parallel
ranks. Two nodes of eight GPUs therefore means `--tp-size 16 --nnodes 2`.

The processes find each other through a *rendezvous*: rank 0 opens a TCP
listener and every other rank connects to it, after which `torch.distributed`
builds the process group and NCCL takes over for the collectives. The listener
address is `--dist-init-addr`:

```python
# python/sglang/srt/distributed/bootstrap.py:267
    elif get_parallel().dist_init_addr:
        na = NetworkAddress.parse(get_parallel().dist_init_addr)
        dist_init_method = na.to_tcp()
```

Because rank 0 *binds* that address, it has to be an address rank 0 can bind
locally. A hostname that resolves to a management alias the node cannot bind
produces a job that hangs until the ten-minute socket timeout expires. The same
constraint already appears, with the same reasoning, in the repository's own
Slurm CI launcher:

```bash
# scripts/ci/slurm/launch_mi355x.sh:1312
# Resolve a node's IP. When a cross-node dist NIC is named (wide engines set
# $DIST_NIC to the recipe's dist_socket_ifname), read the address off that
# interface on the node itself -- the multi-node dist-init-addr must be a
# LOCALLY-BINDABLE IP (torch-dist + tokenizer ZMQ bind to it), and a node's
# forward DNS can be stale/point at a non-local mgmt alias (observed: a decode
# root whose hostname resolved to an unpingable IP, ZMQ bind => "Cannot assign
# requested address"). Fall back to Slurm's NodeAddr, then DNS.
```

Only rank 0 serves HTTP. Higher ranks load their shard and block:

```python
# python/sglang/srt/entrypoints/engine.py:1298
        if get_parallel().node_rank >= 1:
            # Non-zero-rank nodes do not run tokenizer processes.
            scheduler_init_result.wait_for_ready()
```

So a client always talks to the first node of the allocation, and `--host` and
`--port` only matter there.

### What the repository had before this branch

- `scripts/ci/slurm/` — Slurm launchers for nightly CI. `launch_amd_ci_mi35x.sh`
  submits with `sbatch`, `launch_mi355x.sh` drives multi-node prefill/decode
  deployments, and `launch_gb200.sh` delegates to NVIDIA's external `srtctl`.
  These are CI infrastructure: they assume specific clusters, container images
  and recipe files, and none of them is copy-pasteable by a user.
- `docs/docs/references/multi_node_deployment/multi_node.mdx` — one
  "Multi-Node Inference on SLURM" section with a single `sbatch` script,
  contributed in 2025.
- `examples/` — twelve subdirectories, none of them about schedulers.

## Root cause / motivation

The issue is explicit that one example is not enough:

> This has long been discussed. We want to add examples for how to run SGLang on
> slurm systems. Here is one example for dpsk model. But we need more definitely.

The referenced issue 3206 is where the demand is visible. A user asked for a
DeepSeek recipe "to run into a slurm cluster and singularity container", another
posted a working two-node script, and a third then spent four comments failing to
reproduce it. The failure they posted is exactly the rendezvous problem described
above:

```text
[2025-02-03 15:26:27 TP13] Init torch distributed begin.
[2025-02-03 15:26:27 TP12] Init torch distributed begin.
...
[E203 15:35:17.529429965 socket.cpp:1011] [c10d] The client socket has timed out
after 600000ms while trying to connect to (atn2b02n08.petrobras.biz, 5000).
```

A maintainer closed 3206 with "Someone has long been interested in slurm
examples. We will add this in our docs." Four contributors then volunteered on
3244 between September 2025 and February 2026, and a fifth opened
sgl-project/sglang#29991 in July 2026, which was closed without merging. Nothing
landed.

Three concrete gaps:

1. **No `examples/` entry at all.** Everything a user can copy lives inside a
   docs page, so there is no file to `sbatch` and no place for the batch-job and
   single-node cases.
2. **The one existing example does not work as written.** `$SLURM_NODEID` is
   expanded by the `sbatch` script's shell, where it is `0` on the batch host,
   so both nodes are launched with `--node-rank 0`. The server also keeps the
   default `--host 127.0.0.1` while the script then probes `$HEAD_NODE:30000`
   from outside the loopback interface, so the readiness loop can never succeed.
3. **Nothing explains the failure modes.** The rendezvous address, the interface
   selection and the shared-filesystem requirement are the three things that
   break multi-node jobs, and none of them was written down outside a CI script
   comment.

## Code walkthrough — before

### `docs/docs/references/multi_node_deployment/multi_node.mdx:78`

The whole launch step, as it was on `main`:

```bash
# Launch the model server on each node using SLURM
srun --ntasks=2 --nodes=2 --output="SLURM_Logs/%x_%j_node$SLURM_NODEID.out" \
    --error="SLURM_Logs/%x_%j_node$SLURM_NODEID.err" \
    python3 -m sglang.launch_server \
    --model-path "$model" \
    --grammar-backend "xgrammar" \
    --tp "$tp_size" \
    --dist-init-addr "$NCCL_INIT_ADDR" \
    --nnodes 2 \
    --node-rank "$SLURM_NODEID" &
```

Four problems, in order of severity:

- **Line 87, `--node-rank "$SLURM_NODEID"`.** The double-quoted `srun` argument
  list is expanded by the `sbatch` script's own shell before `srun` ever runs.
  On the batch host `SLURM_NODEID` is `0`, so both tasks receive
  `--node-rank 0`. Rank 1 never joins and the job hangs at the rendezvous.
- **Lines 79-80, `%x_%j_node$SLURM_NODEID.out`.** Same expansion, so both tasks
  write to the same file and interleave.
- **Line 81, `python3 -m sglang.launch_server`.** Still supported, but it now
  prints a `UserWarning` naming `sglang serve` as the recommended entry point
  (`python/sglang/launch_server.py:60`).
- **Missing `--host`.** `host` defaults to `127.0.0.1`
  (`python/sglang/srt/arg_groups/fields/serving.py:74`), so the readiness loop
  on line 90, `nc -z "$HEAD_NODE" 30000`, connects to the node's external
  address and is refused forever.

`--grammar-backend "xgrammar"` is redundant rather than wrong: the resolution
hook already defaults it to `xgrammar`.

```python
# python/sglang/srt/arg_groups/serving_hook.py:253
def handle_grammar_backend(server_args: Any):
    cfg = resolving_view(server_args)
    if cfg.grammar_backend is None:
```

### `docs/docs.json:1134`

The navigation group that the new page has to join:

```json
                "pages": [
                  "docs/references/multi_node_deployment/multi_node_index",
                  "docs/references/multi_node_deployment/multi_node",
                  "docs/references/multi_node_deployment/deploy_on_k8s",
                  "docs/references/multi_node_deployment/lws_pd/lws_pd_deploy",
                  "docs/references/multi_node_deployment/rbg_pd/deepseekv32_pd",
                  "docs/basic_usage/aws_sagemaker"
                ]
```

A page that is not listed here is reachable only by URL.

### `examples/`

```text
examples/
├── assets/          chat_template/   checkpoint_engine/
├── frontend_language/   monitoring/   plugins/
├── profiler/        runtime/         sagemaker/
└── usage/           watermark/
```

No scheduler examples, and no top-level `examples/README.md`, so a new
subdirectory with its own README follows the existing convention
(`examples/monitoring/README.md`, `examples/runtime/README.md`).

## Code walkthrough — after

### `examples/slurm/serve_single_node.sh:15`

The resource request names the two facts that confuse people most:

```bash
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:1                   # EDIT ME: number of GPUs on this node
```

One task per node even on a multi-GPU node, because the server process fans out
to the GPUs itself. `EDIT ME` marks every value that is site-specific:
`--gres`, `--time`, `--partition` and `--account`. `--output` writes into the
submit directory rather than a subdirectory, because `sbatch` refuses a job
whose output directory does not already exist — a failure that looks like the
job silently never starting.

The tensor-parallel size follows the allocation rather than a second hard-coded
number, so `--gres` is the only place the GPU count is written:

```bash
# examples/slurm/serve_single_node.sh:38
TP_SIZE="${TP_SIZE:-${SLURM_GPUS_ON_NODE:-1}}"
```

Slurm sets `SLURM_GPUS_ON_NODE` from the GRES it actually granted. A script that
asked the reader to keep `--gres=gpu:4` and `--tp-size 4` in step would fail at
startup the first time someone edited one and not the other.

A single-node job needs no `srun`: the batch script already runs on the
allocated node.

```bash
# examples/slurm/serve_single_node.sh:74
sglang serve \
    --model-path "$MODEL_PATH" \
    --tp-size "$TP_SIZE" \
    --host "$HOST" \
    --port "$PORT" &
SERVER_PID=$!
```

`--host` defaults to `0.0.0.0` in the script so the login node can reach the
server, which is the whole point of a serving job. The server runs in the
background so the script can wait on `/health` and then issue a real request,
proving in the job log that the deployment works end to end.

### `examples/slurm/serve_multi_node.sh:92`

Before anything expensive happens, three guards reject a request that cannot
work: a `TP_SIZE` that is not divisible by the node count
(`serve_multi_node.sh:53`), a task count that is not one per node
(`serve_multi_node.sh:60`), and a loopback `HOST`, which would leave rank 0
unreachable and the whole multi-node job pointless (`serve_multi_node.sh:67`).
Failing in the first second of the allocation is much cheaper than failing after
a thirty-minute checkpoint load.

Resolving the head node, which is where the upstream reports go wrong:

```bash
mapfile -t NODES < <(scontrol show hostnames "$SLURM_JOB_NODELIST")
HEAD_NODE="${NODES[0]}"
```

Slurm numbers tasks in the order this list expands, so `NODES[0]` is the node
whose task gets `SLURM_NODEID=0`, which is SGLang's rank 0.

```bash
# examples/slurm/serve_multi_node.sh:103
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
```

Three decisions here:

- The address is read **on the head node**, through a one-task `srun` step, not
  resolved from the batch host. That is what `scripts/ci/slurm/launch_mi355x.sh`
  does, for the reason quoted in *Background*: the address must be bindable
  where rank 0 runs.
- `hostname --all-ip-addresses` rather than `--ip-address`, because the latter
  reports `127.0.1.1` on Debian-family hosts that put the hostname in
  `/etc/hosts`.
- `SGLANG_DIST_IFNAME` is the escape hatch for nodes with both a slow management
  NIC and a fast fabric. Pinning it also tells the reader which interface to pin
  `NCCL_SOCKET_IFNAME` and `GLOO_SOCKET_IFNAME` to.

The loopback check exists because a wrong address here produces a ten-minute
silent hang rather than an error, which is precisely what issue 3206 reported.

Port selection:

```bash
# examples/slurm/serve_multi_node.sh:125
DIST_PORT="${DIST_PORT:-$(( 20000 + SLURM_JOB_ID % 5000 ))}"
DIST_INIT_ADDR="${HEAD_IP}:${DIST_PORT}"
```

A fixed rendezvous port collides as soon as two jobs share a node, so it is
derived from the job id. The 20000-24999 window is below 32768, where the
kernel's ephemeral range usually starts; SGLang applies the same reasoning when
it picks a port itself:

```python
# python/sglang/srt/utils/network.py:245
def get_free_port_below_ephemeral(low=22000, high=29999, attempts=64):
    """Free port under the kernel ephemeral range (32768+ by default), for a
    port that a child process binds only later."""
```

The window also leaves room above the chosen port, because under attention data
parallelism SGLang derives further ZeroMQ endpoints from `dist_init_port + 1`
upwards (`python/sglang/srt/server_args.py:998`).

The launch itself:

```bash
# examples/slurm/serve_multi_node.sh:143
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
```

The body is **single-quoted**, which is the fix for the defect in the existing
docs example. Single quotes defer every expansion to the task's own shell, where
`SLURM_NODEID` holds that node's index; the values the task needs are exported
instead of interpolated. `exec` replaces the wrapper shell so Slurm signals
reach the server directly. `%t` in the `srun` output pattern gives each task its
own log, using Slurm's own substitution rather than a shell variable.

The readiness wait probes rank 0 and gives up if a rank dies:

```bash
# examples/slurm/serve_multi_node.sh:174
until curl -sf "http://${HEAD_IP}:${PORT}/health" >/dev/null; do
    if ! kill -0 "$SRUN_PID" 2>/dev/null; then
        echo "[sglang] a rank exited before the server became healthy; see ${LOG_DIR}/" >&2
        exit 1
    fi
```

`/health` runs a one-token generation by default
(`python/sglang/srt/entrypoints/http_server.py:785`), so a 200 proves every rank
finished loading and the collectives work, not merely that a socket is open. The
liveness check on `$SRUN_PID` turns a failed launch into a fast failure instead
of a job that loops until the walltime expires.

### `examples/slurm/offline_eval.sh:54`

The batch case binds loopback, because nothing outside the job needs to reach
the server:

```bash
sglang serve \
    --model-path "$MODEL_PATH" \
    --tp-size "$TP_SIZE" \
    --host "$HOST" \
    --port "$PORT" &
SERVER_PID=$!
```

with `HOST` defaulting to `127.0.0.1`, and the evaluation command taken verbatim
from the repository's own contribution guide:

```bash
rc=0
sgl-eval run gsm8k \
    --base-url "http://${HOST}:${PORT}/v1" \
    --num-examples "$NUM_EXAMPLES" || rc=$?
```

`|| rc=$?` keeps `set -e` from killing the script on a failing evaluation, so
the `EXIT` trap can still shut the server down and the job can exit with the
evaluation's own status. That is what makes the job usable from a pipeline:
`sacct -j <jobid> -o ExitCode` then reports whether the model passed.

### `docs/docs/references/multi_node_deployment/multi_node.mdx:81`

The existing example is repaired in place and points at the new page:

```bash
# Launch the model server on each node using SLURM.
# The command is single-quoted so that $SLURM_NODEID expands inside each task,
# where it holds that node's index. Double quotes would expand it here, in the
# batch script, where it is always 0, and every node would claim --node-rank 0.
# srun's own %t in --output does the same job for the per-node log names.
export model tp_size NCCL_INIT_ADDR
srun --ntasks=2 --nodes=2 --output="SLURM_Logs/%x_%j_node%t.out" \
    --error="SLURM_Logs/%x_%j_node%t.err" \
    bash -c 'exec sglang serve \
    --model-path "$model" \
    --tp-size "$tp_size" \
    --dist-init-addr "$NCCL_INIT_ADDR" \
    --nnodes 2 \
    --node-rank "$SLURM_NODEID" \
    --host 0.0.0.0' &
```

The comment is deliberately long: this is the one mistake every hand-written
Slurm launcher makes, and the symptom (a silent hang) does not point at the
cause. `--grammar-backend "xgrammar"` is dropped as verified-redundant, and
`--tp` becomes the canonical `--tp-size`.

### Flag verification

`examples/slurm/README.md` closes with a table mapping every SGLang flag the
scripts use to the file and line that defines it. Flags are no longer declared
inline in `server_args.py`; `ServerArgs` assembles namespaces from
`python/sglang/srt/arg_groups/fields/` (`server_args.py:591`) and registers them
with argparse in `ServerArgs.add_cli_args` (`server_args.py:406`), where a field
named `tp_size` becomes `--tp-size`:

```python
# python/sglang/srt/arg_groups/arg_utils.py:291
def _field_to_cli_name(name: str) -> str:
    """Convert a field name like ``model_path`` to ``--model-path``."""
    return "--" + name.replace("_", "-")
```

| Flag | Defined at | Notes |
| --- | --- | --- |
| `--model-path` | `arg_groups/fields/model.py:73` | Alias `--model` |
| `--trust-remote-code` | `arg_groups/fields/model.py:128` | Default `False` |
| `--download-dir` | `arg_groups/fields/model.py:441` | |
| `--host` | `arg_groups/fields/serving.py:74` | Default `127.0.0.1` |
| `--port` | `arg_groups/fields/serving.py:75` | Default `30000` |
| `--api-key` | `arg_groups/fields/serving.py:171` | |
| `--dist-init-addr` | `arg_groups/fields/parallel.py:37` | Alias `--nccl-init-addr` |
| `--nnodes` | `arg_groups/fields/parallel.py:48` | Default `1` |
| `--node-rank` | `arg_groups/fields/parallel.py:49` | Default `0` |
| `--tp-size` | `arg_groups/fields/parallel.py:50` | Alias `--tensor-parallel-size` |
| `--attn-dp-size` | `arg_groups/fields/parallel.py:86` | Alias `--attention-data-parallel-size` |
| `--mem-fraction-static` | `arg_groups/fields/schedule.py:42` | |

Two findings came out of this pass and changed what the documentation says:

- `--tp` and `--dp` are **not** declared flags. They work today only through
  argparse's prefix abbreviation, since `--tp-size` and `--dp-size` happen to be
  the only options starting with those strings. The new material uses the
  declared spellings.
- `--dp-size` above 1 is rejected outright when `nnodes` is not 1, so
  multi-node data parallelism is `--attn-dp-size`, not `--dp-size`.

```python
# python/sglang/srt/arg_groups/validation_hook.py:462
    assert not (cfg.dp_size > 1 and cfg.nnodes != 1), (
        "multi-node data-parallel replicas are not supported; use attention DP "
        "(--attn-dp-size) across nodes"
    )
```

The companion constraint, at `validation_hook.py:399`, is that
`tp_size * pp_size` must be divisible by `nnodes`; `serve_multi_node.sh` checks
the `tp_size` half of it before submitting any work.

## Flowcharts

### Diagram 1 — Slurm job topology and the request path

```mermaid
flowchart TB
    subgraph login["Login node"]
        user["You: sbatch serve_multi_node.sh"]
        client["Client: curl or ssh -L tunnel"]
    end

    ctld["slurmctld<br/>scheduler and queue"]

    subgraph alloc["Allocation: 2 nodes x 8 GPUs, granted by the scheduler"]
        subgraph head["Node 0 = batch host = SGLang rank 0"]
            batch["The sbatch script itself<br/>resolves HEAD_IP, picks DIST_PORT,<br/>runs srun, waits on /health"]
            s0["sglang serve --node-rank 0<br/>--dist-init-addr HEAD_IP:DIST_PORT"]
            http["HTTP server on HOST:PORT<br/>only rank 0 runs this"]
            g0["8 scheduler subprocesses<br/>TP ranks 0-7"]
        end
        subgraph worker["Node 1 = SGLang rank 1"]
            s1["sglang serve --node-rank 1<br/>--dist-init-addr HEAD_IP:DIST_PORT"]
            g1["8 scheduler subprocesses<br/>TP ranks 8-15"]
        end
    end

    user -->|"queue the job"| ctld
    ctld -->|"grant nodes, run the script once"| batch
    batch -->|"srun: one task per node"| s0
    batch -->|"srun: one task per node"| s1
    s0 --> g0
    s1 --> g1
    s0 -.->|"binds the rendezvous listener"| rdv(["TCP rendezvous<br/>HEAD_IP:DIST_PORT"])
    s1 -.->|"connects to the rendezvous"| rdv
    rdv ==>|"torch.distributed process group,<br/>then NCCL collectives over the fabric"| g1
    rdv ==> g0
    s0 --> http
    client -->|"POST /v1/chat/completions"| http
    http -->|"tokens back"| client
```

**Reading it.** You submit from the login node; `slurmctld` queues the request
and, when nodes free up, runs the script once on the first allocated node. That
script is the only place that knows the whole topology, so it resolves the head
node's bindable address and a collision-free rendezvous port, then uses one
`srun` to put one SGLang process on each node. Rank 0 binds the rendezvous
listener and rank 1 connects to it; once every rank has checked in,
`torch.distributed` forms the process group and NCCL carries the per-token
collectives over the fabric for the rest of the job. Only rank 0 starts an HTTP
server, so every client request enters through the first node, which is also why
an `ssh -L` tunnel must point there.

### Diagram 2 — Single-node versus multi-node launch sequence

```mermaid
flowchart LR
    subgraph single["Single node: serve_single_node.sh"]
        direction TB
        a1["sbatch queues the job"] --> a2["script runs on the one node"]
        a2 --> a3["env setup, HF_HOME, HF_TOKEN check"]
        a3 --> a4["sglang serve --tp-size N<br/>--host 0.0.0.0 --port PORT"]
        a4 --> a5["wait on 127.0.0.1/health"]
        a5 --> a6["one real request, then hold<br/>the allocation until walltime"]
    end

    subgraph multi["Multi node: serve_multi_node.sh"]
        direction TB
        b1["sbatch queues the job"] --> b2["script runs on the batch host"]
        b2 --> b3["env setup, HF_HOME, HF_TOKEN check"]
        b3 --> b4["guards: tp_size divisible by nnodes,<br/>one task per node, HOST not loopback"]
        b4 --> b5["expand SLURM_JOB_NODELIST,<br/>HEAD_NODE = first entry"]
        b5 --> b6["one-task srun on HEAD_NODE<br/>reads its bindable IP"]
        b6 --> b7["reject empty or loopback IP"]
        b7 --> b8["DIST_PORT = 20000 + jobid mod 5000"]
        b8 --> b9["srun, one task per node,<br/>single-quoted body so<br/>SLURM_NODEID expands per task"]
        b9 --> b10["wait on HEAD_IP/health,<br/>abort if a rank dies"]
        b10 --> b11["one real request, then hold<br/>the allocation until walltime"]
    end

    single -.->|"every extra stage exists<br/>to get the rendezvous right"| multi
```

**Reading it.** The two paths share their first three stages and their last two.
Everything the multi-node script adds — the three guards, the node-list
expansion, the on-node address probe with its loopback rejection, and the
job-id-derived port — exists to produce one correct
`--dist-init-addr` and one distinct `--node-rank` per node. A single-node job
needs none of it: there is no second rank, so SGLang picks a loopback rendezvous
port itself and the batch script can launch the server directly without `srun`.
The batch-evaluation script follows the single-node shape, replacing the final
two stages with "run the evaluation, shut the server down, exit with its status".

### Diagram 3 — Before versus after

```mermaid
flowchart TB
    subgraph before["Before"]
        direction TB
        d1["docs .../multi_node.mdx<br/>one inline SLURM snippet"]
        d2["node-rank expanded on the batch host,<br/>so both nodes claim rank 0"]
        d3["no --host, so the readiness loop<br/>can never connect"]
        d4["examples/: no scheduler examples"]
        d5["failure modes documented only in<br/>scripts/ci/slurm/ comments"]
        d1 --> d2
        d1 --> d3
    end

    subgraph after["After"]
        direction TB
        e1["examples/slurm/<br/>serve_single_node.sh<br/>serve_multi_node.sh<br/>offline_eval.sh<br/>README.md"]
        e2["docs .../slurm.mdx<br/>registered in docs.json nav<br/>and multi_node_index"]
        e3["multi_node.mdx snippet repaired:<br/>single-quoted srun body, %t logs,<br/>--host 0.0.0.0, sglang serve"]
        e4["README: prerequisites, HF_TOKEN,<br/>containers, six failure modes<br/>with the commands to confirm each"]
        e5["flag table: every flag mapped to<br/>its arg_groups/fields line"]
        e1 --> e4
        e1 --> e5
        e2 --> e1
    end

    before ==>|"this branch"| after
```

**Reading it.** Before, the only user-facing Slurm material was one snippet with
two defects that both present as a hang, and the knowledge needed to debug them
lived in comments inside CI scripts. After, there is a directory you can
`sbatch`, a docs page that explains the model and is reachable from the sidebar,
a repaired snippet in the page that already existed, and a flag table that ties
every documented flag back to its definition so the next reader can re-verify it
against a newer release.

## Behavioural contract

What callers may rely on after this change:

- `examples/slurm/*.sh` are plain `sbatch` scripts. They read configuration from
  the environment (`MODEL_PATH`, `TP_SIZE`, `GPUS_PER_NODE`, `HOST`, `PORT`,
  `HF_HOME`, `HF_TOKEN`, `HEALTH_TIMEOUT`, `DIST_PORT`, `LOG_DIR`,
  `SGLANG_DIST_IFNAME`, `SGLANG_ENV_SETUP`, `NUM_EXAMPLES`) and fall back to
  documented defaults, so
  `MODEL_PATH=... sbatch examples/slurm/serve_single_node.sh` works without
  editing the file. The `#SBATCH` lines marked `EDIT ME` do have to be edited.
- `offline_eval.sh` exits with the evaluation's own status, so `sacct -j <jobid>
  -o ExitCode` distinguishes a failed model from a failed job.
- The serving scripts hold the allocation until the walltime expires or a rank
  dies, and shut the server down through an `EXIT` trap either way.
- The flag table in `examples/slurm/README.md` is a claim about this commit's
  tree. Flags move between namespace files; re-grep the field name rather than
  trusting the line number after a rebase.

What callers may **not** rely on:

- No runtime behaviour changes. No file under `python/`, `sgl-router/`, `rust/`
  or `scripts/` is touched, so no flag, default or code path moves.
- The scripts are not a cluster-portability guarantee. Partition names, account
  strings, GPU request syntax (`--gres=gpu:N` versus `--gpus-per-node=N`),
  module systems and container runtimes differ per site, and the README says so
  rather than pretending otherwise.
- `scripts/ci/slurm/` keeps its current role as CI infrastructure. It is cited
  as precedent, not promoted to a user-facing example.

Intentionally left unchanged:

- The rest of the existing `multi_node.mdx` Slurm snippet, including
  `#SBATCH --partition="lmsys.org"`, the `nc -z` readiness loop and the
  contributor attribution. Only the two defects and the deprecated entry point
  were touched.
- `docs/docs/references/multi_node_deployment/multi_node.mdx` keeps its
  `metatags` frontmatter style; the new page uses `title` plus `description`,
  which is the form `docs/AGENTS.md` requires.

## Testing and verification

### What was run

- `bash -n` on all three scripts — clean.
- **Stubbed end-to-end dry runs.** `scontrol`, `srun`, `curl`, `sglang`,
  `nvidia-smi` and `sgl-eval` were replaced with stubs on `PATH` and the scripts
  were run with a synthetic Slurm environment (`SLURM_JOB_ID`,
  `SLURM_JOB_NUM_NODES`, `SLURM_JOB_NODELIST=node[01-02]`, `SLURM_NTASKS`).
  Confirmed:
  - `serve_multi_node.sh` expands the node list, selects `node01` as head,
    resolves `10.0.0.1`, derives `DIST_PORT=23456` from job id `123456`, fans
    out through `srun` with the body unexpanded, waits on `/health`, issues the
    request and exits 0.
  - The `SGLANG_DIST_IFNAME` branch resolves the address from `ip -4 -o addr
    show` instead.
  - A head address of `127.0.0.1` is rejected with a pointer to
    `SGLANG_DIST_IFNAME`, exit 1.
  - `TP_SIZE=16` with three nodes is rejected, exit 1.
  - `SLURM_NTASKS=16` on two nodes is rejected, exit 1.
  - `HOST=127.0.0.1` is rejected, exit 1.
  - `SLURM_GPUS_ON_NODE=4` on two nodes yields `tp_size=8` without any edit to
    the script.
  - `serve_single_node.sh` launches, waits, requests and exits 0, and picks up
    `tp_size=4` from `SLURM_GPUS_ON_NODE=4`.
  - `offline_eval.sh` exits 0 on a passing evaluation, propagates exit 3 from a
    failing one, and exits 1 when the server dies before becoming healthy.
- **Deferred-expansion check.** The exact `bash -c` body from
  `serve_multi_node.sh` was run with `SLURM_NODEID` set to `0` and `1` in turn;
  it produced `--node-rank 0` and `--node-rank 1` with an identical
  `--dist-init-addr`, which is the property the single quoting exists to
  guarantee.
- **Flag verification.** Every flag in the new material was grepped in
  `python/sglang/srt/arg_groups/fields/` and the line recorded in the README
  table. `--tp` and `--dp` were found *not* to be declared flags and were
  replaced with `--tp-size` and `--attn-dp-size`. Endpoint names (`/health`,
  `/ready`, `/v1/chat/completions`, `/v1/models`) were checked against
  `python/sglang/srt/entrypoints/http_server.py`. Error strings quoted in the
  README were copied from `python/sglang/srt/utils/network.py:142` and
  `python/sglang/srt/entrypoints/http_server.py:3262` rather than invented.
- `/workshop/tools/run-precommit.sh` on every changed and added file — all hooks
  pass, including `check-shebang-scripts-are-executable` (the three `.sh` files
  carry mode 0755) and `codespell`.
- `json.load` on `docs/docs.json` after the navigation edit, and `git diff` to
  confirm the only change is the single added page entry.

### What was not run, and why

- **No Slurm.** This sandbox has no scheduler, so `sbatch`, `srun` and
  `scontrol` were stubbed. The scripts' control flow, guards and quoting are
  verified; their interaction with a real controller is not. In particular the
  one-task `srun` address probe inside an allocation, the `%t` output pattern
  and signal propagation through `srun` are reasoned from the Slurm interface
  and from `scripts/ci/slurm/launch_mi355x.sh`, not executed.
- **No GPU, and `sglang` is not installed.** Two CPUs and about 7 GB of RAM
  cannot host the package, let alone a model, so no server was launched and no
  flag was passed to a real parser. Flag names and semantics come from reading
  `arg_groups/fields/` and the argparse registration, not from `--help` output.
- **`sgl-eval` was not executed.** It is a pinned third-party dependency
  (`python/pyproject.toml:224`, `sgl-eval==0.1.3`) and is not installed here.
  The command form is copied verbatim from
  `docs/docs/developer_guide/contribution_guide.mdx:93` and
  `docs/docs/developer_guide/evaluating_new_models.mdx:30`.
- **No docs build.** `mint validate` and `mint broken-links` need the Mintlify
  CLI and network access. The navigation entry and the link targets were checked
  by hand against `docs/docs.json` and the files on disk.

### What a reviewer with a cluster should run

```bash
# Single node, one GPU
MODEL_PATH=Qwen/Qwen3-8B TP_SIZE=1 sbatch examples/slurm/serve_single_node.sh

# Two nodes of eight GPUs
MODEL_PATH=deepseek-ai/DeepSeek-R1 sbatch examples/slurm/serve_multi_node.sh
tail -f sglang-logs/*node0.out

# Batch evaluation; check `sacct -j <jobid> -o ExitCode` afterwards
MODEL_PATH=Qwen/Qwen3-8B sbatch examples/slurm/offline_eval.sh
```

Each needs its `#SBATCH --partition`, `--account` and `--gres` lines edited
first. Worth confirming specifically: that `--node-rank` differs per node in the
per-node logs, that the derived `DIST_PORT` is free, and that a job on a cluster
with several NICs still rendezvouses without `SGLANG_DIST_IFNAME`.

```bash
# Documentation checks, in docs/
mint validate
mint broken-links --check-anchors --check-redirects
```

## Risk, blast radius and rollback

**Blast radius.** Documentation and examples only. No Python, Rust, CUDA, CI
workflow or dependency pin is touched, so no hardware backend, model or serving
path is affected and nothing in CI exercises the changed files. The one change
with any reach is the `docs/docs.json` navigation entry: a typo there would fail
the Mintlify build, which is why the file was re-parsed as JSON and diffed after
editing.

**Residual risk.**

- The scripts cannot be executed against a real scheduler here. The highest
  remaining uncertainty is site-specific `srun` behaviour: whether a nested
  one-task step is permitted inside an allocation on a given configuration, and
  whether `--gres` inheritance by that step is what the site expects.
- `hostname --all-ip-addresses` returns addresses in no defined order on a
  multi-homed node. The script takes the first and rejects loopback, which is
  correct on single-fabric nodes and may pick the wrong NIC otherwise;
  `SGLANG_DIST_IFNAME` is the documented remedy and the README says when to
  reach for it.
- `sgl-eval`'s CLI is a third-party surface pinned at `0.1.3`. If it changes,
  `offline_eval.sh` and the two existing docs pages that use the same command
  all break together.
- Line numbers in the flag table drift when `arg_groups/fields/` is edited. The
  README states the field name next to each flag so a reader can re-grep.

**Rollback.** Revert the commit. `examples/slurm/` and
`docs/docs/references/multi_node_deployment/slurm.mdx` disappear, the
`docs/docs.json` entry and the `multi_node_index.mdx` bullet go with them, and
`multi_node.mdx` returns to its previous snippet. Nothing depends on these
files, so no follow-up is needed. To keep the new material but restore the old
snippet, revert only the `multi_node.mdx` hunk.

## References

- Upstream issue: [sgl-project/sglang#3244](https://github.com/sgl-project/sglang/issues/3244)
  — `[Feature] Add examples for running SGLang on Slurm`, labels `documentation`,
  `good first issue`, `help wanted`.
- Related issue: [sgl-project/sglang#3206](https://github.com/sgl-project/sglang/issues/3206)
  — `[Feature] Improve Multi-node recipe to run inference`, the source of the
  user-contributed two-node script and of the `c10d` timeout report.
- Related pull request: [sgl-project/sglang#29991](https://github.com/sgl-project/sglang/pull/29991)
  — an earlier attempt at the same issue, closed without merging.
- Repository precedent: `scripts/ci/slurm/launch_mi355x.sh`,
  `scripts/ci/slurm/launch_amd_ci_mi35x.sh`,
  `scripts/ci/slurm/amd_ci_job_mi35x.sh`.
- Flag definitions: `python/sglang/srt/arg_groups/fields/`,
  `python/sglang/srt/server_args.py`, `python/sglang/srt/arg_groups/arg_utils.py`,
  `python/sglang/srt/arg_groups/validation_hook.py`.
- Runtime behaviour: `python/sglang/srt/distributed/bootstrap.py`,
  `python/sglang/srt/entrypoints/engine.py`,
  `python/sglang/srt/entrypoints/http_server.py`,
  `python/sglang/srt/utils/network.py`.
- Conventions: `docs/AGENTS.md`,
  `docs/docs/developer_guide/contribution_guide.mdx`,
  `examples/monitoring/README.md`, `examples/runtime/README.md`.
- Repo skills: none applied. The skills library at `.agents/skills/` covers
  kernels, tests, environment variables and refactors; no skill covers
  documentation or examples.

## Files changed

| Path | Change |
| --- | --- |
| `examples/slurm/serve_single_node.sh` | New, mode 0755 |
| `examples/slurm/serve_multi_node.sh` | New, mode 0755 |
| `examples/slurm/offline_eval.sh` | New, mode 0755 |
| `examples/slurm/README.md` | New |
| `docs/docs/references/multi_node_deployment/slurm.mdx` | New |
| `docs/docs.json` | One navigation entry added |
| `docs/docs/references/multi_node_deployment/multi_node_index.mdx` | One bullet added |
| `docs/docs/references/multi_node_deployment/multi_node.mdx` | Snippet repaired, pointer added |
| `contrib-docs/issue-3244-slurm-examples/` | This doc section |
