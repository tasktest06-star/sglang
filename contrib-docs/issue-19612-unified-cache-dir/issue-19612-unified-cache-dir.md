# Unified JIT and precompilation cache directory

## Summary

Upstream issue [sgl-project/sglang#19612](https://github.com/sgl-project/sglang/issues/19612)
asked for one configurable root under which every JIT and precompilation cache
lives, so that an operator can place, warm, mount and clean compiled artifacts
in one place instead of chasing `TRITON_CACHE_DIR`, `TORCHINDUCTOR_CACHE_DIR`
and `SGLANG_DG_CACHE_DIR` separately. Most of that ask is already implemented on
`main`: `SGLANG_CACHE_DIR` is the root, `_default_cache_subdir()` derives
per-cache defaults from it, and `redirect_third_party_caches()` points the
third-party variables at it from `sglang/__init__.py`. This branch closes the one
cache that did not follow the root — the in-tree `sglang.kernels` JIT build cache
behind `SGLANG_JIT_CACHE_DIR`, whose default was a hardcoded `~/.cache/sglang/jit`
in two call sites — and adds the regression coverage and the documentation that
records the full current state.

| Field | Value |
|---|---|
| Issue | `[Feature] Unified JIT / Precompilation Cache Directory` |
| Upstream link | https://github.com/sgl-project/sglang/issues/19612 |
| Branch | `feat/issue-19612-unified-cache-dir` |
| Type | Fix |
| Affected modules | `sglang/srt/environ.py`, `sglang/kernels/jit/utils/compile/{cache,sailify}.py`, `docs/docs/references/environment_variables.mdx` |

## Background

### What a JIT cache is

SGLang does not ship a compiled binary for every kernel it can run. Several
compilers run at serving time, on the machine that will execute the kernel:

- **Triton** compiles `@triton.jit` Python kernels to PTX or GCN assembly the
  first time a given set of constexpr arguments is seen.
- **PyTorch Inductor** (`torch.compile`) generates C++ and Triton source for a
  captured FX graph, then compiles it.
- **DeepGEMM**, **TileLang**, **CuTe DSL** and SGLang's own `sglang.kernels` JIT
  each compile CUDA or HIP sources with `nvcc`, `hipcc` or `hgcc`.
- The **CUDA driver** itself JIT-compiles PTX to SASS when a binary has no cubin
  for the local architecture.

Each of these writes its output into a cache directory keyed by a content hash,
so the second process to need the same kernel loads a `.so` or a cubin instead of
running the compiler again. A cold cache costs real wall-clock time: a DeepGEMM
precompile pass is measured in minutes, and the `convrot_int8` JIT module takes
about a minute with `nvcc` on the machine
(`docs/docs/sglang-diffusion/quantization.mdx:460-463`).

### Why a `/tmp` default hurts on a shared cluster node

PyTorch Inductor's default cache directory is
`{tempfile.gettempdir()}/torchinductor_{username}`, computed in
`torch/_inductor/runtime/runtime_utils.py` (`cache_dir()`). On a shared node that
is a problem in three distinct ways:

1. **It is not persistent.** `/tmp` is frequently `tmpfs` (backed by RAM) or is
   cleaned between jobs, so every container start pays the compile again. On a
   node whose `/tmp` is `tmpfs`, the cache also competes with the host memory the
   KV pool is sized against.
2. **It is not shareable.** An operator who wants to bake a warm cache into an
   image, or mount one from a shared NVMe, has to know and mount each
   compiler's own directory separately.
3. **It is per-user but not per-job.** Two jobs from the same user on the same
   node write into the same `torchinductor_<user>` tree concurrently.

The same reasoning applies to Triton's own `~/.triton/cache` default: it is
persistent, but it sits outside any directory an operator would think to manage
as "the SGLang cache".

### What already exists on `main`

Three pieces are already in place and this branch builds on them rather than
replacing them:

- `SGLANG_CACHE_DIR` (`python/sglang/srt/environ.py:1730`) is the single root,
  defaulting to `~/.cache/sglang`.
- `_default_cache_subdir(name)` (`python/sglang/srt/environ.py:32-38`) returns
  `{SGLANG_CACHE_DIR}/name` and is passed as a *callable* default so that it is
  resolved on first read rather than at class-definition time. That matters
  because `SGLANG_CACHE_DIR` is declared further down the same class body, and
  because a test that overrides the root must see the derived values move.
- `third_party_cache_defaults()` and `redirect_third_party_caches()`
  (`python/sglang/srt/environ.py:3178-3209`) `setdefault` the upstream cache
  variables to subdirectories of the root. `python/sglang/__init__.py:11-15`
  calls the redirect at the top of the package `__init__`, before anything
  imports torch.

## Root cause and motivation

The issue's table of fragmentation is mostly historical now. What remained is
narrower, and it is the one item the last comment on the issue points at:

> Changed `SGLANG_JIT_CACHE_DIR` from `EnvStr(None)` to lazy default tracking
> `SGLANG_CACHE_DIR` […] Now all JIT/precompilation caches resolve under a
> single configurable root.

On `main`, `SGLANG_JIT_CACHE_DIR` was declared as `EnvStr(None)` and both of its
consumers substituted a literal `"~/.cache/sglang/jit"` when it read as unset.
That literal is correct only while `SGLANG_CACHE_DIR` is at its own default. Set
the root to anything else and the in-tree JIT cache stays behind:

```text
SGLANG_CACHE_DIR=/mnt/nvme0/sglang-cache

  deep_gemm  -> /mnt/nvme0/sglang-cache/deep_gemm
  cute_aot   -> /mnt/nvme0/sglang-cache/cute_aot
  triton     -> /mnt/nvme0/sglang-cache/triton
  inductor   -> /mnt/nvme0/sglang-cache/inductor
  jit        -> /home/<user>/.cache/sglang/jit     <-- stranded under the old root
```

That output is from running the real `environ.py` from `main` as a standalone
module (it imports only the standard library) with the old `cache_root()` body
alongside it. The practical consequences:

- An operator who mounts `SGLANG_CACHE_DIR` from a shared NVMe gets every cache
  on the fast disk except the `sglang.kernels` builds.
- A rootless container that redirects the root to a writable path still has the
  JIT cache pointing at a `$HOME` it may not be able to write. `scripts/ci/cuda/rootless_runtime_contract.py:31`
  works around exactly this by pinning `SGLANG_JIT_CACHE_DIR` explicitly next to
  the root, alongside `SGLANG_DG_CACHE_DIR` and `SGLANG_CUTE_AOT_CACHE_DIR`,
  which would not need pinning if they did not already derive.
- The default was written out twice, in two modules, so the two could drift.

### The Inductor-overwrites-Triton ordering hazard

The issue's sharpest complaint is this one:

> When PyTorch Inductor runs first, it can set `TRITON_CACHE_DIR` to its own
> subdir, so later Triton JIT (including allocator) writes under `/tmp`.

That mechanism is real and still present in PyTorch. `CachingAutotuner.__init__`
in `torch/_inductor/runtime/triton_heuristics.py` contains:

```python
if os.getenv("TRITON_CACHE_DIR") is None:
    os.environ["TRITON_CACHE_DIR"] = os.path.join(
        cache_dir(),
        "triton",
        str(self.triton_meta.get("device", 0)),
    )
```

`cache_dir()` is the Inductor root, so an unset `TRITON_CACHE_DIR` becomes
`/tmp/torchinductor_<user>/triton/<device>` the moment the first autotuner is
constructed, and every later direct `@triton.jit` compile in the process follows
it there.

**The hazard is no longer reachable from any in-tree entry path.** The guard is
ordering, not detection: `redirect_third_party_caches()` runs at
`python/sglang/__init__.py:15`, which Python executes to completion before any
`sglang.*` submodule, so `TRITON_CACHE_DIR` is already non-`None` before torch is
even imported. The `os.getenv(...) is None` test above then never fires. The
residual exposure is a process that resolves an Inductor cache directory *before*
its first `import sglang` — for instance a benchmark script that compiles a model
with `torch.compile` and only then imports SGLang. `redirect_third_party_caches()`
documents that residue in its own docstring ("Must be called early").

### Deliberate non-changes

Two further gaps are real but are not touched here, because fixing them would
move an existing deployment's cache without warning. They are recorded in the
table below and in "Behavioural contract".

- `SGLANG_CACHE_DIR` does not honour `XDG_CACHE_HOME`, although the issue asked
  for "`~/.cache/sglang` (or `$XDG_CACHE_HOME/sglang` when set)". The diffusion
  registry does honour it (`python/sglang/multimodal_gen/envs.py:176-180`), so
  the two halves of the tree disagree.
- `TVM_FFI_CACHE_DIR` is absent from `third_party_cache_defaults()` even though
  `apache-tvm-ffi` is a hard dependency (`python/pyproject.toml:27`), the CuTe
  AOT loader uses it (`python/sglang/kernels/jit/cute_aot_cache.py:70-72`), and
  CI already pins it under the sglang root
  (`scripts/ci/cuda/rootless_runtime_contract.py:35`).

## Current state: every cache root the runtime writes to

"Derives from `SGLANG_CACHE_DIR`" means the default moves when you set the root.
"Can land in `/tmp`" is about the default actually used by an SGLang process, not
about the upstream library's default in isolation.

| # | Cache | Controlled by | Default path | Derives from `SGLANG_CACHE_DIR`? | Can land in `/tmp`? | Evidence |
|---|---|---|---|---|---|---|
| 1 | `sglang.kernels` JIT builds | `SGLANG_JIT_CACHE_DIR` | `{SGLANG_CACHE_DIR}/jit` | Yes — **changed on this branch** (was a hardcoded `~/.cache/sglang/jit`) | No | `python/sglang/srt/environ.py:1745`, `python/sglang/kernels/jit/utils/compile/cache.py:324-337` |
| 2 | PPU sailify source mirror | `SGLANG_JIT_CACHE_DIR` | `{SGLANG_CACHE_DIR}/jit/sailified` | Yes — **changed on this branch** | No | `python/sglang/kernels/jit/utils/compile/sailify.py:80-88` |
| 3 | Triton JIT | `TRITON_CACHE_DIR` | `{SGLANG_CACHE_DIR}/triton` | Yes, via `setdefault` | Only if Inductor resolved it before `import sglang` | `python/sglang/srt/environ.py:3181`, `python/sglang/__init__.py:15` |
| 4 | PyTorch Inductor | `TORCHINDUCTOR_CACHE_DIR` | `{SGLANG_CACHE_DIR}/inductor` (torch's own default is `/tmp/torchinductor_<user>`) | Yes, via `setdefault` | Only if resolved before `import sglang` | `python/sglang/srt/environ.py:3182` |
| 5 | CUDA driver PTX JIT | `CUDA_CACHE_PATH` | `{SGLANG_CACHE_DIR}/nv` | Yes, via `setdefault` | No | `python/sglang/srt/environ.py:3183` |
| 6 | TileLang | `TILELANG_CACHE_DIR` | `{SGLANG_CACHE_DIR}/tilelang` | Yes, via `setdefault` | No | `python/sglang/srt/environ.py:3187` |
| 7 | Humming | `HUMMING_CACHE_DIR`, `HUMMING_TMP_DIR` | `{SGLANG_CACHE_DIR}/humming/{cache,tmp}` | Yes, via `setdefault` | No | `python/sglang/srt/environ.py:3188-3189` |
| 8 | FlashInfer JIT workspace | `FLASHINFER_WORKSPACE_BASE` | `{SGLANG_CACHE_DIR}` (FlashInfer appends `.cache/flashinfer` itself) | Yes, via `setdefault` | No | `python/sglang/srt/environ.py:3190-3192` |
| 9 | DeepGEMM JIT | `SGLANG_DG_CACHE_DIR`, exported as `DG_JIT_CACHE_DIR` | `{SGLANG_CACHE_DIR}/deep_gemm` | Yes | No | `python/sglang/srt/environ.py:1718`, `python/sglang/srt/layers/deep_gemm_wrapper/compile_utils.py:56-58` |
| 10 | CuTe DSL AOT objects | `SGLANG_CUTE_AOT_CACHE_DIR` (`""` keeps compilation process-local) | `{SGLANG_CACHE_DIR}/cute_aot` | Yes | No | `python/sglang/srt/environ.py:1734`, `python/sglang/kernels/jit/cute_aot_cache.py:409-421` |
| 11 | `SGLangBackend` `torch.compile` cache | none (derived); re-points variables 3 and 4 into itself | `{SGLANG_CACHE_DIR}/torch_compile_cache/<hash>/rank_<r>_<dp>/<model_tag>/{inductor,triton}_cache` | Yes | No | `python/sglang/srt/compilation/backend.py:408-421`, `python/sglang/srt/compilation/compiler_interface.py:196-201` |
| 12 | FlashInfer autotune results | `SGLANG_FLASHINFER_AUTOTUNE_CACHE` (on/off only) | `{SGLANG_CACHE_DIR}/flashinfer/autotune/...` | Yes | No | `python/sglang/srt/model_executor/runner/flashinfer_autotune.py:233-239`, `:326-332` |
| 13 | FlashAttention-3 kernels-hub lockfile | none | `{SGLANG_CACHE_DIR}/kernels.lock` | Yes | No | `python/sglang/kernels/ops/attention/flash_attention_v3.py:42-44` |
| 14 | Rust extension builds | `cache_dir` argument | `{SGLANG_CACHE_DIR}/rust_extensions` | Yes | No | `python/sglang/srt/rust_extensions/loader.py:388-392` |
| 15 | GPU P2P access probe | none | `{SGLANG_CACHE_DIR}/gpu_p2p_access_cache_for_<devices>.json` | Yes | No | `python/sglang/srt/distributed/device_communicators/custom_all_reduce_utils.py:269-273` |
| 16 | Paged-experts disk tier | none | `{SGLANG_CACHE_DIR}/paged_experts` | Yes | No | `python/sglang/srt/layers/moe/paged_experts/expert_cache.py:110` |
| 17 | Qwen4 PLE file table | `SGLANG_QWEN4_PLE_FILE_DIR` | `{SGLANG_CACHE_DIR}/ple` | Yes | No | `python/sglang/srt/environ.py:373` |
| 18 | Diffusion `torch.compile` cache | `SGLANG_DIFFUSION_CACHE_ROOT` | `{XDG_CACHE_HOME or ~/.cache}/sgl_diffusion/torch_compile_cache/{inductor,triton}` | **No** — separate root | No | `python/sglang/multimodal_gen/envs.py:222-228`, `python/sglang/multimodal_gen/runtime/managers/gpu_worker.py:379-411` |
| 19 | Diffusion host spill | `SGLANG_DIFFUSION_HOST_SPILL_DIR` | `~/.cache/sglang/diffusion/host_spill` (a literal, not derived) | **No** | No | `python/sglang/multimodal_gen/envs.py:300-303` |
| 20 | tvm-ffi JIT | `TVM_FFI_CACHE_DIR` | tvm-ffi's own default; SGLang does not set it | **No** | Not verified | absent from `python/sglang/srt/environ.py:3178-3193`; pinned by `scripts/ci/cuda/rootless_runtime_contract.py:35` |

Out of scope, listed so the table is not read as exhaustive over all `/tmp`
defaults: `SGLANG_TORCH_PROFILER_DIR` (`python/sglang/srt/environ.py:559`) and
`SGLANG_EXPERT_DISTRIBUTION_RECORDER_DIR` (`:1668`) both default to `/tmp`, but
they hold diagnostic output rather than compiled artifacts, so the issue's
reasoning about reuse and persistence does not apply to them.

### The variables the issue speculated about

The issue proposes `SGLANG_TRITON_CACHE_DIR` and `SGLANG_TORCHINDUCTOR_CACHE_DIR`
"if implemented", and a new `SGLANG_JIT_CACHE_ROOT`. None of the three exists,
and none should be added:

- `.agents/skills/env-var-conventions/SKILL.md` Rule 1 keeps upstream-owned
  variables under their upstream prefix. `third_party_cache_defaults()` sets
  `TRITON_CACHE_DIR` and `TORCHINDUCTOR_CACHE_DIR` directly, which is both the
  shorter path and the only one the upstream library actually reads. A parallel
  `SGLANG_TRITON_CACHE_DIR` would need forwarding code and would give two
  answers to one question.
- `SGLANG_JIT_CACHE_ROOT` would duplicate `SGLANG_CACHE_DIR`. The brief for this
  branch and the skill agree: reuse the existing root.

### Which entry paths apply the settings

The issue claims the redirect is applied in "engine, gRPC launcher, scheduler
process" only, and that "custom/PD launchers may not set it". That is no longer
true, and the reason is structural rather than a list of call sites: the only
producer of these variables is `redirect_third_party_caches()`, and it is called
from `python/sglang/__init__.py:15`, the body of the package `__init__`. `sglang`
is a regular package with a non-empty `__init__.py`, while `sglang/srt/` and
`sglang/multimodal_gen/tools/` are namespace subdirectories under it, so Python
executes that `__init__` to completion before any `sglang.*` submodule. Every
`python -m sglang.<anything>`, every `import sglang.<anything>` and every console
script therefore runs the redirect before the importing module's own body, which
means a module-scope `import torch` above a `from sglang...` line in a package
module cannot invert the order.

An audit of the whole tree found no serving entry path that skips it:

- Console scripts `sglang` and `killall_sglang` (`python/pyproject.toml:249-250`)
  dispatch through `sglang.cli.*`.
- Worker processes are started with a `sglang.*` function as the target — the
  scheduler, DP controller and detokenizers at
  `python/sglang/srt/entrypoints/engine.py:960`, `:1000` and `:1114`; the
  scheduler under DP at `python/sglang/srt/managers/data_parallel_controller.py:853`;
  the PD encoder at `python/sglang/srt/disaggregation/encoder/runtime.py:1791`;
  the diffusion `gpu_worker` at
  `python/sglang/multimodal_gen/runtime/launch_server.py:185`. A `spawn` child
  re-imports a `sglang.` module and so runs the redirect itself; a `fork` child
  inherits the already-set variables.
- Ray actors (`python/sglang/srt/ray/scheduler_actor.py:30`) matter most here,
  because a Ray worker started independently of the launcher inherits no
  environment. Its actor module is `sglang.srt.ray.*`, so it runs the redirect
  in-process.

Three classes of process do *not* run it, and none of them is a serving path:

1. **Raw-file-path children of an already-redirected parent.** The P2P
   capability probe re-executes its own file
   (`python/sglang/srt/distributed/device_communicators/custom_all_reduce_utils.py:311`),
   and that file imports torch at `:18-20` before its first `sglang` import at
   `:23`. The NPU profile analyser deliberately spawns an SGLang-free child
   (`python/sglang/srt/observability/profile_analysis_npu.py:180-187`). Both
   inherit the parent's environment — neither passes `env=` — and importing
   torch resolves none of the seven keys on its own, so the outcome is correct.
   Their coverage rests on inheritance rather than on an in-process call.
2. **AOT wheel builds.** `python/sglang/kernels/aot/setup_rocm.py`,
   `setup_musa.py`, `setup_sail.py` and `setup_metal.py` import torch and drive
   hipcc, mcc, nvcc or the MLX extension builder with no `sglang` import
   anywhere, and `python/sglang/kernels/aot/pyproject.toml` builds through
   `scikit_build_core` in an isolated PEP 517 environment. These are build-time,
   not serve-time: they produce a wheel rather than populating a serving cache.
3. **`import sgl_kernel` in a non-SGLang host**, which can trigger driver PTX JIT
   against an unredirected `CUDA_CACHE_PATH`. Same reasoning — not a serving
   path.

No change is made for any of the three. Putting the redirect inside the AOT setup
scripts would make a build script depend on the runtime package, and the other
two are correct through inheritance today.

## Code walkthrough — before

### `python/sglang/srt/environ.py:1742-1744` (on `main`)

```python
    # JIT kernel build cache. None = unset, resolving to ~/.cache/sglang/jit;
    # point it at a persistent mount to share builds across CI jobs.
    SGLANG_JIT_CACHE_DIR = EnvStr(None)
```

`EnvStr(None)` makes `.get()` return `None` when the variable is unset, which
pushes the whole question of "what is the default" out to the call sites. Compare
the two neighbours that got this right —
`SGLANG_DG_CACHE_DIR = EnvStr(lambda: _default_cache_subdir("deep_gemm"))` at
line 1718 and `SGLANG_CUTE_AOT_CACHE_DIR = EnvStr(lambda: _default_cache_subdir("cute_aot"))`
at line 1734.

### `python/sglang/kernels/jit/utils/compile/cache.py:324-326` (on `main`)

```python
def cache_root() -> pathlib.Path:
    configured = envs.SGLANG_JIT_CACHE_DIR.get() or "~/.cache/sglang/jit"
    return pathlib.Path(configured).expanduser()
```

The `or "~/.cache/sglang/jit"` is the bug. It reproduces the *value* of
`SGLANG_CACHE_DIR`'s default rather than reading the variable, so it cannot
follow the root.

### `python/sglang/kernels/jit/utils/compile/sailify.py:81-83` (on `main`)

```python
def _sailify_root() -> pathlib.Path:
    configured = envs.SGLANG_JIT_CACHE_DIR.get() or "~/.cache/sglang/jit"
    return pathlib.Path(configured).expanduser() / "sailified"
```

The same two lines again, in a second module. The PPU source mirror has to sit
under the same root as the builds whose keys depend on it, so the duplication is
also a correctness coupling waiting to break.

## Code walkthrough — after

### `python/sglang/srt/environ.py:1742-1745`

```python
    # JIT kernel build cache. Resolved lazily so it tracks SGLANG_CACHE_DIR, the
    # one root an operator moves to relocate every compiled-kernel cache at once;
    # point it at a persistent mount to share builds across CI jobs.
    SGLANG_JIT_CACHE_DIR = EnvStr(lambda: _default_cache_subdir("jit"))
```

The callable default is the mechanism the file already uses for this exact
purpose, and the comment at `environ.py:32-38` explains why it must be callable:
`SGLANG_CACHE_DIR` is declared later in the same class body, and resolving late
is what lets a test override the root and see the derived value move. No new
variable, no new helper, no alias — the descriptor keeps its name, so
`.agents/skills/env-var-conventions/SKILL.md` Rule 5 (renames need
`*WithAlias`, removals need `_DEPRECATED_ENVS`) does not come into play.

### `python/sglang/kernels/jit/utils/compile/cache.py:324-337`

```python
def cache_root() -> pathlib.Path:
    """Where published builds live: ``SGLANG_JIT_CACHE_DIR``.

    Unset, that resolves to ``{SGLANG_CACHE_DIR}/jit``, so moving
    SGLANG_CACHE_DIR moves this cache along with the Triton, Inductor,
    DeepGEMM and CuTe AOT ones rather than stranding builds under the old
    root. An explicitly empty value counts as unset -- an EnvStr keeps ``""``
    as a value, and ``pathlib.Path("")`` would scatter build directories
    across whatever each process happened to chdir to.
    """
    configured = envs.SGLANG_JIT_CACHE_DIR.get()
    if not configured:
        configured = os.path.join(envs.SGLANG_CACHE_DIR.get(), "jit")
    return pathlib.Path(configured).expanduser()
```

The explicit empty-string branch replaces the old `or` fallback rather than
dropping it. `EnvStr` sets `_empty_is_unset = False`
(`python/sglang/srt/environ.py:167-168`), so `SGLANG_JIT_CACHE_DIR=""` reads back
as `""` and not as the default — the repo relies on that for
`SGLANG_CUTE_AOT_CACHE_DIR`, where `""` means "keep compilation process-local".
Without the branch, an empty value would make `cache_root()` return
`pathlib.Path(".")` and publish build directories into whatever each process's
working directory happened to be. Keeping the old `or`-fallback semantics means
no shell that clears the variable changes behaviour.

### `python/sglang/kernels/jit/utils/compile/sailify.py:80-88`

```python
def _sailify_root() -> pathlib.Path:
    # Imported lazily for the same reason as in _mirror_digest below: cache
    # imports this module for the environment fingerprint, so a top-level
    # import would be circular. Reusing cache_root keeps the mirror under the
    # same JIT cache root the builds themselves use, including when
    # SGLANG_CACHE_DIR moves that root.
    from sglang.kernels.jit.utils.compile.cache import cache_root

    return cache_root() / "sailified"
```

Delegating removes the duplicate literal instead of updating it twice. The lazy
import is not new machinery: `_mirror_digest` at
`python/sglang/kernels/jit/utils/compile/sailify.py:150` already imports
`cache` inside the function body for the same cycle, and the comment points at
it. `from sglang.srt.environ import envs` was dropped from the module's imports
because `_sailify_root` was its only user.

### Documentation

`docs/docs/references/environment_variables.mdx:27` previously listed only
Triton, Inductor, FlashInfer, the CUDA driver and DeepGEMM as rooted under
`SGLANG_CACHE_DIR`. It now also names TileLang, the CuTe AOT objects and the JIT
builds, and states that the third-party variables are set at `import sglang`
time — which is the sentence an operator needs to understand why
Inductor cannot claim `TRITON_CACHE_DIR` first. `SGLANG_JIT_CACHE_DIR` gained a
row of its own at line 34; it was previously documented nowhere but a diffusion
quantization page, whose stale `~/.cache/sglang/jit` default is corrected to
`{SGLANG_CACHE_DIR}/jit`.

## Flowcharts

### Diagram 1 — every cache root and the variable that controls it

```mermaid
flowchart TD
    ROOT["SGLANG_CACHE_DIR<br/>default ~/.cache/sglang<br/>environ.py:1730"]

    ROOT --> HELPER["_default_cache_subdir(name)<br/>environ.py:32-38<br/>callable env defaults"]
    ROOT --> TPD["third_party_cache_defaults()<br/>environ.py:3178-3192<br/>os.environ.setdefault"]
    ROOT --> DIRECT["read directly via envs.SGLANG_CACHE_DIR.get()"]

    HELPER --> JIT["SGLANG_JIT_CACHE_DIR<br/>{root}/jit"]
    HELPER --> DG["SGLANG_DG_CACHE_DIR<br/>{root}/deep_gemm"]
    HELPER --> CUTE["SGLANG_CUTE_AOT_CACHE_DIR<br/>{root}/cute_aot"]
    HELPER --> PLE["SGLANG_QWEN4_PLE_FILE_DIR<br/>{root}/ple"]

    TPD --> TRITON["TRITON_CACHE_DIR<br/>{root}/triton"]
    TPD --> IND["TORCHINDUCTOR_CACHE_DIR<br/>{root}/inductor"]
    TPD --> NV["CUDA_CACHE_PATH<br/>{root}/nv"]
    TPD --> TL["TILELANG_CACHE_DIR<br/>{root}/tilelang"]
    TPD --> HUM["HUMMING_CACHE_DIR / HUMMING_TMP_DIR<br/>{root}/humming/*"]
    TPD --> FIW["FLASHINFER_WORKSPACE_BASE<br/>{root}, FlashInfer appends .cache/flashinfer"]

    DIRECT --> TC["torch_compile_cache/&lt;hash&gt;/rank_*<br/>backend.py:408-421"]
    DIRECT --> FIA["flashinfer/autotune/...<br/>flashinfer_autotune.py:233"]
    DIRECT --> FA3["kernels.lock<br/>flash_attention_v3.py:42"]
    DIRECT --> RUST["rust_extensions/<br/>rust_extensions/loader.py:388"]
    DIRECT --> P2P["gpu_p2p_access_cache_for_*.json<br/>custom_all_reduce_utils.py:269"]
    DIRECT --> PE["paged_experts/<br/>expert_cache.py:110"]

    JIT --> FS[("filesystem under SGLANG_CACHE_DIR")]
    DG --> FS
    CUTE --> FS
    PLE --> FS
    TRITON --> FS
    IND --> FS
    NV --> FS
    TL --> FS
    HUM --> FS
    FIW --> FS
    TC --> FS
    FIA --> FS
    FA3 --> FS
    RUST --> FS
    P2P --> FS
    PE --> FS

    DROOT["SGLANG_DIFFUSION_CACHE_ROOT<br/>default {XDG_CACHE_HOME or ~/.cache}/sgl_diffusion<br/>multimodal_gen/envs.py:225"]
    DROOT --> DTC["torch_compile_cache/{inductor,triton}<br/>gpu_worker.py:379-411"]
    DTC --> DFS[("filesystem under SGLANG_DIFFUSION_CACHE_ROOT<br/>a second root, not derived")]

    TVM["TVM_FFI_CACHE_DIR<br/>never set by sglang"] --> TFS[("tvm-ffi's own default<br/>not verified here")]
```

Reading it: there is one root with three mechanisms hanging off it. A per-cache
`SGLANG_*` variable gets a callable default through `_default_cache_subdir`; an
upstream variable gets a `setdefault` through `third_party_cache_defaults()`; and
a path with no variable of its own is joined against the root at its call site.
Everything in the top two thirds of the diagram lands under one directory tree an
operator can mount, warm or delete as a unit. Two things do not: the diffusion
tree, which has its own root by design, and `TVM_FFI_CACHE_DIR`, which SGLang
never sets. Before this branch, `SGLANG_JIT_CACHE_DIR` hung off the fourth,
unlabelled mechanism — a string literal — and so did not move with the root.

### Diagram 2 — the Inductor/Triton ordering hazard, before and after

```mermaid
flowchart TB
    subgraph BEFORE["Before the redirect existed (the state the issue describes)"]
        direction TB
        B1["process starts, TRITON_CACHE_DIR unset"]
        B2["torch.compile runs on the first batch"]
        B3["Inductor cache_dir()<br/>TORCHINDUCTOR_CACHE_DIR unset<br/>-> /tmp/torchinductor_&lt;user&gt;"]
        B4["CachingAutotuner.__init__<br/>sees TRITON_CACHE_DIR is None<br/>-> sets it under the Inductor root"]
        B5[("/tmp/torchinductor_&lt;user&gt;/triton/0")]
        B6["later direct @triton.jit compiles<br/>(allocator, MoE kernels)"]
        B1 --> B2 --> B3 --> B4 --> B5
        B6 --> B5
    end

    subgraph AFTER["After #32434, on main today"]
        direction TB
        A1["import sglang<br/>__init__.py:15"]
        A2["redirect_third_party_caches()<br/>setdefault TRITON_CACHE_DIR,<br/>TORCHINDUCTOR_CACHE_DIR, ...<br/>environ.py:3196-3209"]
        A3["import torch (first time, afterwards)"]
        A4["torch.compile runs on the first batch"]
        A5["Inductor cache_dir()<br/>TORCHINDUCTOR_CACHE_DIR already set<br/>-> {SGLANG_CACHE_DIR}/inductor"]
        A6["CachingAutotuner.__init__<br/>TRITON_CACHE_DIR is not None<br/>-> leaves it alone"]
        A7[("{SGLANG_CACHE_DIR}/triton")]
        A8["later direct @triton.jit compiles"]
        A1 --> A2 --> A3 --> A4 --> A5 --> A6 --> A7
        A8 --> A7
    end
```

Reading it: the fix is ordering, not detection. Nothing inspects or repairs a bad
`TRITON_CACHE_DIR`; SGLang simply claims the variable before torch can be
imported, and Inductor's `if os.getenv("TRITON_CACHE_DIR") is None` then never
fires. Because the claim happens in the package `__init__`, every entry path gets
it for free — there is no per-launcher call to forget. The one path still exposed
is a process that compiles with Inductor *before* its first `import sglang`,
which no in-tree entry point does.

### Diagram 3 — what this branch changes

```mermaid
flowchart LR
    subgraph B["Before"]
        direction TB
        BR["SGLANG_CACHE_DIR<br/>= /mnt/nvme0/sglang-cache"]
        BE["SGLANG_JIT_CACHE_DIR<br/>= EnvStr(None) -> .get() is None"]
        BC["cache.py: or '~/.cache/sglang/jit'"]
        BS["sailify.py: or '~/.cache/sglang/jit'"]
        BO[("/home/&lt;user&gt;/.cache/sglang/jit<br/>stranded under the old root")]
        BR -.->|"no edge"| BE
        BE --> BC --> BO
        BE --> BS --> BO
    end

    subgraph A["After"]
        direction TB
        AR["SGLANG_CACHE_DIR<br/>= /mnt/nvme0/sglang-cache"]
        AE["SGLANG_JIT_CACHE_DIR<br/>= EnvStr(lambda: _default_cache_subdir('jit'))"]
        AC["cache.py: cache_root()"]
        AS["sailify.py: cache_root() / 'sailified'"]
        AO[("/mnt/nvme0/sglang-cache/jit")]
        AR --> AE --> AC --> AO
        AE --> AS --> AO
    end
```

Reading it: the dotted "no edge" is the whole defect. On the left the root and
the JIT cache are unconnected, and two modules each spell the old default out by
hand. On the right there is a single path from the root to the directory, and
`sailify` reads it through `cache_root()` instead of repeating it.

## Behavioural contract

What you may rely on after this change:

- With no cache variables set, every path in rows 1-17 of the table resolves
  under `~/.cache/sglang`, byte-for-byte as before. The new default for
  `SGLANG_JIT_CACHE_DIR` equals the literal it replaced whenever
  `SGLANG_CACHE_DIR` is at its own default, so a deployment that does not set the
  root sees no path change and keeps its warm cache.
- Setting `SGLANG_CACHE_DIR` now moves the `sglang.kernels` JIT cache along with
  the others. This *is* a behaviour change for a deployment that sets the root:
  its JIT builds move from `~/.cache/sglang/jit` to `{root}/jit` and the first
  run after the upgrade recompiles. That is the behaviour the issue asked for,
  and it is requested explicitly by setting the root; copying the old directory
  across avoids the recompile.
- An explicit `SGLANG_JIT_CACHE_DIR` still wins over the root, exactly as
  before.
- `SGLANG_JIT_CACHE_DIR=""` still means "use the default", as it did through the
  old `or` fallback.
- `envs.SGLANG_JIT_CACHE_DIR.get()` no longer returns `None`. Nothing in the tree
  depended on that; the two call sites changed here were the only readers.
- `envs.SGLANG_JIT_CACHE_DIR.is_set()` is unchanged — it reads `os.environ`, not
  the default.

Intentionally left unchanged:

- `SGLANG_CACHE_DIR` does not honour `XDG_CACHE_HOME`. Adding it would silently
  relocate the whole cache tree for anyone who has that variable exported, which
  on many desktop and CI images is everyone. If the project wants it, it belongs
  in its own change with its own release note.
- `TVM_FFI_CACHE_DIR` is still not in `third_party_cache_defaults()`. Adding it
  would move the tvm-ffi cache, and this sandbox has no `tvm_ffi` installed to
  confirm whether the variable names a cache root or a base directory the way
  `FLASHINFER_WORKSPACE_BASE` does. `TODO: confirm tvm-ffi's own default and
  whether TVM_FFI_CACHE_DIR is a root or a base before adding it.`
- The diffusion tree keeps `SGLANG_DIFFUSION_CACHE_ROOT` as a second root, and
  `_configure_persistent_torch_compile_cache()`
  (`python/sglang/multimodal_gen/runtime/managers/gpu_worker.py:379-411`) keeps
  re-pointing `TRITON_CACHE_DIR` and `TORCHINDUCTOR_CACHE_DIR` into it. Its guard
  already does the right thing in the dangerous direction: it replaces a value
  under `tempfile.gettempdir()` and preserves an explicit non-ephemeral one.
- `SGLangBackend` keeps overwriting `TORCHINDUCTOR_CACHE_DIR` and
  `TRITON_CACHE_DIR` unconditionally in `initialize_cache()`
  (`python/sglang/srt/compilation/compiler_interface.py:184-201`). It points them
  into its own hash-keyed directory under `SGLANG_CACHE_DIR` so the whole
  directory can be copied to another machine, which is a deliberate design and
  stays inside the unified root.
- No new environment variable, no rename and no deprecation. Per
  `.agents/skills/env-var-conventions/SKILL.md`, `SGLANG_JIT_CACHE_ROOT`,
  `SGLANG_TRITON_CACHE_DIR` and `SGLANG_TORCHINDUCTOR_CACHE_DIR` are not added.

## Testing and verification

### What was run

- `/workshop/tools/run-precommit.sh` over all seven changed files: every hook
  passed or was legitimately skipped for lack of a matching file type. No hook
  rewrote a file.
- `python3.13 -m compileall -q` over all five changed Python files: clean.
- A standalone resolution check. `python/sglang/srt/environ.py` imports only the
  standard library, so it loads with
  `importlib.util.spec_from_file_location` without pulling in the rest of
  SGLang. Loading the file from `main` and from this branch side by side, with
  the respective `cache_root()` bodies, reproduces the stranded path before and
  the derived path after, and confirms that every value returned by
  `third_party_cache_defaults()` is the overridden root or a path under it.
- A static audit of every process entry point in the tree — `[project.scripts]`
  in all five `pyproject.toml` files, every non-test `if __name__ == "__main__"`
  block under `python/sglang/`, every `Process`/`Popen`/`runpy`/Ray-actor
  launch, and every `python -m` command documented under `docs/` — against the
  `sglang/__init__.py` redirect. The result is in "Which entry paths apply the
  settings" above. This was a read of import order and launch mechanics, not an
  execution.

### What was not run, and why

The sandbox has two CPUs, no GPU, and no installed `sglang`; the default
interpreter is Python 3.9 while the package requires 3.11 or newer. **The test
suite was not executed.** A reviewer with a working CPU environment should run:

```bash
pytest test/registered/unit/test_environ.py -v
pytest test/registered/unit/kernels/test_jit_cache.py -v
```

Neither file needs a GPU. On a machine with a CUDA or PPU toolchain, a real
`load_jit` of any module is the end-to-end check that builds land under the new
root:

```bash
SGLANG_CACHE_DIR=/mnt/nvme0/sglang-cache \
  python -c "from sglang.kernels.jit.utils.compile.cache import cache_root; print(cache_root())"
# expect /mnt/nvme0/sglang-cache/jit
```

### Coverage added

`test/registered/unit/test_environ.py` gains `TestUnifiedCacheRoot`, which is
where the root-level invariants belong because that file already covers
`environ.py` and is already registered for CPU CI
(`register_cpu_ci(est_time=15, suite="base-a-test-cpu")`):

| Test | Asserts |
|---|---|
| `test_defaults_resolve_under_the_default_root` | with nothing set, all four derived variables resolve to `{~/.cache/sglang}/<subdir>` |
| `test_moving_the_root_moves_every_cache_dir` | overriding `SGLANG_CACHE_DIR` moves all four together |
| `test_an_explicit_per_cache_dir_still_wins` | a per-cache override beats the root |
| `test_third_party_cache_defaults_stay_under_the_root` | every value from `third_party_cache_defaults()` is the root or under it, and `TRITON_CACHE_DIR` / `TORCHINDUCTOR_CACHE_DIR` are both present |
| `test_redirect_claims_an_unset_variable_but_keeps_an_explicit_one` | `redirect_third_party_caches()` preserves an operator's explicit `TRITON_CACHE_DIR` and claims an unset `TORCHINDUCTOR_CACHE_DIR` — the `setdefault` semantics the ordering fix depends on |

`test/registered/unit/kernels/test_jit_cache.py` gains three functions in a new
"Cache root" section, covering `cache_root()` and `_sailify_root()` themselves:
tracking the root when unset, an explicit override winning, and the empty-string
branch resolving to the default rather than to `pathlib.Path(".")`.

Two conventions in `test/registered/unit/README.md` are followed loosely and on
purpose, both noted in the test source:

- `TestUnifiedCacheRoot` subclasses `unittest.TestCase`, not `CustomTestCase`,
  matching the three classes already in `test_environ.py`. `CustomTestCase`
  comes from `sglang.test.test_utils`, which imports torch
  (`python/sglang/test/test_utils.py:34`); pulling that into the one test file
  that exercises a deliberately stdlib-only module would cost the file that
  property, and there is nothing to retry in a deterministic path assertion.
- The new tests in `test_jit_cache.py` are pytest functions with a
  `pytest.main` `__main__` block, matching that file.

Both files already carry `register_cpu_ci(...)` and a `__main__` block, so the
new tests are registered and runnable as-is.

### Where `monkeypatch` is used instead of `override`

`.agents/skills/env-var-conventions/SKILL.md` Rule 3 requires
`envs.X.override(...)` rather than raw `os.environ` writes in tests, and that is
what every *set* in the new tests uses. `override` cannot express "unset",
though, so the two tests that need an absent variable use
`monkeypatch.delenv(..., raising=False)` and `patch.dict(os.environ)`
respectively; both restore the environment exactly, and the latter is already the
idiom in `test_environ.py` (`test_remaining_nv_mega_children_follow_master`).

## Risk, blast radius and rollback

**Blast radius.** Every deployment that compiles a `sglang.kernels` JIT module,
which means every accelerator, because the cache layer is hardware-agnostic. The
change affects only *where* that cache is written. No kernel code, no cache key
and no build flag changes, so a cache entry built before this change is still a
valid hit afterwards at its new path.
The PPU `sailified` mirror moves with the builds it keys, which is the same
directory relationship as before.

**The one behavioural risk** is the recompile described under "Behavioural
contract": a deployment that sets `SGLANG_CACHE_DIR` and relies on a warm JIT
cache at `~/.cache/sglang/jit` recompiles once after the upgrade. The mitigation
is a `mv ~/.cache/sglang/jit "$SGLANG_CACHE_DIR/jit"`, and the alternative —
leaving the cache stranded — is the defect. A deployment that does not set
`SGLANG_CACHE_DIR` is unaffected.

**Import risk.** `sailify._sailify_root()` now imports `cache` lazily. A
top-level import would be circular (`cache` imports `sailify` for the
environment fingerprint at `cache.py:252-254`), which is why the import sits
inside the function, as it already does in `_mirror_digest`. The test file
imports both modules at top level, so a reintroduced cycle fails collection
rather than a GPU run.

**Not verified.** Nothing here was executed against a GPU, a real compiler, or an
installed `sglang`. The PPU `sailify` path in particular has no CPU-only
coverage beyond the new path assertion.

**Rollback.** Revert the commit. The three code hunks are independent of each
other only in the sense that reverting `environ.py` alone would restore the
stranded behaviour while leaving `cache_root()` reading a now-`None` value
through the `if not configured` branch — which still resolves correctly, so a
partial revert degrades to correct-but-redundant rather than broken. Reverting
all of it restores `main`'s behaviour exactly.

## References

- Upstream issue: [sgl-project/sglang#19612](https://github.com/sgl-project/sglang/issues/19612)
- Earlier attempts referenced from the issue thread: PR #19629 (abandoned with
  conflicts), PR #44068 (`fix(environ): align SGLANG_JIT_CACHE_DIR default with
  SGLANG_CACHE_DIR`), and PR #32434, which the fourth comment credits with
  delivering `third_party_cache_defaults()` / `redirect_third_party_caches()`.
- Repo skill followed: `.agents/skills/env-var-conventions/SKILL.md` (Rules 1,
  2, 3, 4, 5 and the Rule 1 decision table on upstream-prefixed variables).
- Test placement: `test/registered/unit/README.md`.
- Files changed:
  - `python/sglang/srt/environ.py`
  - `python/sglang/kernels/jit/utils/compile/cache.py`
  - `python/sglang/kernels/jit/utils/compile/sailify.py`
  - `docs/docs/references/environment_variables.mdx`
  - `docs/docs/sglang-diffusion/quantization.mdx`
  - `test/registered/unit/test_environ.py`
  - `test/registered/unit/kernels/test_jit_cache.py`
- Upstream code quoted: `torch/_inductor/runtime/triton_heuristics.py`
  (`CachingAutotuner.__init__`) and `torch/_inductor/runtime/runtime_utils.py`
  (`cache_dir()`), read from torch 2.4.1 in this sandbox.
