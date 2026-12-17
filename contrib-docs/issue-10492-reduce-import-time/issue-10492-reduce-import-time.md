# Reducing the time to import sglang

## Summary

Upstream issue #10492 reports that `python -c "from sglang.srt.managers.scheduler import
Scheduler"` takes about 12 s on an H100 and prints two things on the way: DeepGEMM's
`All deep_gemm operations loaded successfully!` and a `torch/utils/cpp_extension.py`
warning about `TORCH_CUDA_ARCH_LIST`. This branch does two things. It adds a static
import-graph analysis of `python/sglang/` that names what the cost is made of and ranks
the opportunities, and it applies the first batch of low-risk deferrals: six module-level
imports in `sglang/srt/managers/scheduler.py` and `sglang/srt/debug_utils/pr_fix_toggle.py`
move behind the gate that already decides whether their code path runs at all. The
module-level import closure of the measured entry point drops from 1222 to 1165 in-tree
modules, and `starlette` and `yaml` leave it entirely. No wall-clock number is claimed:
the sandbox this was written in cannot import sglang.

| Field | Value |
| --- | --- |
| Issue | sgl-project/sglang#10492 — "Reducing the time to import sglang" |
| Upstream link | https://github.com/sgl-project/sglang/issues/10492 |
| Branch | `perf/issue-10492-reduce-import-time` |
| Type | Perf |
| Base commit | `59ae48e718` |
| Affected modules | `sglang.srt.managers.scheduler`, `sglang.srt.debug_utils.pr_fix_toggle` |
| New test | `test/registered/unit/managers/test_scheduler_deferred_imports.py` |

## Background

### What Python does on `import`

`import a.b.c` is not a declaration. It is a statement that runs code:

1. Python checks `sys.modules` for `a`, then `a.b`, then `a.b.c`. Anything already there
   is reused — this is why the cost is paid once per process, not once per import site.
2. For each name not yet in `sys.modules`, the finders on `sys.meta_path` locate a file,
   the loader compiles it (or reads a cached `.pyc`), and the interpreter **executes the
   module body top to bottom**.
3. Executing the body runs every statement in it: the other `import` statements, the
   decorators, the class bodies, the module-level assignments, and any function call
   written at column 0.

`from a.b import name` does all of the above for `a.b` and then one attribute lookup. It
is not cheaper than `import a.b`.

### Why a module-level import is transitive

Because step 3 runs the imported module's own `import` statements, one module-level import
drags in that module's whole module-level import closure. If `scheduler.py` imports
`lora_overlap_loader`, and `lora_overlap_loader` imports `lora_manager`, and
`lora_manager` imports seventeen more modules, then `import sglang.srt.managers.scheduler`
executes all of them — whether or not the process will ever serve a LoRA request. The
cost of an entry point is therefore the size and weight of its transitive closure, not the
length of its own import block.

### Why `TYPE_CHECKING` and function-local imports cost nothing at startup

```python
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from sglang.srt.rust_server.server import RustServer
```

`typing.TYPE_CHECKING` is `False` at runtime and `True` only for a type checker reading the
source. The `if` body is compiled but never executed, so the import never happens in a
running process. The cost is zero. The price is that the name does not exist at runtime,
so any annotation that uses it must be a string (`Optional["RustServer"]`) unless the
module has `from __future__ import annotations`.

```python
def get_rust_server_class(self) -> type["RustServer"]:
    from sglang.srt.rust_server.server import RustServer

    return RustServer
```

A function body is compiled at import but executed on call. The `import` statement inside
it runs the first time the function runs; after that, `sys.modules` makes it a dictionary
lookup, so repeated calls are cheap. Moving an import into the one function that needs it
converts a startup cost into a first-use cost, and if the function never runs, into no
cost at all.

### The two log lines in the issue

Neither string is produced by sglang. `All deep_gemm operations loaded successfully!` is
printed by the `deep_gemm` package's own `__init__`, and the `TORCH_CUDA_ARCH_LIST`
warning comes from `torch/utils/cpp_extension.py`, which DeepGEMM's JIT compiler calls
while it loads. Both are visible in the issue's output because something in the closure
executes `import deep_gemm` at module level:

```text
python/sglang/srt/layers/deep_gemm_wrapper/configurer.py:81
    ENABLE_JIT_DEEPGEMM = _compute_enable_deep_gemm()
```

`_compute_enable_deep_gemm()` runs at import, queries the device SM
(`get_device_sm()`), and finishes with `import deep_gemm` (configurer.py:74). The result
is bound as a module-level constant, and about thirty modules read that constant through a
module-level `from ... import ENABLE_JIT_DEEPGEMM`. That design is why the probe is
unavoidable today, and why deferring it is not a small change — see the ranked table
below.

## Root cause / motivation

The issue is precise about the symptom and silent about the cause:

> Now importing sglang takes too long. On my H100 machine, it took 12s to just import
> sglang.

A later comment breaks the time down by package:

> it costs 11s ≈ 2s(vllm) + 5.5s(torch) + 1s(deepseekvl2 + transformers) +
> 0.7s(transformers) + 0.7s(managers)

Static analysis of the tree on `59ae48e718` explains the shape of that profile.

**The closure is very large.** `python/sglang/` holds 6168 Python modules.
`sglang.srt.managers.scheduler` reaches **1222** of them through module-level imports
alone, and through them **186** distinct non-stdlib third-party modules spread over **69**
top-level packages. For comparison, `import sglang` itself reaches only 18 in-tree
modules — `python/sglang/__init__.py` is already lazified with the repo's `LazyImport`
helper. The problem is entirely on the `srt` side.

**The expensive leaves are reached many times over.** 35 of the third-party packages are
ones that cost real time on a cold start. The edges that reach them are highly redundant:

| Third-party package | Module-level edges from `sglang/` into it |
| --- | --- |
| `torch` | 703 |
| `triton` | 178 |
| `msgspec` | 170 |
| `transformers` | 150 |
| `numpy` | 69 |
| `torch.distributed` | 44 |
| `sgl_kernel` | 29 |
| `flashinfer` | 24 |
| `zmq` | 17 |
| `PIL` | 14 |
| `compressed_tensors` | 13 |
| `pydantic`, `psutil` | 10 each |
| `fastapi`, `requests`, `huggingface_hub`, `cuda.bindings` | 7 each |
| `openai`, `safetensors`, `torchvision` | 5 each |
| `deep_gemm` | 4 |
| `aiohttp` | 3 |
| `uvicorn`, `vllm`, `xgrammar`, `deep_ep`, `pynvml`, `einops` | 2 each |
| `starlette`, `gguf`, `blake3`, `sentencepiece`, `modelscope`, `setproctitle` | 1 each |

With 703 separate module-level edges into `torch`, no single deferral removes `torch`.
This is the honest reason the issue cannot be closed by one patch, and why the only
packages a *single-edge* cut can remove today are the ones with exactly one edge.

**Module-level work, not just module-level imports.** Beyond the imports, the closure
executes work at import time. The analysis script flags these in the scheduler closure:

```text
python/sglang/kernels/ops/__init__.py:39                  importlib.import_module()
python/sglang/kernels/ops/attention/fla/utils.py:302,307  torch.cuda.get_device_capability()
python/sglang/kernels/ops/gemm/bf16_tiled_small_m_gemm.py:202  torch.cuda.is_available()
python/sglang/srt/batch_invariant_ops/batch_invariant_ops.py:42  print()
python/sglang/srt/debug_utils/cuda_coredump.py:111        print()
python/sglang/srt/layers/moe/kt_ep_wrapper.py:98          torch.compile()
python/sglang/srt/layers/moe/moe_runner/deep_gemm.py:130  torch.compile()
python/sglang/srt/layers/sampler.py:1015                  torch.compile()
python/sglang/srt/layers/vocab_parallel_embedding.py:142  torch.compile()
python/sglang/srt/managers/overlap_utils.py:92            torch.compile()
python/sglang/srt/sampling/penalties.py:51                torch.compile()
python/sglang/srt/speculative/dflash_utils.py:1263        torch.compile()
python/sglang/srt/speculative/spec_utils.py:545           torch.compile()
python/sglang/srt/utils/device.py:201,208                 torch.cpu.is_available()
```

On top of that, a `grep` for the `_is_cuda = is_cuda()` idiom finds **692** module-level
platform probes under `python/sglang/srt/` and `python/sglang/kernels/`. Each one is cheap
after `torch` is loaded, but each one is also a reason its module imports `torch` at all —
they are what makes the 703 `torch` edges hard to thin out.

**Nothing in this issue is fixed yet, but one slice already landed.** Comment
[#49914](https://github.com/sgl-project/sglang/pull/49914) removed a `transformers` pull
from `sglang.srt.server_args`. The entry point this issue measures still carries the full
closure.

### Ranked opportunity table

Costs below are **estimated, not measured**. The sandbox cannot import sglang (no GPU,
Python 3.9 default, sglang not installed), so the only number measured here is the static
closure size. "Modules dropped" is exactly that: how many in-tree modules leave the
`sglang.srt.managers.scheduler` module-level closure when that one edge is cut, computed by
re-running the import-graph script with the edge removed.

| # | Opportunity | Modules dropped (measured, static) | Heavy packages freed | Est. wall-clock | Safety | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | `scheduler` → `lora.lora_overlap_loader` | 18 | — | small | high — one gated call site | **done** |
| 2 | `scheduler` → `rust_server.server` | 12 | `starlette` | small | high — three gated call sites, same idiom already used in `entrypoints/engine.py` | **done** |
| 3 | `scheduler` → `kernels.ops.mamba.triton_ops` | 10 | — | medium — Triton kernel modules | high — already guarded by `try/except ImportError` | **done** |
| 4 | `scheduler` → `disaggregation.decode_kvcache_offload_manager` | 7 | — | small | high — one gated call site | **done** |
| 5 | `scheduler` → `models.unlimited_ocr_v2_support.scheduler_runtime` | 6 | — | small | high — one gated call site | **done** |
| 6 | `pr_fix_toggle` → `source_patcher` | 4 | `yaml` | small | high — debug-only env gate | **done** |
| 7 | `hf_transformers.common` → `configs.all_configs` | 50 | — | large — pulls `PIL`, `torchvision`, `sentencepiece` edges | **low** — the imports exist to register config classes with `AutoConfig`; deferring changes when registration happens | not attempted |
| 8 | `arg_groups.overrides` → `arg_groups.model_overrides` | 48 | — | large — pulls `transformers` edges | **low** — same registration problem, for `@register_model_override` | not attempted |
| 9 | `layers/quantization/__init__.py` eager registry (`modelslim` 19, `gguf` 13, `quark` 13, `auto_round` 2) | ~45 combined | `gguf` | medium | **medium** — needs `QUANTIZATION_METHODS` to hold `"module:Class"` strings resolved in `get_quantization_config`; `.keys()` callers survive, direct `QUANTIZATION_METHODS[x]` callers do not | not attempted |
| 10 | `deep_gemm_wrapper/configurer.py:81` `ENABLE_JIT_DEEPGEMM` | 0 in-tree | would stop `import deep_gemm` at startup | **largest single item named in the issue** | **low** — 138 references across 30+ modules read it as a module-level constant; needs PEP 562 `__getattr__` plus a sweep of every reader | not attempted |
| 11 | `scheduler` → `managers.schedule_policies.planner` | 11 | — | small | low — constructed unconditionally | not attempted |
| 12 | `layers.dp_attention` → `device_communicators.custom_all_reduce_v2` | 10 | — | small | medium | not attempted |
| 13 | 692 module-level platform probes (`_is_cuda = is_cuda()`) | n/a | would thin the 703 `torch` edges | large in aggregate | **low** — repo-wide idiom change | not attempted |

Items 7, 8, 10 and 13 each need a GPU machine and `python -X importtime` to validate. They
are the bulk of the remaining 12 s and are deliberately out of scope here.

## Code walkthrough — before

All snippets are verbatim from `59ae48e718`.

### `python/sglang/srt/managers/scheduler.py:73`

```python
if TYPE_CHECKING:
    from torch.cuda import Stream as CudaStream

    from sglang.srt.model_executor.model_runner import ModelRunner

try:
    from sglang.kernels.ops.mamba.triton_ops import (
        initialize_mamba_selective_state_update_backend,
    )
except ImportError:
    initialize_mamba_selective_state_update_backend = None
```

The `try` block is the problem line. The `except ImportError` makes the import optional,
not deferred: when `sglang.kernels.ops.mamba.triton_ops` *is* installed — which is the
normal case — the import succeeds and executes the whole Triton mamba kernel tree, ten
in-tree modules, at scheduler import time. The `None` fallback only covers the build where
the package is missing.

### `python/sglang/srt/managers/scheduler.py:112`, `:158`, `:415`, `:442`

```python
from sglang.srt.disaggregation.decode_kvcache_offload_manager import (
    DecodeKVCacheOffloadManager,
)
...
from sglang.srt.lora.lora_overlap_loader import LoRAOverlapLoader
...
from sglang.srt.models.unlimited_ocr_v2_support.scheduler_runtime import (
    UocrSchedulerRuntime,
)
...
from sglang.srt.rust_server.server import (
    RustServer,
    claim_sigterm_before_compiles,
    drain_notify_name,
)
```

Four module-level imports for four code paths that most launches never take. Each name is
used in exactly one gated place:

### `python/sglang/srt/managers/scheduler.py:2984` (LoRA overlap loading)

```python
    def init_lora_overlap_loader(self) -> None:
        if self.enable_lora_overlap_loading:
            self.lora_overlap_loader = LoRAOverlapLoader(
                self.tp_worker.model_runner.lora_manager
            )
```

### `python/sglang/srt/managers/scheduler.py:3437` (decode KV offload)

```python
    def maybe_init_decode_offload_manager(self) -> None:
        self.decode_offload_manager = None
        if decode_offloads_kvcache():
            self.decode_offload_manager = DecodeKVCacheOffloadManager(
```

### `python/sglang/srt/managers/scheduler.py:3115` (Unlimited-OCR v2)

```python
    def maybe_init_uocr_runtime(self) -> None:
        """Initialize Unlimited-OCR v2 split-document KV reuse and prefetch."""
        if not is_unlimited_ocr_v2(self.model_config.hf_config):
            return
        runner = self._target_model_runner()
        self.uocr_runtime = UocrSchedulerRuntime(
```

### `python/sglang/srt/managers/scheduler.py:3106`, `:8119` (Rust server)

```python
    def get_rust_server_class(self) -> type[RustServer]:
        return RustServer
```

```python
    kill_itself_when_parent_died()
    if envs.SGLANG_RUST_SERVER.get():
        claim_sigterm_before_compiles()
```

`drain_notify_name` is used once, inside `maybe_init_rust_server`, after the method has
already returned early for every rank that does not host the listener. The same two
helpers are *already* imported function-locally elsewhere in the tree —
`entrypoints/engine.py:2202` and `entrypoints/http_server.py:3580` both write
`from sglang.srt.rust_server.server import drain_notify_name` inside a function. The
scheduler was the only module paying for them up front.

### `python/sglang/srt/debug_utils/pr_fix_toggle.py:7`

```python
from sglang.srt.debug_utils.source_patcher import apply_patches_from_config
from sglang.srt.environ import envs
```

```python
def maybe_revert_pr_fix() -> None:
    if pr_num := envs.SGLANG_DEBUG_REVERT_PR.get():
        _revert_pr_fix(pr_num)


def _revert_pr_fix(pr_num: int) -> None:
    if pr_num not in _PR_FIX_REVERT_YAML:
        raise NotImplementedError(
            f"PR #{pr_num} revert is not registered; "
            f"available: {sorted(_PR_FIX_REVERT_YAML.keys())}"
        )
    apply_patches_from_config(_PR_FIX_REVERT_YAML[pr_num])
```

`maybe_revert_pr_fix()` is called unconditionally from `Scheduler.__init__`
(`scheduler.py:685` on `main`, `:671` here) and does nothing unless `SGLANG_DEBUG_REVERT_PR` is set — a
regression-test-only switch. Its module-level import nevertheless loads the source
patcher, its AST rewriter, `yaml`, and a `pydantic` model, on every single launch.

## Code walkthrough — after

### `python/sglang/srt/managers/scheduler.py:73`

```python
if TYPE_CHECKING:
    from torch.cuda import Stream as CudaStream

    from sglang.srt.model_executor.model_runner import ModelRunner
    from sglang.srt.models.unlimited_ocr_v2_support.scheduler_runtime import (
        UocrSchedulerRuntime,
    )
    from sglang.srt.rust_server.server import RustServer
```

Two of the five deferred names are used in annotations, so they move into the existing
`TYPE_CHECKING` block rather than disappearing. A type checker still resolves
`Optional["RustServer"]`; a running process never executes the import. The third,
`LoRAOverlapLoader`, is not used in any annotation and is simply gone from module scope —
adding it here would have been dead weight, and `ruff --select=F401` would have flagged it.

### `python/sglang/srt/managers/scheduler.py:554` and `:565`

```python
    rust_server: Optional["RustServer"] = None
```

```python
    uocr_runtime: Optional["UocrSchedulerRuntime"] = None
```

These are class-body annotations with defaults. `scheduler.py` has no
`from __future__ import annotations`, so a class-body annotation *is* evaluated at class
creation time; the quotes are what make a `TYPE_CHECKING`-only name legal here. The
surrounding file already uses the same device — `_target_model_runner(self) -> "ModelRunner"`
at `scheduler.py:3111` quotes a `TYPE_CHECKING`-only name the same way — so `ruff`'s
`UP037` ("remove redundant quotes") correctly leaves both alone.

### `python/sglang/srt/managers/scheduler.py:1125`

```python
    def init_mamba_backend(self) -> None:
        # Imported here: the Triton mamba kernels are one of the slowest module
        # trees to load, and only a hybrid model ever dispatches to them.
        try:
            from sglang.kernels.ops.mamba.triton_ops import (
                initialize_mamba_selective_state_update_backend,
            )
        except ImportError:
            return
        initialize_mamba_selective_state_update_backend(self.server_args)
```

The `try/except ImportError` moves with the import, so the "package not installed" build
behaves exactly as before: the helper does nothing. What changes is *when* the ten-module
Triton tree loads — at `Scheduler.__init__` instead of at `import scheduler`. The
`is not None` guard disappears because the `except` branch now expresses the same thing.
`python/sglang/benchmark/model_batch.py:388` already imports this helper inside a function,
so the shape is not new to the repo.

### `python/sglang/srt/managers/scheduler.py:2977`

```python
    def init_lora_overlap_loader(self) -> None:
        if self.enable_lora_overlap_loading:
            from sglang.srt.lora.lora_overlap_loader import LoRAOverlapLoader

            self.lora_overlap_loader = LoRAOverlapLoader(
                self.tp_worker.model_runner.lora_manager
            )
```

The import sits *inside* the `if`, not at the top of the method, so a launch without
`--enable-lora-overlap-loading` never loads `lora_manager` and its 17 dependencies at all.
`Scheduler` follows the repo's `init_*` convention (the `large-class-style` repo skill),
and this stays within it: the method is still a gate plus one construction.

### `python/sglang/srt/managers/scheduler.py:3103`

```python
    def get_rust_server_class(self) -> type["RustServer"]:
        from sglang.srt.rust_server.server import RustServer

        return RustServer
```

This method exists as a fork override point, so the class object genuinely has to be
returned at runtime; only the annotation can be type-only. Every in-tree caller reaches it
through `maybe_init_rust_server`, which calls it only when `SGLANG_RUST_SERVER` is set
(`scheduler.py:3032`), so the import still never runs on a default launch.

### `python/sglang/srt/managers/scheduler.py:3049` and `:8126`

```python
        from sglang.srt.rust_server.server import drain_notify_name

        rust_server = self.get_rust_server_class().launch(
            self, frontend_cpu_share=frontend_cpu_share
        )
```

```python
    if envs.SGLANG_RUST_SERVER.get():
        from sglang.srt.rust_server.server import claim_sigterm_before_compiles

        claim_sigterm_before_compiles()
```

Both are placed past the gate that already decided the Rust server is in play. By the time
`drain_notify_name` is imported, `get_rust_server_class()` has loaded the module anyway, so
the second import is a `sys.modules` hit.

### `python/sglang/srt/debug_utils/pr_fix_toggle.py:126`

```python
def _revert_pr_fix(pr_num: int) -> None:
    if pr_num not in _PR_FIX_REVERT_YAML:
        raise NotImplementedError(
            f"PR #{pr_num} revert is not registered; "
            f"available: {sorted(_PR_FIX_REVERT_YAML.keys())}"
        )
    # Imported here so the source patcher (and its yaml/pydantic dependencies)
    # stays out of every import that only reaches `maybe_revert_pr_fix`.
    from sglang.srt.debug_utils.source_patcher import apply_patches_from_config

    apply_patches_from_config(_PR_FIX_REVERT_YAML[pr_num])
```

The import moves into `_revert_pr_fix`, which only `maybe_revert_pr_fix` calls, and only
when `SGLANG_DEBUG_REVERT_PR` is set. It stays *after* the `NotImplementedError` check so
an unregistered PR number still fails the same way without loading anything. The import
still names the `source_patcher` package rather than `source_patcher.code_patcher`,
because the package `__init__` is the module that declares the re-export — the
`check-indirect-imports` pre-commit hook explicitly allows a package `__init__.py` to
export a name it imports.

### Why no new lazy-import helper

The repo already has `LazyImport` (`python/sglang/_lazy_import.py`), used by
`python/sglang/__init__.py`, `sglang/multimodal_gen/__init__.py`, `srt/layers/sampler.py`
and five more modules. It is the right tool for a *public* attribute that must keep
answering `sglang.X` while deferring the load. None of the six names here is a public
attribute: each has exactly one in-tree consumer, in one gated branch. A plain
function-local `import` is less machinery for the same effect, and it is what
`entrypoints/engine.py` and `entrypoints/http_server.py` already do for two of these very
symbols. No new helper was written.

## Flowcharts

Three diagrams: the import chain from the command the issue measures down to the
expensive leaves, the before/after of the chains this branch broke, and what Python
actually executes on an `import`.

### Figure 1 — the measured entry point down to its expensive leaves

```mermaid
flowchart TD
    E["python -c 'from sglang.srt.managers.scheduler import Scheduler'"]
    S["sglang.srt.managers.scheduler<br/>496 module-level import targets"]
    E --> S

    S --> Q["srt.layers.quantization.fp8_utils"]
    Q --> DGW["srt.layers.deep_gemm_wrapper.entrypoint"]
    DGW --> CFG["srt.layers.deep_gemm_wrapper.configurer<br/>line 81: ENABLE_JIT_DEEPGEMM = _compute_enable_deep_gemm()"]
    CFG --> SM["get_device_sm() — device query at import"]
    CFG --> DG["import deep_gemm<br/>prints 'All deep_gemm operations loaded successfully!'"]
    DG --> CPP["torch.utils.cpp_extension<br/>warns TORCH_CUDA_ARCH_LIST is not set"]

    S --> HT["srt.configs.hybrid_arch → srt.hf_transformers.common"]
    HT --> AC["srt.configs.all_configs + 50 config modules"]
    AC --> TR["transformers (150 edges)"]
    AC --> PIL["PIL, torchvision, sentencepiece"]

    S --> RP["srt.parser.reasoning_parser"]
    RP --> PROTO["srt.entrypoints.openai.protocol"]
    PROTO --> OAI["openai.types.responses, pydantic, xgrammar"]

    S --> KQ["srt.layers.quantization (__init__)"]
    KQ --> GG["quantization.gguf → gguf"]
    KQ --> MS["quantization.modelslim.modelslim (19 modules)"]
    KQ --> QK["quantization.quark.quark (13 modules)"]

    S --> T["torch — reached by 703 separate module-level edges"]

    classDef heavy fill:#fff4d6,stroke:#d4a017
    class DG,CPP,TR,PIL,OAI,GG,T heavy
```

**Reading it.** The entry point is one module that names 496 distinct modules in its
module-level import block, and each of them is the root of its own subtree. One of those
subtrees produces both log lines quoted in the issue: `fp8_utils → deep_gemm_wrapper →
configurer` executes `import deep_gemm` at module level, and `deep_gemm` in turn reaches
into `torch.utils.cpp_extension`, which emits the `TORCH_CUDA_ARCH_LIST` warning. No
module in the scheduler closure imports `torch.utils.cpp_extension` itself: the only
module-level importers in the tree are the `kernels/aot/setup_*.py` build scripts, and
`srt/utils/cpp_extension_loader.py` already defers it into its functions. The other
branches show where the bulk of the 1222 modules live — the config registry, the
quantization registry and the OpenAI protocol module. `torch` sits at the bottom with 703
edges pointing at it, which is why no single deferral can remove it.

### Figure 2 — before vs. after, for the chains this branch broke

```mermaid
flowchart LR
    subgraph BEFORE["before — 1222 in-tree modules"]
        direction TB
        B0["scheduler.py module body"]
        B0 -->|"line 158"| B1["lora.lora_overlap_loader"]
        B1 --> B1a["lora.lora_manager + 16 more"]
        B0 -->|"line 442"| B2["rust_server.server"]
        B2 --> B2a["rust_server.config → entrypoints.server_utils → starlette"]
        B0 -->|"line 79 (try)"| B3["kernels.ops.mamba.triton_ops"]
        B3 --> B3a["ssd_combined + 8 more → triton, einops"]
        B0 -->|"line 112"| B4["disaggregation.decode_kvcache_offload_manager"]
        B4 --> B4a["hybrid_pool_assembler + 5 more"]
        B0 -->|"line 415"| B5["unlimited_ocr_v2_support.scheduler_runtime"]
        B5 --> B5a["+5 more"]
        B0 --> B6["debug_utils.pr_fix_toggle"]
        B6 -->|"line 7"| B6a["source_patcher → code_patcher → yaml, pydantic"]
    end

    subgraph AFTER["after — 1165 in-tree modules"]
        direction TB
        A0["scheduler.py module body"]
        A0 -. "TYPE_CHECKING only" .-> A2["rust_server.server"]
        A0 -. "TYPE_CHECKING only" .-> A5["unlimited_ocr_v2_support.scheduler_runtime"]
        A0 --> A6["debug_utils.pr_fix_toggle"]
        A1["lora.lora_overlap_loader"]
        A3["kernels.ops.mamba.triton_ops"]
        A4["disaggregation.decode_kvcache_offload_manager"]
        A6a["source_patcher"]
        G1["init_lora_overlap_loader()<br/>if enable_lora_overlap_loading"] --> A1
        G2["get_rust_server_class() / maybe_init_rust_server()<br/>if SGLANG_RUST_SERVER"] --> A2
        G3["init_mamba_backend()"] --> A3
        G4["maybe_init_decode_offload_manager()<br/>if decode_offloads_kvcache()"] --> A4
        G5["maybe_init_uocr_runtime()<br/>if is_unlimited_ocr_v2(...)"] --> A5
        G6["_revert_pr_fix()<br/>if SGLANG_DEBUG_REVERT_PR"] --> A6a
    end
```

**Reading it.** On the left, six solid edges leave the module body and each drags a subtree
with it; the numbers in the "before" label are the measured in-tree closure sizes. On the
right the same six subtrees are still reachable, but only from inside a method that already
had a gate in front of it. Dotted edges are `if TYPE_CHECKING:` imports, which a type
checker follows and a running process does not. Nothing was deleted and no import path
changed: `from sglang.srt.rust_server.server import RustServer` resolves exactly as before
for every other module in the tree.

### Figure 3 — what `import` actually executes

```mermaid
flowchart TD
    I["import sglang.srt.managers.scheduler"] --> C{"in sys.modules?"}
    C -->|yes| R["return the cached module — a dict lookup"]
    C -->|no| F["find and compile the module"]
    F --> X["execute the module body top to bottom"]
    X --> X1["module-level import statements → recurse into this diagram"]
    X --> X2["class bodies, decorators, module-level calls"]
    X --> X3["if TYPE_CHECKING: body — compiled, never executed"]
    X --> X4["def bodies — compiled, executed only on call"]
    X1 --> I
    X3 -.->|"zero runtime cost"| Z["skipped"]
    X4 -.->|"cost moves to first call"| Z

    classDef free fill:#e8f5e9,stroke:#2e7d32
    class X3,X4,Z,R free
```

**Reading it.** The green boxes are the three ways to pay nothing at startup: a cached
module, a `TYPE_CHECKING` body, and a function body. The recursion from `X1` back to `I` is
why one module-level import is never just one module — it is the whole subtree below it.
Every change on this branch moves an edge from `X1` into `X4`.

## Behavioural contract

Callers may rely on:

- `from sglang.srt.rust_server.server import RustServer`,
  `claim_sigterm_before_compiles`, `drain_notify_name`,
  `from sglang.srt.lora.lora_overlap_loader import LoRAOverlapLoader`,
  `from sglang.srt.disaggregation.decode_kvcache_offload_manager import DecodeKVCacheOffloadManager`,
  `from sglang.srt.models.unlimited_ocr_v2_support.scheduler_runtime import UocrSchedulerRuntime`,
  `from sglang.kernels.ops.mamba.triton_ops import initialize_mamba_selective_state_update_backend`
  and `from sglang.srt.debug_utils.source_patcher import apply_patches_from_config`
  continuing to resolve from the modules that define them. No file moved and no
  `__init__.py` changed.
- `Scheduler.get_rust_server_class()` still returning the class, so a fork that overrides
  it keeps working.
- `Scheduler.rust_server` and `Scheduler.uocr_runtime` still defaulting to `None` at class
  level.
- `maybe_revert_pr_fix()` still raising `NotImplementedError` for an unregistered PR
  number, before anything is imported or patched.
- `init_mamba_backend()` still being a no-op when `sglang.kernels.ops.mamba.triton_ops`
  cannot be imported.

Callers may **not** rely on:

- `sglang.srt.managers.scheduler.RustServer`,
  `sglang.srt.managers.scheduler.LoRAOverlapLoader`,
  `sglang.srt.managers.scheduler.DecodeKVCacheOffloadManager`,
  `sglang.srt.managers.scheduler.UocrSchedulerRuntime`,
  `sglang.srt.managers.scheduler.claim_sigterm_before_compiles`,
  `sglang.srt.managers.scheduler.drain_notify_name`,
  `sglang.srt.managers.scheduler.initialize_mamba_selective_state_update_backend` or
  `sglang.srt.debug_utils.pr_fix_toggle.apply_patches_from_config` existing as module
  attributes. A repo-wide grep found no importer and no
  `unittest.mock.patch("sglang.srt.managers.scheduler.<name>")` for any of them, and the
  `check-indirect-imports` hook already forbids importing them through `scheduler`. A
  downstream fork that patched one of these addresses has to patch the defining module
  instead.
- An `ImportError` from `sglang.kernels.ops.mamba.triton_ops` surfacing at
  `import sglang.srt.managers.scheduler`. It now surfaces (and is swallowed) at
  `Scheduler.init_mamba_backend()`. A *non*-`ImportError` failure from that module — a
  Triton `RuntimeError`, say — also moves from import time to `Scheduler.__init__`; it
  still fails the launch, just a few frames later.

Intentionally left unchanged:

- `python/sglang/__init__.py`. Its closure is already 18 modules and it already uses
  `LazyImport`.
- `deep_gemm_wrapper/configurer.py`. The `ENABLE_JIT_DEEPGEMM` probe is the single largest
  item in the issue's output and the one this branch did **not** touch — see row 10 of the
  ranked table.
- `layers/quantization/__init__.py`, `hf_transformers/common.py` and
  `arg_groups/overrides.py`. Rows 7–9 of the ranked table.
- Every module-level platform probe (`_is_cuda = is_cuda()`). Row 13.

## Testing and verification

### What was run

**Static import-graph analysis.** A standalone script (kept outside the repo, at
`/tmp/importgraph/graph.py`, run with `/usr/bin/python3.13 -I`) parses all 6168 modules
under `python/sglang/` with `ast` and builds the module-level import graph. It resolves
relative imports against the importing module's package, excludes `if TYPE_CHECKING:`
bodies and function bodies, includes `if`/`try`/`class` bodies, and resolves
`from pkg import name` to `pkg.name` when that submodule exists on disk and to `pkg`
otherwise. Closure sizes:

| Entry point | Before | After | Delta |
| --- | --- | --- | --- |
| `sglang.srt.managers.scheduler` — in-tree modules | 1222 | 1165 | **−57 (−4.7 %)** |
| `sglang.srt.managers.scheduler` — third-party modules | 186 | 184 | −2 |
| `sglang.srt.managers.scheduler` — third-party top-level packages | 69 | 67 | −2 (`starlette`, `yaml`) |
| `sglang.srt.managers.scheduler` — "expensive" packages | 35 | 34 | −1 (`starlette`) |
| `sglang` | 18 | 18 | 0 |
| `scheduler.py` own module-level import targets | 508 | 496 | −12 |

The −57 is the exact sum of the six per-edge drops in the ranked table (18 + 12 + 10 + 7 +
6 + 4), which is the cross-check that no deferred subtree is still reachable by another
module-level path.

**Syntax check.**

```bash
/usr/bin/python3.13 -m compileall -q \
  python/sglang/srt/managers/scheduler.py \
  python/sglang/srt/debug_utils/pr_fix_toggle.py \
  test/registered/unit/managers/test_scheduler_deferred_imports.py
```

**Pre-commit.** All hooks pass, including `check-indirect-imports`,
`check-srt-utils-imports`, `check-registered-tests`, `isort`,
`ruff --select=F401,F821,F823,UP037` and `ruff-format`:

```bash
/workshop/tools/run-precommit.sh . \
  python/sglang/srt/managers/scheduler.py \
  python/sglang/srt/debug_utils/pr_fix_toggle.py \
  test/registered/unit/managers/test_scheduler_deferred_imports.py
```

**Regression-guard self-check.** The static pin in the new test was run against both
revisions of `scheduler.py`: it reports no regression on this branch, and reports all five
deferred subtrees (lines 79, 112, 158, 415, 442) when pointed at `HEAD:scheduler.py`. A
guard that cannot fail is not a guard.

### What was not run, and why

- **No wall-clock measurement.** The sandbox has no GPU, 2 CPUs, ~7 GB RAM, Python 3.9 as
  the default interpreter, and no installed `sglang`. `python -X importtime` was not run
  and **no speedup in seconds is claimed anywhere in this document**.
  `TODO: measure on an H100 before quoting a speedup.`
- **The test suite was not executed.** `sglang` is not importable here, so even the CPU
  unit tests cannot run. A reviewer with a working install should run:

  ```bash
  pytest test/registered/unit/managers/test_scheduler_deferred_imports.py -v
  ```

- **The gated code paths were not exercised.** LoRA overlap loading, the embedded Rust
  server, decode KV-cache offload, Unlimited-OCR v2 and the mamba backend each need
  hardware and a matching checkpoint. A reviewer should confirm with:

  ```bash
  # the before/after profile the issue asks for
  python -X importtime -c "from sglang.srt.managers.scheduler import Scheduler" 2> import.log

  # each deferred path still initializes
  python -m sglang.launch_server --model-path <hybrid-mamba-model> --disable-cuda-graph
  SGLANG_RUST_SERVER=1 python -m sglang.launch_server --model-path <model>
  python -m sglang.launch_server --model-path <model> --lora-paths <adapter> \
      --enable-lora-overlap-loading
  SGLANG_DEBUG_REVERT_PR=25015 python -c \
      "from sglang.srt.debug_utils.pr_fix_toggle import maybe_revert_pr_fix; maybe_revert_pr_fix()"
  ```

### The new test

`test/registered/unit/managers/test_scheduler_deferred_imports.py` registers with
`register_cpu_ci(est_time=5, suite="base-a-test-cpu")` and subclasses `CustomTestCase`, per
`test/registered/unit/README.md`. It holds two guards:

- `TestPrFixToggleImportCost` is the runtime `sys.modules` check the issue invites. A
  subprocess snapshots `sys.modules`, imports `sglang.srt.debug_utils.pr_fix_toggle`, and
  asserts that the import pulled in neither `sglang.srt.debug_utils.source_patcher*` nor
  `yaml` nor `pydantic`. Comparing against a snapshot rather than asserting absolute
  absence makes it immune to whatever a CI image's `sitecustomize` already imported.
  `pr_fix_toggle` is a legitimate light entry point: its only non-stdlib import is
  `sglang.srt.environ`, which is stdlib-only.
- `TestSchedulerDeferredImports` is a static `ast` pin on `scheduler.py`'s module-level
  imports, plus a check that every pinned module path still exists so a rename cannot make
  the pin vacuously pass.

The scheduler side is deliberately *not* a `sys.modules` test. Importing
`sglang.srt.managers.scheduler` on a CPU runner needs `maybe_stub_sgl_kernel()` and still
loads `torch` and over a thousand modules; a subprocess doing that would be slow and would
fail for reasons unrelated to the invariant. The repo has precedent for both shapes —
`test/registered/unit/multimodal/test_processor_trainer_import.py` for the subprocess
`sys.modules` check, `test/registered/unit/test_server_args_namespaces.py` for the `ast`
pin — and this test uses whichever is honest for each module.

## Risk, blast radius and rollback

**Blast radius.** Two production files, 36 inserted and 24 deleted lines. No hardware
backend, kernel, model or public API is touched. The change is import placement only; no
function body, argument, or return value changed.

**Risk 1 — a deferred symbol was reached by a name this branch did not check.** Mitigated
by a repo-wide grep for each of the eight symbols, covering `from ... import`,
`patch("...")` strings and `getattr`. Nothing outside the defining modules and
`scheduler.py` referenced them. The `check-indirect-imports` hook independently forbids
importing them through `scheduler`.

**Risk 2 — a first-use import inside a hot path.** None of the six is in a hot path. Five
are in `Scheduler.__init__` helpers and the sixth (`claim_sigterm_before_compiles`) is in
process setup. `get_rust_server_class()` is called three times, all during
`maybe_init_rust_server`; after the first, the import is a `sys.modules` lookup.

**Risk 3 — a circular import appearing at call time.** Deferred imports can hide a cycle
that a module-level import would have exposed immediately. Here the direction of every
deferred edge is unchanged and all six modules already imported cleanly from `scheduler.py`
at module level, so no new cycle is introduced; the import just happens later.

**Risk 4 — import failures surfacing later.** Covered in the behavioural contract: a
`sglang.kernels.ops.mamba.triton_ops` failure now surfaces in `Scheduler.__init__` rather
than at module import. The launch still fails; the traceback has a different top frame.

**Rollback.** `git revert` the commit. The change is self-contained: six import statements
move back to module scope, two annotations lose their quotes, and the new test file is
deleted. Nothing downstream needs to change.

## References

- Upstream issue: [sgl-project/sglang#10492](https://github.com/sgl-project/sglang/issues/10492)
  — "Reducing the time to import sglang" (`good first issue`, `high priority`)
- Related merged slice: [sgl-project/sglang#49914](https://github.com/sgl-project/sglang/pull/49914)
  — kept `transformers` out of `sglang.srt.server_args`
- Stalled prior attempt referenced in the issue thread: sgl-project/sglang#12510
- Profiling method from the issue thread: `python -X importtime` plus
  [python-importtime-graph](https://kmichel.github.io/python-importtime-graph/)
- Files changed:
  - `python/sglang/srt/managers/scheduler.py`
  - `python/sglang/srt/debug_utils/pr_fix_toggle.py`
  - `test/registered/unit/managers/test_scheduler_deferred_imports.py` (new)
- Files read but not changed, named in the ranked table:
  - `python/sglang/srt/layers/deep_gemm_wrapper/configurer.py`
  - `python/sglang/srt/layers/quantization/__init__.py`
  - `python/sglang/srt/hf_transformers/common.py`
  - `python/sglang/srt/arg_groups/overrides.py`
  - `python/sglang/_lazy_import.py`
- Repo guidance followed:
  - `test/registered/unit/README.md` — test placement, `register_cpu_ci`, `CustomTestCase`
  - `.claude/skills/large-class-style` (repo skill, read for this change) — `Scheduler`
    `init_*` conventions
  - `docs/docs/developer_guide/contribution_guide.mdx` — PR title format, code style
- Existing idioms reused:
  - `python/sglang/srt/entrypoints/engine.py:2202` and
    `python/sglang/srt/entrypoints/http_server.py:3580` — function-local
    `drain_notify_name` import
  - `python/sglang/benchmark/model_batch.py:388` — function-local mamba backend import
  - `python/sglang/srt/managers/scheduler.py:3111` — quoted `TYPE_CHECKING` annotation
