# Issue 59547: register the weightless RMSNorm weight as a buffer

## Summary

An `RMSNorm` built with `has_weight=False` stored its all-ones scale in a plain
Python attribute instead of PyTorch's tensor registries, so `nn.Module.to()` never
moved or cast it. The weight stayed on whatever device and in whatever dtype it was
constructed with, and a later `.to(device=..., dtype=...)` on the model left it
behind. This branch registers it with `register_buffer(..., persistent=False)`, the
pattern `Gemma4RMSNorm` already uses in the same file, so the weight follows the
module like every other tensor the module owns while staying out of `state_dict()`.

| Field | Value |
| --- | --- |
| Issue | sgl-project/sglang#59547 |
| Upstream link | https://github.com/sgl-project/sglang/issues/59547 |
| Branch | `fix/issue-59547-rmsnorm-weight-buffer` |
| Type | Fix |
| Affected modules | `python/sglang/srt/layers/layernorm.py` (`RMSNorm`), and the models that construct it with `has_weight=False`: `llama4.py`, `hrm_text.py`, `muse_glimmer.py` |

Line numbers in this document refer to this branch unless marked "on main".

## Background

### What `RMSNorm` does and what `has_weight=False` means

`RMSNorm` normalizes each token vector by its root-mean-square and then multiplies
by a learned per-channel scale:

```text
y = x / sqrt(mean(x^2) + eps) * weight
```

Some checkpoints have no learned scale at all. Llama 4's QK norm, HRM's text stack,
and MuseGlimmer's embedding and perception norms all normalize without an affine
term, which is the same as multiplying by a vector of ones. SGLang models that case
with the `has_weight=False` constructor flag, which builds a constant all-ones
`weight` so every forward path can keep multiplying unconditionally rather than
branching on "is there a weight". The constant costs one extra multiply per element
and keeps `forward_cuda`, `forward_native`, `forward_aiter`, `forward_npu`,
`forward_cpu`, and the fused kernels on a single code path.

### How `nn.Module` tracks its tensors

A `torch.nn.Module` keeps tensors in exactly three places:

- `_parameters` — trainable or checkpoint-loaded tensors, added by assigning an
  `nn.Parameter` or by calling `register_parameter()`.
- `_buffers` — tensors the module owns but does not train, added by
  `register_buffer()`. A buffer is *persistent* by default, meaning it appears in
  `state_dict()`; `persistent=False` keeps it out.
- Everything else lands in the plain instance `__dict__` and is, as far as PyTorch
  is concerned, not module state at all.

`Module.to()`, `.cuda()`, `.half()`, and `.float()` are all thin wrappers around
`Module._apply()`, and `_apply()` walks `_parameters` and `_buffers` only. A tensor
in the plain `__dict__` is invisible to it. The same is true of `state_dict()`,
`named_parameters()`, `named_buffers()`, `to_empty()`, and every SGLang path built
on top of them.

### Why the default serving path still worked

`DefaultModelLoader` builds the model inside
`with set_default_torch_dtype(model_config.dtype): with target_device:`
(`python/sglang/srt/model_loader/loader.py:992-993`). Under those two context
managers a bare `torch.ones(hidden_size)` is *already* allocated on the target
device in the model dtype, so the unregistered attribute happens to come out right
and the bug stays latent. It surfaces as soon as a module is built outside that
pairing and moved afterwards — a submodule constructed on CPU and then pushed to the
accelerator, a `model.to(dtype)` applied after construction, or a test or benchmark
harness that builds the layer directly. The fix removes the dependence on that
construction-context accident.

## Root cause / motivation

The upstream issue points at `python/sglang/srt/layers/layernorm.py:475-478`:

> In the `else` branch `self.weight` is a plain Python attribute holding a CPU
> tensor, not a registered buffer. `nn.Module.to(device=..., dtype=...)` therefore
> never moves or casts it, so it stays on CPU in its construction dtype and both
> `forward_cuda()` and `forward_native()` crash on CUDA inputs.

Both failure modes are device/dtype mismatches between the activation and the
weight:

- `forward_cuda` passes `self.weight.data` straight into `rmsnorm()` /
  `fused_add_rmsnorm()`, which require the weight to live on the same device as the
  activation.
- `forward_native` evaluates `x * self.weight`
  (`python/sglang/srt/layers/layernorm.py:1006-1009`), which raises
  "Expected all tensors to be on the same device" for a CPU weight and a CUDA
  activation.

The same file already does this correctly for the no-scale case: `Gemma4RMSNorm`
calls `register_buffer("weight", torch.ones(dim), persistent=False)`
(`python/sglang/srt/layers/layernorm.py:1704`; `:1698` on main), and
`Gemma3nRMSNorm` replaces its parameter with the identical non-persistent buffer
when `with_scale=False` (`python/sglang/srt/models/gemma3n_causal.py:46-53`).
`GemmaRMSNorm` uses the same call for its pre-folded `gemma_weight`
(`python/sglang/srt/layers/layernorm.py:1301-1303`). The fix is to match that
established in-file pattern rather than introduce a new one.

## Code walkthrough — before

`python/sglang/srt/layers/layernorm.py:475-478` (on main):

```python
        if self.has_weight:
            self.weight = nn.Parameter(torch.ones(hidden_size, dtype=weight_dtype))
        else:
            self.weight = torch.ones(hidden_size, dtype=weight_dtype)
```

Line 476 is correct: assigning an `nn.Parameter` makes `nn.Module.__setattr__`
route it into `_parameters`, so the checkpoint loader finds it through
`named_parameters()` and `_apply()` moves it.

Line 478 is the bug. `torch.ones(...)` is an ordinary tensor, so
`nn.Module.__setattr__` falls through to `object.__setattr__` and the tensor lands
in the instance `__dict__`. It is readable as `self.weight` and usable in a forward
pass, but it is not module state: no registry references it, so nothing that walks
the registries can see it.

The already-correct precedent in the same file,
`python/sglang/srt/layers/layernorm.py:1695-1698` (on main; `1701-1704` on this
branch):

```python
        if self.with_scale:
            self.weight = nn.Parameter(torch.ones(dim))
        else:
            self.register_buffer("weight", torch.ones(dim), persistent=False)
```

## Code walkthrough — after

`python/sglang/srt/layers/layernorm.py:475-484`:

```python
        if self.has_weight:
            self.weight = nn.Parameter(torch.ones(hidden_size, dtype=weight_dtype))
        else:
            # A buffer, not a plain attribute, so module .to() moves and casts it;
            # non-persistent because no checkpoint carries this all-ones weight.
            self.register_buffer(
                "weight",
                torch.ones(hidden_size, dtype=weight_dtype),
                persistent=False,
            )
```

Three decisions are worth stating, because each of the alternatives is wrong in a
way that is not obvious from the call site.

**A buffer, not a parameter.** Promoting the constant to `nn.Parameter` would also
fix `.to()`, but it would then appear in `named_parameters()`, and SGLang's
capture-sentinel gate requires that *every* floating-point parameter is rewritten
by `model.load_weights()`:
`ModelStorageManifest.unchanged_parameter_names()`
(`python/sglang/srt/model_executor/model_runner_components/startup_weight_load.py:200-231`)
fails startup for "a model that keeps an `__init__`-computed floating-point
parameter with no checkpoint entry". An all-ones scale that no checkpoint carries
is precisely that, so a parameter would trade a device bug for a startup failure.
The same function skips any manifest entry whose name does not start with
`parameter:`, which is why a buffer passes it.

**`persistent=False`, not the default.** A persistent buffer is included in
`state_dict()`. That would add a `...weight` key to every affected model's state
dict, which in turn changes the presharded-weight-cache structural signature
(`python/sglang/srt/model_loader/loader.py:2198-2208` hashes
`meta_model.state_dict()`) and would show up as an unexpected or missing key
anywhere a strict `load_state_dict` runs. `persistent=False` keeps `state_dict()`
byte-identical to before the change while still registering the tensor for
`_apply()`.

**Keep `weight_dtype` on the tensor, not on the call.** `register_buffer` has no
dtype argument; the dtype belongs to the tensor passed in. Passing
`weight_dtype=None` through to `torch.ones` keeps the previous behaviour of falling
back to `torch.get_default_dtype()`, which is what `set_default_torch_dtype` sets
during model construction.

## Flowcharts

### Figure 1 — construction and the `.to()` path

```mermaid
flowchart TD
    A["RMSNorm.__init__(hidden_size, has_weight, weight_dtype)"] --> B{"has_weight"}
    B -->|"True"| C["self.weight = nn.Parameter(ones)<br/>lands in _parameters"]
    B -->|"False (after this change)"| D["register_buffer('weight', ones, persistent=False)<br/>lands in _buffers, excluded from state_dict"]
    C --> E["model.to(device=..., dtype=...)"]
    D --> E
    E --> F["nn.Module._apply walks _parameters and _buffers"]
    F --> G["self.weight on the target device, in the target dtype"]
    G --> H["forward_cuda / forward_native / forward_aiter read self.weight.data"]
    H --> I["kernel sees matching device and dtype"]
```

**Reading it.** The constructor picks one of two registration mechanisms, and that
choice is the only difference between the two branches. Both now terminate in a
registry, so the single `.to()` call downstream reaches either one. `_apply()` is
the join point: it is the only thing that rewrites tensor residency on a module,
and it reads nothing but the two registries. Everything after the join — kernel
dispatch, dtype gates such as `x.dtype == self.weight.dtype`, and the fused QK-norm
eligibility check — operates on an already-correct tensor.

### Figure 2 — before versus after

```mermaid
flowchart LR
    subgraph BEFORE["Before: plain attribute"]
        B1["self.weight = torch.ones(hidden_size)"] --> B2["instance __dict__<br/>no registry entry"]
        B2 --> B3["nn.Module._apply skips it"]
        B3 --> B4["weight: CPU, construction dtype<br/>activation: CUDA, model dtype"]
        B4 --> B5["forward raises on the device mismatch"]
    end
    subgraph AFTER["After: non-persistent buffer"]
        A1["register_buffer('weight', ones, persistent=False)"] --> A2["_buffers['weight']<br/>_non_persistent_buffers_set"]
        A2 --> A3["nn.Module._apply converts it"]
        A3 --> A4["weight: CUDA, model dtype<br/>activation: CUDA, model dtype"]
        A4 --> A5["forward runs"]
    end
```

**Reading it.** The two columns differ only in the first step; everything after it
follows from where the tensor was filed. The left column's third row is the bug:
`_apply()` has nothing to iterate, so the weight keeps its construction residency
no matter how many times the model is moved. The right column reaches the same
`_apply()` with the tensor registered, so the move lands. Note what is *identical*
in both columns and therefore absent from the diagram: `state_dict()`,
`named_parameters()`, and every checkpoint key. `persistent=False` is what keeps
that part of the picture unchanged.

## Behavioural contract

After this change, callers may rely on:

- A `has_weight=False` `RMSNorm`'s `weight` tracks `nn.Module.to()`, `.cuda()`,
  `.half()`, `.float()`, and anything else built on `Module._apply()`, exactly as a
  `has_weight=True` weight does.
- `weight` appears in `named_buffers()` and in `module._buffers`, and is a member of
  `module._non_persistent_buffers_set`.
- `weight` does **not** appear in `state_dict()` or `named_parameters()`. Checkpoint
  key sets, strict `load_state_dict` results, and the presharded structural
  signature are unchanged.
- Assigning a plain tensor over `self.weight` on such an instance keeps it a
  non-persistent buffer (PyTorch's `__setattr__` writes through to `_buffers`);
  assigning an `nn.Parameter` replaces the buffer with a parameter.

Intentionally unchanged:

- `self.has_weight` remains the attribute every consumer branches on. Nothing reads
  the Python type of `self.weight` to decide whether a scale exists —
  `python/sglang/srt/layers/qk_norm.py:172-179` and
  `python/sglang/srt/layers/layer_boundary/fusions/norm.py:12-18` both gate on
  `has_weight`, and both keep declining the fused path for a weightless norm.
- The `has_weight=True` branch, its `nn.Parameter`, and every weight-loading path
  that reaches it.
- The numerical result of every forward method. The weight's value is still
  all-ones; only where PyTorch files the tensor changed.
- `MuseSpark1xRMSNorm` (`python/sglang/srt/layers/muse_spark/muse_spark_layers.py:68-85`),
  which has its own `has_weight` flag and sets `self.weight = None` when it is
  false. It is a separate `nn.Module`, not an `RMSNorm` subclass, and needs no fix.

## Testing and verification

### What was run

- `/workshop/tools/run-precommit.sh` over both changed files: every hook passed, none
  rewrote a file.
- `python3.13 -m compileall -q` over both changed files: clean.
- The repo's own CI-registration parser,
  `sglang.test.ci.ci_register.ut_parse_one_file`, loaded directly from its file
  (it imports only the standard library) and run against the new test. It reports
  `has_main_entry: True` and
  `backend=HWBackend.CPU, suite=base-a-test-cpu, est_time=2.0`, and
  `base-a-test-cpu` is listed in `test/run_suite.py:37`.
- A standalone PyTorch 2.4.1 script that reproduces the two constructor branches as
  bare `nn.Module` subclasses, without importing sglang. It confirms the behaviour
  the fix depends on and the blast radius it must not disturb:

  ```text
  before: dtype after .to(bfloat16) = torch.float32
  before: named_buffers            = []
  before: device after .to(device='meta') = cpu
  after:  dtype after .to(bfloat16) = torch.bfloat16
  after:  named_buffers            = ['weight']
  after:  device after .to(device='meta') = meta
  after:  state_dict keys          = []
  after:  named_parameters         = []
  reassign plain tensor -> still a buffer: True
  strict load of a pre-fix state_dict into the post-fix module: All keys matched
  ```

  `meta` stands in for an accelerator: it exercises the same `Module._apply()` path
  and is the only non-CPU device available here.

### What was not run

- **The new unit test has not been executed.** This sandbox has no GPU and cannot
  install sglang, so `sglang.srt.layers.layernorm` cannot be imported at all. The
  test is written from static reading of the module and of the sibling CPU test
  `test/registered/unit/layers/test_layernorm_allreduce_fusion.py`, which imports
  the same module under the same `base-a-test-cpu` registration. A reviewer should
  run:

  ```bash
  python3 test/registered/unit/layers/test_layernorm_weight_buffer.py
  ```

  and confirm it fails on `python/sglang/srt/layers/layernorm.py` as it is on main
  (`test_weight_follows_module_to` should report `torch.float32`) and passes with
  this change.
- No forward pass, on any device. No `rmsnorm` / `fused_add_rmsnorm` kernel was
  invoked.
- No model was loaded and no server was launched, so the end-to-end behaviour of
  Llama 4 QK norm, HRM text, and MuseGlimmer is unverified here. The
  accuracy-bearing check a reviewer with hardware should run is a short serve of one
  affected model, for example Llama 4 with QK norm enabled, against its cookbook
  deployment.
- No performance measurement. None is claimed; the change moves a tensor between
  PyTorch registries and does not touch any kernel.

## Risk, blast radius and rollback

### Who constructs a weightless `RMSNorm`

Confirmed against the tree (`has_weight=False` on
`sglang.srt.layers.layernorm.RMSNorm`):

| File | Site | Norm |
| --- | --- | --- |
| `python/sglang/srt/models/llama4.py` | 240-244 | QK norm, `head_dim` wide |
| `python/sglang/srt/models/hrm_text.py` | 261-265 | `input_layernorm`, `post_attention_layernorm` |
| `python/sglang/srt/models/hrm_text.py` | 316-318 | `final_norm` |
| `python/sglang/srt/models/muse_glimmer.py` | 254-258 | QK norm |
| `python/sglang/srt/models/muse_glimmer.py` | 387 | `embed_norm` |
| `python/sglang/srt/models/muse_glimmer.py` | 995 | `perception_emb_norm` |

The upstream issue also names `muse_spark.py`. That file's `has_weight=False` sites
build `MuseSpark1xRMSNorm`, a separate `nn.Module` that sets `self.weight = None`
rather than a ones tensor, so it never had this bug; the same applies to
`muse_spark_omni.py:194-198` and `rocm_muse_spark/model.py`. No other construction
site exists: every `has_weight=` use in the repository is a keyword argument, and
the exhaustive grep is in the PR body.

### What the registration change can disturb

- **`state_dict()` / checkpoint keys:** unchanged, by `persistent=False`. Verified
  empirically in the standalone script above.
- **`named_parameters()`:** unchanged. A plain attribute was never in it and a
  non-persistent buffer is not either, so the `params_dict = dict(self.named_parameters())`
  loops in `hrm_text.py:466` and `muse_glimmer.py:895` see exactly what they saw
  before, as does the capture-sentinel gate.
- **`named_buffers()`:** this is the one registry that gains an entry. Two SGLang
  consumers walk it:
  - `python/sglang/srt/model_loader/post_load.py:28-38` stages every registered
    tensor to a processing device and restores it. It records the original slot for
    an existing non-persistent buffer and restores to that slot's origin device, so
    the net effect is a no-op for this tensor.
  - `python/sglang/srt/model_executor/weight_checker.py:277-287` folds buffers into
    its per-rank checksum. The new entry is a deterministic all-ones tensor, so it
    contributes the same hash on every rank and the cross-rank comparison still
    agrees. Absolute checksums recorded before this change will differ from
    checksums recorded after it, which matters only if someone compares a stored
    value across the change.
- **Type-based branching:** none exists. No code in the repository tests
  `isinstance(norm.weight, nn.Parameter)` or otherwise branches on the attribute's
  type; the two consumers that care read `has_weight` instead.
- **Subclasses that set `self.weight` themselves:** `RMSNorm`'s subclasses are
  `Gemma3nRMSNorm`, `Glm4vRMSNorm` and its subclass `GlmOcrRMSNorm`, plus
  `MingRMSNorm` and `Qwen3_5RMSNormGated` under `multimodal_gen`. Only
  `Gemma3nRMSNorm` touches `self.weight`, and it does so on the `has_weight=True`
  path (`super().__init__(dim, eps=eps)` leaves the default), so it deletes a
  parameter and registers a buffer exactly as before. No subclass reaches the
  `has_weight=False` branch, so no double registration is possible. For
  completeness, the standalone script also checks that `del` followed by
  `register_buffer` on an already-buffered slot works.

### Residual risk

`LayeredModelLoader` builds the model under `with torch.device("meta")` and
materializes it with `module.to_empty(device=target_device, recurse=False)`
(`python/sglang/srt/model_loader/loader.py:1300-1340`). `to_empty()` allocates
*uninitialized* storage for registered tensors, so a weightless norm under that
loader would get garbage instead of ones, where before the change it would have
stayed a meta tensor and failed loudly. This is not reachable today: that loader
requires a `load_weights_to_module` method, and the only model that implements one
is `python/sglang/srt/models/torch_native_llama.py:424`, which never uses
`has_weight=False`. It becomes reachable if a weightless-norm model ever gains
layered loading, and it is the one scenario in which this change converts a loud
failure into a silent one.

### Rollback

Revert the single hunk in `python/sglang/srt/layers/layernorm.py` and delete
`test/registered/unit/layers/test_layernorm_weight_buffer.py`. There is no
migration, no persisted state, and no flag to unset.

## References

- Upstream issue: [sgl-project/sglang#59547](https://github.com/sgl-project/sglang/issues/59547)
- Changed: `python/sglang/srt/layers/layernorm.py:475-484`
- Added: `test/registered/unit/layers/test_layernorm_weight_buffer.py`
- In-file precedent: `python/sglang/srt/layers/layernorm.py:1701-1704`
  (`Gemma4RMSNorm`), `:1301-1303` (`GemmaRMSNorm.gemma_weight`)
- Related precedent: `python/sglang/srt/models/gemma3n_causal.py:46-53`
- Construction sites: `python/sglang/srt/models/llama4.py:240-244`,
  `python/sglang/srt/models/hrm_text.py:261-265`,
  `python/sglang/srt/models/hrm_text.py:316-318`,
  `python/sglang/srt/models/muse_glimmer.py:254-258`,
  `python/sglang/srt/models/muse_glimmer.py:387`,
  `python/sglang/srt/models/muse_glimmer.py:995`
- Consumers checked: `python/sglang/srt/layers/qk_norm.py:172-179`,
  `python/sglang/srt/layers/layer_boundary/fusions/norm.py:12-18`,
  `python/sglang/srt/model_loader/post_load.py:28-38`,
  `python/sglang/srt/model_executor/weight_checker.py:277-287`,
  `python/sglang/srt/model_executor/model_runner_components/startup_weight_load.py:200-231`,
  `python/sglang/srt/model_loader/loader.py:2198-2208`
- Sibling CPU test used as the placement and registration model:
  `test/registered/unit/layers/test_layernorm_allreduce_fusion.py`
- Repo rules and skills followed: `.claude/rules/comment-style.md`,
  `.claude/rules/general-code-style.md`, `.claude/rules/unit-test-admission.md`,
  `.claude/skills/write-sglang-test/SKILL.md`, `test/registered/unit/README.md`
