# OLMo-2 and Exaone4 pick fa3 on Ampere/Ada with an FP8 KV cache

## Summary

Upstream issue sgl-project/sglang#59545 reports that serving OLMo-2 with
`--kv-cache-dtype fp8_e4m3` and no explicit `--attention-backend` crashes on the
first generation and takes the scheduler down with SIGQUIT. The per-model
override for OLMo-2 (and the identical one for Exaone4) selected `fa3` for every
CUDA device with `80 <= device_sm < 100` without looking at the KV cache dtype,
and FlashAttention below SM90 reads fp16/bf16 pages only. This branch makes both
ladders consult the resolved KV cache dtype and fall through to `triton`, the
same backend the generic `fa3` + FP8 fallback already picks.

| Field | Value |
| --- | --- |
| Issue | sgl-project/sglang#59545 |
| Upstream link | https://github.com/sgl-project/sglang/issues/59545 |
| Branch | `issue-59545-fa3-fp8-kv-override` |
| Type | Fix |
| Affected modules | `python/sglang/srt/arg_groups/model_override_base.py`, `python/sglang/srt/arg_groups/model_overrides/olmo2.py`, `python/sglang/srt/arg_groups/model_overrides/exaone.py` |

## Background

SGLang resolves server arguments in a pipeline before any worker starts. Three
stages matter here, in this order
(`python/sglang/srt/arg_groups/pipeline.py:280`, `:297`):

1. **Model overrides.** `handle_model_specific_adjustments` runs every provider
   registered for the checkpoint's architecture. A provider receives
   `(server_args, hf_config)`, reads through a live `resolving_view`, and returns
   a `{field: value}` dict of declarations. It never writes `server_args`.
2. **Attention-backend compatibility.** `handle_attention_backend_compatibility`
   runs a chain of post-process passes over the state the overrides left behind.
   One of them, `_attention_backend_default`, fills `attention_backend` from
   `get_default_attn_backend` — but only when nothing has set it yet.
3. The remaining hooks (KV cache, memory, CUDA graph) resolve on top.

Because stage 2's default fill is conditional, a model override that sets
`attention_backend` preempts the generic selection entirely. That is the point
of a model override, and also the way this bug entered.

Two more concepts the rest of this page uses:

- **`device_sm`** is the platform fact `major * 10 + minor` of the CUDA compute
  capability (`python/sglang/srt/utils/device.py:922`). Ampere data-center is 80,
  Ampere consumer 86, Ada 89, Hopper 90, Blackwell 100/103, consumer Blackwell
  120. A range test of `80 <= device_sm < 100` therefore covers Ampere, Ada
  **and Hopper**.
- **`--kv-cache-dtype`** selects the storage dtype of the KV pool. The declared
  choices are `auto`, `fp8_e5m2`, `fp8_e4m3`, `mxfp8`, `bf16`, `bfloat16`,
  `int8`, `nvfp4`, `fp4_mx_block16`, `fp4_e4m3_block16`
  (`python/sglang/srt/arg_groups/choices.py:74`). Of these, `fp8_e4m3` and
  `fp8_e5m2` are the two that hand an attention backend raw FP8 pages with no
  earlier hardware gate. `mxfp8` is already refused outside SM90/SM100+
  (`python/sglang/srt/arg_groups/kv_cache_hook.py:116`), `nvfp4` outside
  Blackwell (`python/sglang/srt/arg_groups/kv_cache_hook.py:257`),
  `fp4_e4m3_block16` outside the Qwen4-Exp QSA backend
  (`python/sglang/srt/arg_groups/kv_cache_hook.py:236`), and `int8` exists only
  as the packed DSA record.

The `fa3` backend in SGLang is the sgl-kernel FlashAttention build. It compiles
for SM80 and up, and it casts Q to the KV pool's dtype so the main matmul is a
same-dtype MMA. Below SM90 the kernel has no FP8 MMA path, so it rejects the
dtype at launch:

```text
RuntimeError: FlashAttention on Ampere/Ada cards only supports fp16 and bf16 data type
```

The exception is raised inside the forward, after the server reports "ready", so
it surfaces as a dead scheduler on the first request rather than as a startup
error.

## Root cause / motivation

`python/sglang/srt/arg_groups/model_overrides/olmo2.py` and
`python/sglang/srt/arg_groups/model_overrides/exaone.py` carried the same
three-arm ladder, keyed on hardware only:

- SM100 (Blackwell) -> `trtllm_mha`
- `80 <= device_sm < 100` -> `fa3`
- anything else -> `triton`

The second arm is the problem. It is true for SM80, SM86, SM89 **and** SM90, so
it hands `fa3` an FP8 KV cache on three generations that cannot read one. The
first arm is correct, and so is the third.

Three facts establish that the override, not the generic path, is responsible:

- `get_default_attn_backend`
  (`python/sglang/srt/arg_groups/model_override_base.py:424` after this change,
  `:407` before it) selects `fa3` for an MHA model only under
  `get_platform().is_sail or get_platform().is_hopper_with_cuda_12_3`, i.e. SAIL
  or SM90 with CUDA >= 12.3. On Ampere and Ada it falls to `flashinfer` when
  FlashInfer is importable and the head dims fit, else `triton`. **Had the
  override not preempted stage 2, the launch would never have reached `fa3`.**
  This matches the issue's own observation that Qwen3, which registers no
  override, serves the same configuration.
- The tree already encodes "fa3 cannot take this KV cache dtype" as a
  post-process pass, `_attention_backend_fa3_fp8_fallback`
  (`python/sglang/srt/arg_groups/overrides.py:1644`), which demotes a resolved
  `fa3` + `fp8_e5m2` pair to `triton` with a warning. It runs after the model
  overrides, so `--kv-cache-dtype fp8_e5m2` was in fact already corrected for
  OLMo-2 and Exaone4. The uncovered case was `fp8_e4m3` below SM90.
- The same shape appears for SAIL in `_sail_flashmla_fp8_kv_cache_fallback`
  (`python/sglang/srt/arg_groups/platform_hook.py:433`), which tests
  `view.kv_cache_dtype not in ("fp8_e4m3", "fp8_e5m2")` — the same two-element
  set this change uses.

`fa3` on SM90 does read an `fp8_e4m3` KV cache; that is why Hopper is the
default FP8 serving target and why `fa4_casts_fp8_kv`
(`python/sglang/srt/mem_cache/kv_cache_dtype.py:52`) is written against
`device_capability[0] == 9`. The fix must therefore key on SM90, not on "not
Blackwell".

## Code walkthrough — before

`python/sglang/srt/arg_groups/model_overrides/olmo2.py:19` on `main`:

```python
    if cfg.attention_backend is None:
        if get_platform().is_cuda and get_platform().is_sm100:
            overrides["attention_backend"] = "trtllm_mha"
        elif get_platform().is_cuda and 80 <= get_platform().device_sm < 100:
            # Problem: true for SM80/86/89 as well as SM90, and nothing here
            # reads cfg.kv_cache_dtype.
            overrides["attention_backend"] = "fa3"
        else:
            overrides["attention_backend"] = "triton"
```

`python/sglang/srt/arg_groups/model_overrides/exaone.py:24` on `main`, inside
`if hf_config.sliding_window_pattern is not None:`:

```python
        if resolving_view(server_args).attention_backend is None:
            if get_platform().is_cuda and get_platform().is_sm100:
                overrides["attention_backend"] = "trtllm_mha"
            elif get_platform().is_cuda and 80 <= get_platform().device_sm < 100:
                # Same ladder, same blind spot.
                overrides["attention_backend"] = "fa3"
            else:
                overrides["attention_backend"] = "triton"
```

The generic default these two preempt,
`python/sglang/srt/arg_groups/model_override_base.py:441` on `main`:

```python
        if (
            get_platform().is_sail or get_platform().is_hopper_with_cuda_12_3
        ) and is_no_spec_infer_or_topk_one(resolved_view(server_args)):
            return "fa3"
```

Note `is_hopper_with_cuda_12_3`: the generic path reaches `fa3` on compute
capability major 9 only.

## Code walkthrough — after

A single predicate carries the hardware fact, placed with the other
backend-capability helpers in the module both override files already import
from. `python/sglang/srt/arg_groups/model_override_base.py:407`:

```python
# The two --kv-cache-dtype choices that store raw FP8 pages; mxfp8 and the fp4
# recipes are refused earlier by the kv-cache hooks.
_FP8_KV_CACHE_DTYPES = ("fp8_e4m3", "fp8_e5m2")


def fa3_serves_kv_cache_dtype(kv_cache_dtype: str) -> bool:
    """Whether fa3 on this GPU reads a KV cache of this dtype.

    FP8 pages need SM90: the FlashAttention build below it takes fp16/bf16 Q/K
    only and aborts on the first forward with "FlashAttention on Ampere/Ada
    cards only supports fp16 and bf16 data type". SM90 itself reads e4m3 only,
    and `_attention_backend_fa3_fp8_fallback` drops a resolved fa3 + e5m2 pair
    to triton after the model overrides run.
    """
    return kv_cache_dtype not in _FP8_KV_CACHE_DTYPES or get_platform().device_sm >= 90
```

Decisions behind that body:

- **`device_sm >= 90`, not `not is_sm100`.** The affected range is exactly
  SM80 through SM89. Writing the bound as 90 keeps Hopper on `fa3`, which is the
  configuration FP8 KV is normally deployed on; a "not Blackwell" test would
  have demoted Hopper and cost real throughput.
- **`device_sm`, not `is_sm90`.** The call sites already branch on `device_sm`,
  and `is_sm90_supported()` additionally requires CUDA >= 12.3. Mixing the two
  facts inside one ladder would make SM90 with CUDA 12.1 take the `fa3` arm from
  the range test while the predicate said no, which reads as a contradiction.
- **Two dtypes, named explicitly.** This is the set
  `_sail_flashmla_fp8_kv_cache_fallback` uses. The other quantized choices have
  their own earlier gates (see Background), so widening the tuple here would add
  dead conditions rather than coverage.
- **A predicate, not a second fallback pass.** The brief for this change was to
  fix the two ladders. A shared predicate keeps the new fact in one place while
  leaving the ladders' own structure — and their existing `else: "triton"` —
  untouched.

`python/sglang/srt/arg_groups/model_overrides/olmo2.py:20`:

```python
    if cfg.attention_backend is None:
        if get_platform().is_cuda and get_platform().is_sm100:
            overrides["attention_backend"] = "trtllm_mha"
        elif (
            get_platform().is_cuda
            and 80 <= get_platform().device_sm < 100
            and fa3_serves_kv_cache_dtype(cfg.kv_cache_dtype)
        ):
            overrides["attention_backend"] = "fa3"
        else:
            overrides["attention_backend"] = "triton"
```

The new conjunct is added to the `fa3` arm rather than to the `if` above it, so
a rejected FP8 configuration falls through to the ladder's own `else` and lands
on `triton`. That is the same backend `_attention_backend_fa3_fp8_fallback`
chooses for `fa3` + FP8, and the Triton attention kernels read an `fp8_e4m3`
pool directly (`python/sglang/kernels/ops/attention/extend_attention.py:1044`).

`python/sglang/srt/arg_groups/model_overrides/exaone.py:26`:

```python
        if cfg.attention_backend is None:
            if get_platform().is_cuda and get_platform().is_sm100:
                overrides["attention_backend"] = "trtllm_mha"
            elif (
                get_platform().is_cuda
                and 80 <= get_platform().device_sm < 100
                and fa3_serves_kv_cache_dtype(cfg.kv_cache_dtype)
            ):
                overrides["attention_backend"] = "fa3"
            else:
                overrides["attention_backend"] = "triton"
```

Exaone4 also gained `cfg = resolving_view(server_args)` at the top of
`_exaone_overrides` (`python/sglang/srt/arg_groups/model_overrides/exaone.py:18`)
so both the backend read and the KV dtype read go through one view, matching
every other override module. `resolving_view` returns a live view, so hoisting it
changes nothing about what is read.

## Flowcharts

### Resolution path a bare OLMo-2 launch takes

```mermaid
flowchart TD
    A["launch: --kv-cache-dtype fp8_e4m3<br/>no --attention-backend"] --> B["pipeline.py:280<br/>handle_model_specific_adjustments"]
    B --> C{"provider registered<br/>for this architecture?"}
    C -->|"no (Qwen3)"| E
    C -->|"yes (Olmo2, Exaone4)"| D["_olmo2_overrides / _exaone_overrides<br/>backend ladder"]
    D --> D1{"attention_backend<br/>declared?"}
    D1 -->|yes| F
    D1 -->|no| E
    E["pipeline.py:297<br/>_attention_backend_default<br/>-> get_default_attn_backend"] --> E1{"SAIL or<br/>is_hopper_with_cuda_12_3?"}
    E1 -->|yes| E2["fa3"]
    E1 -->|no| E3["flashinfer, else triton"]
    E2 --> F
    E3 --> F
    F["_attention_backend_fa3_fp8_fallback<br/>overrides.py:1644"] --> G{"fa3 and<br/>kv_cache_dtype == fp8_e5m2?"}
    G -->|yes| H["triton"]
    G -->|no| I["keep the resolved backend"]
    H --> J["workers start"]
    I --> J
```

Caption: where the two overrides sit in argument resolution, and which later
pass could still correct them.

Reading it: the architecture decides whether stage 1 declares a backend. If it
does, the `D1 -> F` edge skips `get_default_attn_backend` entirely, which is why
an override's ladder is the only hardware check that runs for OLMo-2 and
Exaone4. The one safety net downstream, `_attention_backend_fa3_fp8_fallback`,
tests `fp8_e5m2` only — so an `fp8_e4m3` cache on an Ampere card reached
`workers start` with `fa3` selected, and died on the first forward. Qwen3 takes
the `C -> E` edge, lands on `flashinfer` or `triton`, and serves, which is the
asymmetry the issue reports.

### Backend ladder decision table, before and after

```mermaid
flowchart LR
    subgraph BEFORE["before: hardware only"]
        direction TB
        B1["device_sm 80 / 86 / 89<br/>kv auto or bf16"] --> BF3["fa3"]
        B2["device_sm 80 / 86 / 89<br/>kv fp8_e4m3"] --> BF3
        B3["device_sm 80 / 86 / 89<br/>kv fp8_e5m2"] --> BF3
        B4["device_sm 90<br/>kv fp8_e4m3"] --> BF3
        B5["device_sm 100<br/>any kv"] --> BTR["trtllm_mha"]
        B6["device_sm 120 or non-CUDA<br/>any kv"] --> BTN["triton"]
        BF3 --> BX["SM8x + FP8:<br/>RuntimeError on first forward"]
    end
    subgraph AFTER["after: hardware and KV dtype"]
        direction TB
        A1["device_sm 80 / 86 / 89<br/>kv auto or bf16"] --> AF3["fa3"]
        A2["device_sm 80 / 86 / 89<br/>kv fp8_e4m3"] --> ATN["triton"]
        A3["device_sm 80 / 86 / 89<br/>kv fp8_e5m2"] --> ATN
        A4["device_sm 90<br/>kv fp8_e4m3"] --> AF3
        A5["device_sm 100<br/>any kv"] --> ATR["trtllm_mha"]
        A6["device_sm 120 or non-CUDA<br/>any kv"] --> ATN
    end
```

Caption: the full decision table of the OLMo-2 and Exaone4 ladder, before and
after, as (SM range x KV cache dtype) -> backend.

Reading it: only rows `A2` and `A3` move. Everything else — bf16 on Ampere,
every dtype on Hopper, Blackwell, consumer Blackwell, and non-CUDA devices —
resolves to exactly the backend it resolved to before. `B3` moved in effect
already, because `_attention_backend_fa3_fp8_fallback` demoted it one stage
later; after this change it is decided in the ladder, so the warning that fires
is no longer needed for these two families. `B2` is the row the issue filed:
previously the only row that reached a crash.

## Behavioural contract

What callers may rely on after this change:

- For `Olmo2ForCausalLM`, and for the Exaone families with a sliding-window
  pattern, a launch that sets no `--attention-backend` and asks for
  `--kv-cache-dtype fp8_e4m3` or `fp8_e5m2` resolves `attention_backend` to
  `triton` on compute capability 8.0 through 8.9.
- Hopper (compute capability 9.0) keeps `fa3` for every KV cache dtype it
  accepted before, including `fp8_e4m3`.
- Blackwell keeps `trtllm_mha`, consumer Blackwell and non-CUDA devices keep
  `triton`, for every KV cache dtype.
- An explicit `--attention-backend fa3` is still honoured. These overrides only
  fill an unset field; the issue's own workaround (`--attention-backend triton`)
  worked for the same reason.
- `fa3_serves_kv_cache_dtype` is importable from
  `sglang.srt.arg_groups.model_override_base` and takes the `--kv-cache-dtype`
  string, reading the current GPU through `get_platform()`.

Intentionally left unchanged:

- `get_default_attn_backend` and `_attention_backend_fa3_fp8_fallback`. The
  generic path never selected `fa3` below SM90 in the first place, and the
  `fp8_e5m2` fallback still guards every other family and every explicit
  `--attention-backend fa3`.
- The other override providers that can still select `fa3` below SM90 without
  reading the KV cache dtype. They are listed under "Risk" and are out of scope
  for this change.
- The `80 <=` lower bound of both ladders. A pre-Ampere CUDA device still takes
  the `else` arm and lands on `triton`.
- `auto` is treated as a non-FP8 dtype here. See "Risk".

## Testing and verification

Added: `TestFa3Fp8KvCacheBackendLadders` in
`test/registered/unit/test_model_overrides.py:2736`. It calls
`_olmo2_overrides` and `_exaone_overrides` directly with a `SimpleNamespace`
config and a stub `hf_config`, inside `override_platform(...)`, and asserts the
resolved `attention_backend` across six (SM, KV dtype) rows:
`(80, auto) -> fa3`, `(86, bfloat16) -> fa3`, `(89, fp8_e4m3) -> triton`,
`(86, fp8_e5m2) -> triton`, `(90, fp8_e4m3) -> fa3`, `(100, fp8_e4m3) ->
trtllm_mha`. The last two rows are the non-regression guards: Hopper must keep
`fa3`, and the Blackwell arm must still be taken before the KV dtype is
consulted. The case joins the existing file rather than starting a new one, so
it inherits that file's `register_cpu_ci(est_time=12, suite="base-a-test-cpu")`.

Run by a reviewer:

```bash
python3 -m pytest test/registered/unit/test_model_overrides.py \
  -k TestFa3Fp8KvCacheBackendLadders -v
```

What was actually run here:

```bash
/usr/bin/python3.13 -m compileall -q \
  python/sglang/srt/arg_groups/model_override_base.py \
  python/sglang/srt/arg_groups/model_overrides/olmo2.py \
  python/sglang/srt/arg_groups/model_overrides/exaone.py \
  test/registered/unit/test_model_overrides.py
# plus the repo pre-commit suite over the same four files: all hooks pass
```

The ladder's truth table was also reproduced in a standalone script that
re-implements the three arms and the predicate without importing `sglang`, to
confirm the six expected rows and that SM75 and SM120 keep `triton`.

**What was not run, and why.** The sandbox has no GPU and `sglang` is not
installed and cannot be installed there, so:

- `TestFa3Fp8KvCacheBackendLadders` is **unrun**. It imports
  `sglang.srt.arg_groups.model_overrides`, which the sandbox cannot provide. It
  is written against the conventions of the sibling cases in the same file
  (`TestBeamMoeRunnerDefaults`, `test_inkling2_mxfp8_kv_on_sm90`) but it has not
  executed once.
- The per-admission-criteria step "verify the case fails on the pre-fix code"
  was done by reasoning and by the standalone truth-table script, not by
  running the test against `main`.
- No server was launched, so the original `RuntimeError` was not reproduced and
  the fixed configuration was not served end to end. A reviewer with an A100,
  L40S or RTX 4090 should run:

  ```bash
  python3 -m sglang.launch_server --model-path allenai/OLMo-2-1124-7B-Instruct \
    --kv-cache-dtype fp8_e4m3 --port 30000
  # then one completion request; the log must report
  # "Attention backend not specified" resolving to triton, and the request must
  # return instead of killing the scheduler.
  ```

No accuracy or performance number is quoted anywhere on this page, because none
was measured. `TODO: measure OLMo-2 FP8-KV throughput on triton versus an
explicit flashinfer backend on an A100 before recommending either in the
cookbook.`

## Risk, blast radius and rollback

Affected hardware: NVIDIA compute capability 8.0-8.9 (A100, A30, A10, RTX 30xx,
L4, L40S, RTX 40xx) only, and only for `Olmo2ForCausalLM` and the Exaone
families with `sliding_window_pattern`, and only when `--attention-backend` is
unset and `--kv-cache-dtype` is an FP8 variant. Every other combination resolves
identically. Hopper, Blackwell, ROCm, XPU, NPU and CPU are untouched.

Residual risk:

- **`--kv-cache-dtype auto` can still resolve to FP8.** When the checkpoint's
  quantization config carries `kv_cache_quant_algo == "FP8"`,
  `configure_kv_cache_dtype`
  (`python/sglang/srt/mem_cache/kv_cache_dtype.py:100`) builds an `fp8_e4m3`
  pool from `auto`. The override runs long before that, sees the string `auto`,
  and keeps `fa3`. An FP8-KV OLMo-2 checkpoint on an Ampere card would still
  crash the same way. Fixing that needs the quantization config at
  model-override time and is a larger change than this issue asks for.
- **Other override providers carry the same blind spot** and are deliberately
  not touched here:
  - `python/sglang/srt/arg_groups/model_overrides/minimax_m3.py:119` — the
    MiniMax-M3.1 NVFP4 path selects `fa3` under `not get_platform().is_blackwell`,
    which includes SM80-89.
  - `python/sglang/srt/arg_groups/model_overrides/minimax_m3.py:101` — the same
    `"trtllm_mha" if is_blackwell else "fa3"` shape for
    `speculative_draft_attention_backend`.
  - `python/sglang/srt/arg_groups/model_overrides/iquest_q1.py:43` — IQuest Q1
    forces `fa3` on every SM, and rejects any other backend, because it reads its
    attention sink out of the FA3 softmax LSE. An FP8 KV cache there needs a
    validation error, not a fallback.
  - `python/sglang/srt/arg_groups/model_overrides/minicpm.py:30` — maps
    `minicpm_flashattn` to `"fa4" if is_blackwell else "fa3"` under
    `SGLANG_MINICPM_FORCE_DENSE`. Narrower, since the user named the backend.

  Checked and **not** affected, because they gate on `is_sm90`:
  `gpt_oss.py:28`, `llama4.py:26`, `flint.py:59`, and the Hopper arm of
  `minimax_m3.py:217`.
- The predicate reads `get_platform().device_sm`, which answers from NVML for
  device 0 before `torch.cuda` is initialized. With `--base-gpu-id` pointing at a
  different architecture, this reports the wrong capability — a pre-existing
  property of both ladders' range test, not something this change introduces.

Rollback: revert the commit. The change is three small edits plus one test
class; reverting the predicate and the two `and fa3_serves_kv_cache_dtype(...)`
conjuncts restores the previous behaviour exactly.

## References

- Upstream issue: sgl-project/sglang#59545
- `python/sglang/srt/arg_groups/model_overrides/olmo2.py`
- `python/sglang/srt/arg_groups/model_overrides/exaone.py`
- `python/sglang/srt/arg_groups/model_override_base.py` —
  `fa3_serves_kv_cache_dtype`, `get_default_attn_backend`
- `python/sglang/srt/arg_groups/overrides.py:1644` —
  `_attention_backend_fa3_fp8_fallback`, the existing "fa3 cannot take this KV
  dtype" precedent
- `python/sglang/srt/arg_groups/platform_hook.py:433` —
  `_sail_flashmla_fp8_kv_cache_fallback`, source of the two-element FP8 set
- `python/sglang/srt/arg_groups/kv_cache_hook.py` — the mxfp8, nvfp4 and
  fp4_e4m3_block16 hardware gates
- `python/sglang/srt/arg_groups/choices.py:74` — `BUILT_IN_KV_CACHE_DTYPES`
- `python/sglang/srt/mem_cache/kv_cache_dtype.py` — `fa4_casts_fp8_kv`,
  `configure_kv_cache_dtype`
- `test/registered/unit/test_model_overrides.py`
- Repo rules followed: `.claude/rules/comment-style.md`,
  `.claude/rules/general-code-style.md`,
  `.claude/rules/unit-test-admission.md`,
  `.claude/skills/write-sglang-test/SKILL.md`, `test/registered/unit/README.md`
