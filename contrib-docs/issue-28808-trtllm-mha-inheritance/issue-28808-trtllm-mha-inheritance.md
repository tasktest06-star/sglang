# Issue 28808 — TRTLLMHAAttnBackend should not inherit from FlashInferAttnBackend

## 1. Summary

`TRTLLMHAAttnBackend` subclassed `FlashInferAttnBackend` but overrode every
attention method, so the only thing the inheritance bought was the parent's
`__init__`. That constructor also built three prefill wrapper sets, a decode
wrapper set, two `FlashInferIndicesUpdater*` objects and the shared
`flashinfer_workspace` buffer, none of which the TRT-LLM kernels ever touch.
This branch re-parents the class to `AttentionBackend` and binds the pool
plumbing that was genuinely shared directly in the child `__init__`, the way
every other leaf backend binds it.

| Field | Value |
| --- | --- |
| Issue | `sgl-project/sglang#28808` — "Refactor: TRTLLMHAAttnBackend should not inherit from FlashInferAttnBackend when reuse is small" (label: good first issue) |
| Upstream link | <https://github.com/sgl-project/sglang/issues/28808> |
| Branch | `refactor/issue-28808-trtllm-mha-inheritance` |
| Type | Refactor (behaviour preserving) |
| Affected modules | `python/sglang/srt/layers/attention/trtllm_mha_backend.py`, `python/sglang/srt/layers/attention/flashinfer_backend.py` (one annotation), two registered tests |

## 2. Background

### What an attention backend is in SGLang

A *forward pass* through a decoder layer computes attention over a KV cache that
SGLang keeps in a paged pool. The arithmetic is done by a vendor kernel —
FlashAttention, FlashInfer, Triton, TensorRT-LLM — and each kernel family wants
its inputs in a different shape: some want a `kv_indptr`/`kv_indices` CSR pair,
some want a `[batch, pages]` page table, some want a pre-planned "wrapper"
object that caches a tiling decision.

An *attention backend* is the adapter between SGLang's scheduler state and one
kernel family. It is a plain Python object created once per model runner, and it
has three jobs:

1. **Bind the pools.** `req_to_token_pool` maps a request slot to its token
   slots; `token_to_kv_pool` owns the KV tensors; `runner_ids` translates
   virtual token ids to physical slots. Every backend stores references to
   these, because its per-iteration metadata is built from them.
2. **Build per-iteration metadata** (`init_forward_metadata*`), including the
   CUDA-graph variants (`init_cuda_graph_state`).
3. **Run the kernel** (`forward_extend`, `forward_decode`), dispatched from
   `AttentionBackend.forward`.

The base class is `AttentionBackend` in
`python/sglang/srt/layers/attention/base_attn_backend.py:85`. It has no
`__init__`; it declares the contract (the three metadata hooks, `forward`, the
capability flags such as `needs_cpu_seq_lens`) and a handful of defaults.

### The two backends in play

`FlashInferAttnBackend` (`flashinfer_backend.py:357`) drives FlashInfer's
general kernels. Those kernels are *planned*: you construct a
`BatchPrefillWithPagedKVCacheWrapper`, call `plan(...)` with the batch's
indptr arrays, then `run(...)`. So its `__init__` builds wrapper objects and the
`FlashInferIndicesUpdaterPrefill` / `FlashInferIndicesUpdaterDecode` helpers
that fill the indptr arrays before each `plan`.

`TRTLLMHAAttnBackend` (`trtllm_mha_backend.py:224`) drives FlashInfer's
*TensorRT-LLM* MHA entry points — `trtllm_batch_decode_with_kv_cache`,
`trtllm_batch_context_with_kv_cache`, `trtllm_fmha_v2_prefill` and XQA. These
take a `[batch, max_pages]` page table and a workspace buffer directly; there is
no plan step and no wrapper object. The backend builds the page table on device
(`_fill_page_table_device`) so it never needs a `seq_lens_cpu` device-to-host
sync, which is why it sets `needs_cpu_seq_lens = False`.

### Why inheriting for constructor side effects is a design smell

Subclassing says "an instance of the child *is* an instance of the parent", and
callers are allowed to rely on that: they can `isinstance`-test it, call any
parent method on it, and read any attribute the parent's `__init__` sets. When
you subclass only to reuse a constructor, you take on that whole promise to
reuse ten lines of field assignment. Three concrete costs showed up here:

- **Work you pay for and never use.** The parent allocated four FlashInfer
  wrapper objects, two indices updaters, three indptr tensors and a shared
  workspace buffer per instance. With EAGLE speculative decoding the draft chain
  builds one backend per draft step, so the waste multiplies.
- **Attributes that lie.** The parent set `self.prefill_backend = "fa2"` — a
  kernel-name *string*. On `HybridAttnBackend`, `prefill_backend` is a nested
  *backend object*. Generic code that walks `getattr(backend, "prefill_backend",
  backend)` (`python/sglang/srt/models/bailing_moe_v3.py:2228`) therefore
  followed a string off a TRT-LLM backend.
- **Reasoning cost.** The child had to capture
  `SGLANG_FLASHINFER_WORKSPACE_SIZE` *before* `super().__init__()` because the
  parent mutates that environment variable for some model architectures. That
  ordering constraint is invisible unless you read the parent.

## 3. Root cause / motivation

The issue states it plainly:

> `TRTLLMHAAttnBackend(FlashInferAttnBackend)` [...] inherits from
> `FlashInferAttnBackend`, but it reuses very little from the parent. Almost all
> attention-specific behavior is overridden, and some inherited setup is
> allocated-but-never-used.

and

> As a general guideline: **do not inherit from `FlashInferAttnBackend` when the
> reuse is little** — prefer inheriting from the base `AttentionBackend` and
> sharing only what is actually common.

Reading the code confirms the shape of the claim, with two corrections (see
section 4): the issue's list of reused attributes names `max_context_len`, which
no longer exists (it is `max_kv_len` now), and it names the
`kv_indptr` / `kv_last_page_len` buffers as genuinely reused, which they are
not — nothing on the TRT-LLM path reads them.

An earlier attempt at a slice of this issue, PR
[#44102](https://github.com/sgl-project/sglang/pull/44102), removed two
redundant assignments and was closed without merging. Its own description says
the inheritance change "is a larger change"; this branch is that change.

## 4. Code walkthrough — before

### 4.1 The declaration

`python/sglang/srt/layers/attention/trtllm_mha_backend.py:224` (on `main`):

```python
class TRTLLMHAAttnBackend(FlashInferAttnBackend):
    """TRTLLM MHA attention kernel from flashinfer."""

    # Build the page table on-device from seq_lens (incl. the SWA-translated table
    # via the full->SWA lookup; see _fill_page_table_device), so we never need the
    # seq_lens_cpu D2H sync; opt out of it, matching trtllm_mla / triton.
    needs_cpu_seq_lens: bool = False
```

### 4.2 The constructor hand-off

`python/sglang/srt/layers/attention/trtllm_mha_backend.py:264` (on `main`):

```python
        # Capture workspace size before super().__init__() to preserve user's
        # SGLANG_FLASHINFER_WORKSPACE_SIZE setting (may be overridden by parent)
        env_var = envs.SGLANG_FLASHINFER_WORKSPACE_SIZE
        workspace_size_bytes = (
            env_var.get()
            if env_var.is_set()
            else DEFAULT_WORKSPACE_SIZE_MB * 1024 * 1024
        )

        super().__init__(
            model_runner,
            skip_prefill,
            kv_indptr_buf,
            kv_last_page_len_buf,
            window_kv_indptr_buf=window_kv_indptr_buf,
        )
```

The comment on the first line is the tell: the child is defending itself against
a side effect of the constructor it is calling.

### 4.3 What the parent allocated and the child discarded

`python/sglang/srt/layers/attention/flashinfer_backend.py:498` (on `main`) —
the shared workspace the child replaces four hundred lines later:

```python
        # Allocate buffers
        # different from flashinfer zero_init_global_workspace_buffer
        global_workspace_buffer = get_buffer(
            "flashinfer_workspace",
            lambda: torch.empty(
                envs.SGLANG_FLASHINFER_WORKSPACE_SIZE.get(),
                dtype=torch.uint8,
                device=model_runner.device,
            ),
        )
```

`python/sglang/srt/layers/attention/flashinfer_backend.py:575` (on `main`) —
the wrapper objects:

```python
        # Sliding/full or decoder/cross-attention layers use separate plans.
        self.prefill_wrappers_ragged = []
        self.prefill_wrappers_paged = []
        self.prefill_wrappers_verify = []
        self.decode_wrappers = []
        for wrapper_id in range(self.num_wrappers):
            if not skip_prefill:
                self.prefill_wrappers_ragged.append(
                    BatchPrefillWithRaggedKVCacheWrapper(
                        self.workspace_buffer,
```

`python/sglang/srt/layers/attention/flashinfer_backend.py:636` (on `main`) —
the indices updaters, which exist only to fill the indptr arrays before a
FlashInfer `plan()` call:

```python
        if not skip_prefill:
            self.indices_updater_prefill = FlashInferIndicesUpdaterPrefill(
                model_runner, self
            )  # for verify
```

`python/sglang/srt/layers/attention/flashinfer_backend.py:462` (on `main`) —
the environment mutation the child's pre-`super()` read defends against:

```python
        # Qwen2/Qwen3 models require higher flashinfer workspace size
        if (
            "Qwen2ForCausalLM" in model_runner.model_config.hf_config.architectures
            ...
        ):
            envs.SGLANG_FLASHINFER_WORKSPACE_SIZE.set(512 * 1024 * 1024)
```

And `python/sglang/srt/layers/attention/trtllm_mha_backend.py:379` (on `main`) —
the child then throws the parent's workspace away:

```python
        self.workspace_buffer = get_buffer(
            "trtllm_mha_zero_workspace",
            lambda: torch.zeros(
                semaphore_bytes + self.workspace_size,
                dtype=torch.uint8,
                device=model_runner.device,
            ),
        )
```

### 4.4 Attribute provenance inventory

Produced by walking the AST of `TRTLLMHAAttnBackend`, `SdsaAttnBackend`,
`TRTLLMHAAttnMultiStepDraftBackend` and `AttentionBackend` (every `self.X` read
and write, every `self.m()` call), not by reading the issue. Line numbers in
"Read at" are from the branch.

**Instance attributes the child needs from outside its own `__init__`:**

| Attribute | Defined before | Read by | Defined after |
| --- | --- | --- | --- |
| `req_to_token_pool` | FlashInfer `__init__:377` | `trtllm_mha_backend.py:293`; external: `hybrid_linear_attn_backend.py:1772`, `srt/dllm/attention.py:169`, `kernel_plugins/nvidia/eagle_binding.py:355`, `intel_amx_backend.py:455` | child `__init__:292` |
| `max_kv_len` | FlashInfer `__init__:378` | `trtllm_mha_backend.py:372, 447, 1154, 1922, 2329, 2354, 2402, 2457`; `FlashInferMultiStepDraftBackend.__init__:2798` reads `attn_backends[0].max_kv_len` | child `__init__:293` |
| `token_to_kv_pool` | FlashInfer `__init__:379` | `trtllm_mha_backend.py:296, 1994, 1999`; base `kv_layers` property | child `__init__:294` |
| `runner_ids` | FlashInfer `__init__:380` (base class default `None` at `base_attn_backend.py:158`) | `trtllm_mha_backend.py:432, 912, 1380, 1524, ...`; `mem_cache/kv/alloc/runner_ids.py:854` asserts identity | child `__init__:295` |
| `kv_cache_quant_method` | FlashInfer `__init__:393` | `trtllm_mha_backend.py:303, 306, 752, 753, 770, 771, 1032, 1878` | child `__init__:296` |
| `skip_prefill` | FlashInfer `__init__:445` | `trtllm_mha_backend.py:1152` (`_unread_verify_mask`) | child `__init__:297` |
| `use_sliding_window_kv_pool` | FlashInfer `__init__:386` | `trtllm_mha_backend.py:1065, 1289, 1545, 1604, 1793`; draft `_can_share_draft_metadata:2583`; `muse_spark/fused/glue.py:190`; `rocm_muse_spark/attention_kv_write.py:107` | child `__init__:428` |
| `_swa_kv_pool` | FlashInfer `__init__:381`, then re-set by the child | child only | child `__init__:427` (unchanged) |
| `page_size` | FlashInfer `__init__:444`, then re-set by the child | child, many | child `__init__` (unchanged) |
| `workspace_buffer` | FlashInfer `__init__:515`, then replaced by the child | child; `sdsa_backend.py:313` | child `__init__` (unchanged) |
| `prefill_kv_access`, `decode_kv_access`, `is_nvfp4_kvcache`, `forward_metadata`, `decode_cuda_graph_metadata` | set by the parent, then re-set by the child with different values | child | child (unchanged) |

**Methods the child uses from outside its own body:**

| Method | Defined before | Called at | Defined after |
| --- | --- | --- | --- |
| `forward` | `AttentionBackend:414` | the model's `RadixAttention` | `AttentionBackend` (unchanged) |
| `kv_layers` (property) | `AttentionBackend:161` | `trtllm_mha_backend.py:542, 1451, 2042, 2075, 2192, 2229` | `AttentionBackend` (unchanged) |
| `shared_read_ends` | `AttentionBackend:291` via `super()` | `trtllm_mha_backend.py:265` | `AttentionBackend` (unchanged) |
| `_kv_write_scales` | **FlashInfer `__init__`'s class, `flashinfer_backend.py:1168`** | `trtllm_mha_backend.py:2052, 2202`; `sdsa_backend.py:240` | **moved into the child, `trtllm_mha_backend.py:1029`** |

**Class attribute inherited from the parent:**

| Attribute | Before | Read by | After |
| --- | --- | --- | --- |
| `extend_dummy_seqs_capped_by_req_pool` | `flashinfer_backend.py:362` (`True`; base default is `False` at `base_attn_backend.py:258`) | `model_executor/runner/flashinfer_autotune.py:833` reads it off `mr.attn_backend`; `hybrid_attn_backend.py:53`, `hybrid_linear_attn_backend.py:1778`, `tbo_backend.py:35`, `minimax_sparse/hybrid_backend.py:33` propagate it from a child backend | restated on the child, `trtllm_mha_backend.py:237` |

This is the one easy-to-miss item. It is a *class* attribute, so it does not
appear in any `__init__` diff, and dropping it would silently flip
`flashinfer_autotune`'s dummy extend batch sizing.

**Methods inherited but never reachable on this path** (13 of them). Only
`_kv_write_scales` is reachable, and it is moved. The others are either private
helpers of parent methods the child overrides (`_create_decode_wrappers`,
`_create_prefill_wrappers`, `_create_full_cg_prefill_wrappers`,
`_full_cg_prefill_workspace_bytes`, `_prepare_cuda_graph_metadata`,
`_get_wrapper_idx`, `_init_forward_metadata_cp`, `_process_multi_item_scoring`,
`_prepare_dequant_workspace_metadata_for_extend`, `_check_kv_attention_access`)
or have exactly one caller that cannot see a TRT-LLM backend
(`get_cuda_graph_decode_wrappers` — called only on
`minicpm/attention_adapter.py:214`'s own FlashInfer backend;
`prefill_cp_unsupported_reason` — see section 4.5).

### 4.5 The `isinstance` audit

An `isinstance` check against the parent anywhere in the tree would block the
change, so this was checked first:

```bash
grep -rn "isinstance(.*FlashInferAttnBackend\|issubclass(.*FlashInferAttnBackend" --include=*.py .
```

One hit, `python/sglang/srt/layers/cp/zigzag.py:208`:

```python
        if not isinstance(backend, FlashInferAttnBackend):
            raise ValueError(
                "Zigzag prefill CP is not validated with "
                f"{type(backend).__name__} as the full-attention backend."
            )
        reason = backend.prefill_cp_unsupported_reason()
```

It is unreachable for a TRT-LLM MHA backend, for three independent reasons:

1. `zigzag.py:188` returns early unless the configured prefill backend string
   maps to `CPAttentionBackendKind.FLASHINFER`. `layers/cp/base.py:83` maps
   `"trtllm_mha"` to `CPAttentionBackendKind.TRTLLM_MHA`, a different member.
2. Every construction site of `TRTLLMHAAttnBackend` requires
   `--attention-backend trtllm_mha` (or the per-mode equivalent):
   `attention_registry.py:417`, `speculative/draft_utils.py:360` and `:540`,
   `speculative/frozen_kv_mtp_worker_v2.py:283`, and `sdsa_backend.py:67`,
   which raises if the full-attention backend is not already a
   `TRTLLMHAAttnBackend`.
3. The parent method's own docstring,
   `flashinfer_backend.py:664`, states the invariant: "Asked by
   `ZigzagCPStrategy.can_apply` only when FlashInfer is the prefill backend, so
   subclasses such as TRTLLM-MHA never reach it."

The other `isinstance` checks involving this file test the child class itself
(`sdsa_backend.py:67`, `minimax_sparse/bf16_backend.py:456`,
`models/muse_spark.py:585`, `speculative/eagle_megakernel.py:458` and `:470`),
and `speculative/dflash_utils.py:246` compares `type(backend).__name__` against
a string set. None of those depends on the base class.

### 4.6 Subclasses of the child

`python/sglang/srt/layers/attention/sdsa_backend.py:80` defines
`SdsaAttnBackend(TRTLLMHAAttnBackend)`. Its inherited reads were inventoried the
same way: `data_type`, `forward_metadata`, `runner_ids`, `workspace_buffer`,
`kv_layers`, `_get_bmm_scales` and `_kv_write_scales`. All of them survive the
change; `_kv_write_scales` survives because it was moved into
`TRTLLMHAAttnBackend` rather than deleted.

## 5. Code walkthrough — after

### 5.1 The declaration

`python/sglang/srt/layers/attention/trtllm_mha_backend.py:224`:

```python
class TRTLLMHAAttnBackend(AttentionBackend):
    """TRTLLM MHA attention kernel from flashinfer.

    This used to subclass ``FlashInferAttnBackend`` for its ``__init__`` alone:
    every attention method is overridden here, and the parent's prefill/decode
    wrappers and indices updaters are never called on this path. The pool
    plumbing the parent did share is bound directly in ``__init__`` below.
    """

    # Carried over from FlashInferAttnBackend, which set it for its preallocated
    # kv_indptr/qo_indptr. This backend keeps no per-seq extend buffer, so the
    # cap is conservative rather than required; kept so dummy extend batches
    # (flashinfer_autotune) keep the batch size they have today.
    extend_dummy_seqs_capped_by_req_pool: bool = True
```

The `extend_dummy_seqs_capped_by_req_pool` comment records *why* the value is
kept even though its original justification (preallocated indptr arrays) does
not apply here: the goal is parity, not a new opinion. Deciding whether this
backend actually wants the cap is a question for the owners, not for a
behaviour-preserving refactor.

### 5.2 The constructor

`python/sglang/srt/layers/attention/trtllm_mha_backend.py:276`:

```python
        super().__init__()
        # SGLANG_FLASHINFER_WORKSPACE_SIZE sizes this backend's own workspace
        # (allocated further down); the shared FlashInfer workspace is not used.
        env_var = envs.SGLANG_FLASHINFER_WORKSPACE_SIZE
        workspace_size_bytes = (
            env_var.get()
            if env_var.is_set()
            else DEFAULT_WORKSPACE_SIZE_MB * 1024 * 1024
        )

        # Pool plumbing, bound the way every leaf backend binds it (see
        # FlashAttentionBackend.__init__). kv_indptr_buf / kv_last_page_len_buf /
        # window_kv_indptr_buf stay in the signature because the draft chain
        # (TRTLLMHAAttnMultiStepDraftBackend) hands every step backend a row of
        # its shared buffers; the TRTLLM kernels read the page table this
        # backend builds on device instead, so nothing here consumes them.
        self.req_to_token_pool = model_runner.req_to_token_pool
        self.max_kv_len = self.req_to_token_pool.row_width
        self.token_to_kv_pool = model_runner.token_to_kv_pool
        self.runner_ids = model_runner.runner_ids
        self.kv_cache_quant_method = self.token_to_kv_pool.get_kv_cache_quant_method()
        self.skip_prefill = skip_prefill
        assert not (
            model_runner.sliding_window_size is not None
            and model_runner.model_config.is_encoder_decoder
        ), "Sliding window and cross attention are not supported together"
```

Decisions behind this block:

- **Inlined, not extracted into a helper or mixin.** The issue suggests "a thin
  shared helper/mixin"; the contribution guide says no new mixins, and this
  exact block of field binding is already written out in 18 other backends
  (`grep -c "self.req_to_token_pool = model_runner.req_to_token_pool"` across
  `layers/attention/` and `hardware_backend/`). Following the house style keeps
  the diff small and leaves the base class surface untouched. The two pieces
  that *are* non-trivial —
  `resolve_window_kv_pool` and `resolve_window_id_space` — already live as
  module-level helpers in `base_attn_backend.py` and are reused, not copied.
- **`super().__init__()` is now first**, because there is no longer a parent
  side effect to read around. The `env_var` read keeps its comment, but the
  comment now says what the value is *for* instead of what it is defending
  against.
- **The `sliding_window_size` / `is_encoder_decoder` assertion is kept.** It was
  FlashInfer's wrapper-dispatch precondition, so it arguably does not apply to a
  wrapper-free backend — but it is an error a user can hit today, and
  behaviour-preserving means preserving errors too.
- **The three buffer parameters stay in the signature.**
  `TRTLLMHAAttnMultiStepDraftBackend.__init__` passes them
  (`trtllm_mha_backend.py:2564`), and they document which buffers the draft
  chain shares. They are no longer stored, because nothing reads them back
  (section 5.4).

`python/sglang/srt/layers/attention/trtllm_mha_backend.py:427`, where the child
already resolved the window pool, now also derives the flag the parent used to
set:

```python
        self._swa_kv_pool = resolve_window_kv_pool(model_runner)
        self.use_sliding_window_kv_pool = self._swa_kv_pool is not None
```

### 5.3 The one method that moved

`python/sglang/srt/layers/attention/trtllm_mha_backend.py:1029`:

```python
    def _kv_write_scales(self, layer: RadixAttention):
        """The per-layer K/V scales a KV-cache write takes, or (None, None)
        when the pool quantizes with a global scale of its own."""
        if self.kv_cache_quant_method.needs_global_scale():
            return None, None
        return layer.k_scale, layer.v_scale
```

It is copied, not moved, because `FlashInferAttnBackend` and
`BeamSharedContextFlashInferAttnBackend`
(`beam_search/shared_context_backend.py:94`) still call it. Four lines is inside
the contribution guide's "no duplicated blocks longer than five lines" bound,
and it sits next to the backend's other per-layer scale helpers
(`_get_scalar_scale`, `_get_bmm_scales`).

### 5.4 Dropped attributes

Thirty-six instance attributes that `FlashInferAttnBackend.__init__` used to set
on every `TRTLLMHAAttnBackend` are now absent. The evidence for each is the same
two-part check:

```bash
# 1. not referenced anywhere in the TRT-LLM MHA path
grep -n "\b<ATTR>\b" python/sglang/srt/layers/attention/trtllm_mha_backend.py \
                     python/sglang/srt/layers/attention/sdsa_backend.py
# 2. every reader elsewhere in the tree, classified
grep -rn "\b<ATTR>\b" --include=*.py python/ test/ \
  | grep -v "layers/attention/flashinfer_backend.py"
```

| Dropped attribute | Was set at (`flashinfer_backend.py`) | Readers outside `flashinfer_backend.py` |
| --- | --- | --- |
| `prefill_wrappers_ragged` | 575 | `dense/dense/test_flashinfer.py:99`, `test_flashinfer_window_verify.py:190`, `test_fused_draft_window_metadata.py:365` — all on a FlashInfer backend or its updater |
| `prefill_wrappers_paged` | 576 | `minicpm/attention_adapter.py:189` (`self.flashinfer_backend`) |
| `prefill_wrappers_verify` | 577 | none |
| `decode_wrappers` | 578 | `minicpm/attention_adapter.py:219` (`self.flashinfer_backend`) |
| `dllm_graph_ragged_wrappers` | 620, 629 | `test_attention_graph_metadata_reuse.py:38, 74` (FlashInfer backend) |
| `indices_updater_prefill` | 637 | `aiter_backend.py`, `flashinfer_mla_backend.py` — each defines its own |
| `indices_updater_decode` | 649 | `flashinfer_mla_backend.py` — defines its own |
| `dllm_graph_indices_updater_prefill` | 640, 642 | none |
| `full_cg_prefill_wrappers` | 660 | none |
| `kv_indptr` | 518, 529, 532 | only backends that define their own (`aiter_backend.py:962`, `minicpm/attention_adapter.py:108`, `flashinfer_mla_backend.py:906`, `sail/attention/flashmla_backend.py:224`) and `FlashInferMultiStepDraftBackend`'s own `[steps, max_bs+1]` buffer |
| `kv_last_page_len` | 535, 541 | same as `kv_indptr` |
| `qo_indptr` | 544 | same as `kv_indptr` |
| `num_wrappers` | 453, 456, 459 | `test_flashinfer_window_verify.py:64`, `test_attention_graph_metadata_reuse.py:40` (FlashInfer backend) |
| `dispatch_reason` | 454, 457, 460 | `test_flashinfer_window_verify.py:65, 128` (FlashInfer backend) |
| `prefill_cuda_graph_metadata` | 655 | `flashinfer_mla_backend.py:344` — defines its own |
| `draft_extend_cuda_graph_metadata` | 656 | `test_attention_graph_metadata_reuse.py:39` (FlashInfer backend) |
| `prefill_backend` | 374 | `hybrid_attn_backend.py` and `dots_hybrid_backend.py` use the name for a nested *backend object*, guarded by `isinstance(..., HybridAttnBackend)`; `bailing_moe_v3.py:2228` walks it with `getattr` (see "behavioural contract") |
| `decode_backend` | 375 | same as `prefill_backend` |
| `_model_config` | 496 | read only by `prefill_cp_unsupported_reason`, which is unreachable here |
| `_swa_space` | 383 | read only by the two indices updaters |
| `enable_mis` | 387 | `linear/gdn_backend.py:740` sets its own; `--enable-mis` asserts both backends are `flashinfer` (`arg_groups/attention_hook.py:702`) |
| `enable_deterministic` | 477 | `triton_backend*.py` set their own; `trtllm_mha` is not in `DETERMINISTIC_ATTENTION_BACKEND_CHOICES` (`arg_groups/choices.py:178`) |
| `is_multimodal` | 446 | `aiter_backend.py:850` and the test kits set their own |
| `dllm_config`, `is_dllm_model` | 390, 391 | `dllm/mixin/scheduler.py` and `npu/attention/ascend_backend.py` set their own |
| `use_paged` | 494 | `test_attention_graph_metadata_reuse.py:44, 75` (FlashInfer backend) |
| `decode_use_tensor_cores` | 436, 484 | none |
| `flashinfer_kv_cache_dtype` | 426 | the two indices updaters only |
| `prefill_uses_dequant_workspace` | 408 | `test_flashinfer_window_verify.py:66` (FlashInfer backend) |
| `decode_uses_dequant_workspace` | 413 | none |
| `dq_page_table`, `dq_paged_kernel_lens`, `cpu_req_pool_indices` | 422, 423, 424 | FlashInfer's dequant-workspace extend path only |
| `prefill_split_tile_size`, `decode_split_tile_size`, `disable_cuda_graph_kv_split` | 480-491 | none (deterministic-inference only, excluded above) |

Also no longer executed from this path: the `get_buffer("flashinfer_workspace",
...)` allocation (`flashinfer_backend.py:500`) and the two
`envs.SGLANG_FLASHINFER_WORKSPACE_SIZE.set(...)` mutations
(`flashinfer_backend.py:472` and `:492`). Section 7 shows why neither changes
what any kernel receives.

## 6. Flowcharts

### 6.1 Class hierarchy, before and after

```mermaid
flowchart TB
    subgraph before["Before"]
        AB1["AttentionBackend (ABC)<br/>forward dispatch, capability flags"]
        FI1["FlashInferAttnBackend<br/>wrappers + indices updaters<br/>extend_dummy_seqs_capped_by_req_pool = True"]
        TR1["TRTLLMHAAttnBackend<br/>overrides every attention method"]
        SD1["SdsaAttnBackend"]
        DR1["TRTLLMHAAttnMultiStepDraftBackend"]
        FD1["FlashInferMultiStepDraftBackend"]
        AB1 --> FI1 --> TR1 --> SD1
        FD1 --> DR1
    end
    subgraph after["After"]
        AB2["AttentionBackend (ABC)<br/>forward dispatch, capability flags"]
        FI2["FlashInferAttnBackend<br/>unchanged"]
        TR2["TRTLLMHAAttnBackend<br/>binds its own pool plumbing<br/>restates extend_dummy_seqs_capped_by_req_pool<br/>owns _kv_write_scales"]
        SD2["SdsaAttnBackend"]
        DR2["TRTLLMHAAttnMultiStepDraftBackend"]
        FD2["FlashInferMultiStepDraftBackend<br/>(still the draft parent)"]
        AB2 --> FI2
        AB2 --> TR2 --> SD2
        FD2 --> DR2
    end
```

*Caption: the inheritance edge `FlashInferAttnBackend -> TRTLLMHAAttnBackend` is
replaced by `AttentionBackend -> TRTLLMHAAttnBackend`.*

Reading it: `TRTLLMHAAttnBackend` and `FlashInferAttnBackend` become siblings
under `AttentionBackend`, so both still answer `isinstance(x,
AttentionBackend)`, both still get `forward`, `kv_layers` and the capability
flag defaults, and neither can be mistaken for the other. `SdsaAttnBackend` and
`TRTLLMHAAttnMultiStepDraftBackend` keep their own parents; the draft wrapper is
deliberately left on `FlashInferMultiStepDraftBackend` in this branch (section
9).

### 6.2 The `__init__` call chain: allocated then discarded

```mermaid
flowchart TB
    A["TRTLLMHAAttnBackend.__init__"] --> B["read SGLANG_FLASHINFER_WORKSPACE_SIZE<br/>(before super, to dodge the parent)"]
    B --> C["super().__init__ = FlashInferAttnBackend.__init__"]
    C --> D1["bind req_to_token_pool / token_to_kv_pool /<br/>runner_ids / kv_cache_quant_method / skip_prefill<br/>KEPT"]
    C --> D2["set SGLANG_FLASHINFER_WORKSPACE_SIZE for Qwen /<br/>deterministic  DISCARDED"]
    C --> D3["get_buffer('flashinfer_workspace')<br/>DISCARDED"]
    C --> D4["3 prefill wrapper sets + 1 decode wrapper set<br/>DISCARDED"]
    C --> D5["FlashInferIndicesUpdaterPrefill / Decode<br/>DISCARDED"]
    C --> D6["kv_indptr / kv_last_page_len / qo_indptr<br/>DISCARDED"]
    C --> D7["num_wrappers, dispatch_reason, prefill_backend,<br/>enable_mis, is_multimodal, dllm_config, ...<br/>DISCARDED"]
    D1 --> E["child body: page_size, device, data_type,<br/>_swa_kv_pool, max_num_pages, prims-TS, ..."]
    E --> F["self.workspace_buffer = get_buffer('trtllm_mha_zero_workspace')<br/>overwrites the parent's workspace_buffer"]
    D3 -. "allocated, then the reference is overwritten" .-> F

    G["TRTLLMHAAttnBackend.__init__ (after)"] --> H["super().__init__() -> AttentionBackend, no-op"]
    H --> I["read SGLANG_FLASHINFER_WORKSPACE_SIZE"]
    I --> J["bind req_to_token_pool / max_kv_len / token_to_kv_pool /<br/>runner_ids / kv_cache_quant_method / skip_prefill + the assert"]
    J --> K["child body, unchanged"]
    K --> L["self.workspace_buffer = get_buffer('trtllm_mha_zero_workspace')<br/>the only workspace ever allocated"]
```

*Caption: the constructor chain before (top) and after (bottom). Everything
labelled DISCARDED was built by the parent and never read again on this path.*

Reading it: before, the dotted edge is the whole problem — the parent allocated
or looked up `flashinfer_workspace`, handed it to four wrapper objects, and the
child then pointed `self.workspace_buffer` at a different, zero-initialised
buffer. The wrappers kept the old reference, but nothing ever planned or ran
them. After, there is one workspace lookup and one owner.

### 6.3 Control flow of one decode step (unchanged)

```mermaid
flowchart LR
    S["Scheduler batch"] --> M["init_forward_metadata_out_graph<br/>(child)"]
    M --> P["_fill_page_table_device<br/>page table built on device"]
    P --> N["init_forward_metadata_in_graph<br/>(child, graph-recordable)"]
    N --> R["RadixAttention.forward"]
    R --> FW["AttentionBackend.forward<br/>(base dispatch)"]
    FW --> FD["TRTLLMHAAttnBackend.forward_decode"]
    FD --> KV["_kv_write_scales -> KV cache write"]
    FD --> K["flashinfer.decode.trtllm_batch_decode_with_kv_cache<br/>(page table + trtllm_mha_zero_workspace)"]
```

*Caption: the runtime path this refactor must not change.*

Reading it: no step in the decode path ever entered `FlashInferAttnBackend`. The
dispatch at `AttentionBackend.forward` comes from the base class, the metadata
hooks are the child's own overrides, and the kernel call takes the page table
and the child's zero-initialised workspace. The only parent-defined function the
path touched was `_kv_write_scales`, which now lives on the child.

## 7. Behavioural contract

What callers may rely on, unchanged:

- `isinstance(backend, AttentionBackend)` and everything the base class
  provides: `forward` dispatch, the `kv_layers` property, `shared_read_ends`,
  `needs_cpu_seq_lens = False`, `supports_ragged_verify_graph = True`,
  `extend_dummy_seqs_capped_by_req_pool = True`.
- Every attribute listed in the provenance table (section 4.4), with the same
  value, the same object identity where it was a reference, and the same type.
- `self.workspace_buffer` is still `get_buffer("trtllm_mha_zero_workspace",
  ...)`, and `self.fmha_v2_workspace_buffer` is still that buffer offset past
  the XQA semaphore region. No kernel receives a different buffer.
- The public constructor signature, including `kv_indptr_buf`,
  `kv_last_page_len_buf` and `window_kv_indptr_buf`.
- `type(backend).__name__ == "TRTLLMHAAttnBackend"`, which
  `speculative/dflash_utils.py:246` relies on.
- `SdsaAttnBackend` and `TRTLLMHAAttnMultiStepDraftBackend` behave as before.

What callers may no longer rely on:

- `isinstance(trtllm_mha_backend, FlashInferAttnBackend)` is now `False`. No
  in-tree caller does this (section 4.5). An out-of-tree backend or plugin that
  does will see the change.
- The 36 attributes in section 5.4 are gone. The one with a plausible
  duck-typing reader is `prefill_backend`: `bailing_moe_v3.py:2228` does
  `backend = getattr(backend, "prefill_backend", backend)` and then
  `getattr(backend, "fa_impl_ver", None) != 3`. Before, that walked onto the
  string `"fa2"`, whose `fa_impl_ver` is `None`; after, it stays on the backend,
  whose `fa_impl_ver` is also `None`. The computed value is identical. (That
  this check accidentally worked on a string is itself worth reporting to the
  owners.)
- The 12 unreachable FlashInfer methods in section 4.4 are no longer in the MRO.

Deliberately left unchanged:

- `TRTLLMHAAttnMultiStepDraftBackend(FlashInferMultiStepDraftBackend)`. The
  issue asks for "the same review", and the review finds the same problem, worse:
  `FlashInferMultiStepDraftBackend.__init__`
  (`flashinfer_backend.py:2784`) constructs `speculative_num_steps - 1` complete
  `FlashInferAttnBackend` objects, each with its own wrappers and updaters, and
  the child then replaces every one of them
  (`trtllm_mha_backend.py:2561`). Fixing that means reimplementing the parent's
  whole `__init__`, and it also interacts with how
  `test_fused_draft_window_metadata.py:248` stubs the step backends. It is a
  separate, larger change and is out of scope here.
- `TRTLLMMLABackend(FlashInferMLAAttnBackend)` in
  `python/sglang/srt/layers/attention/trtllm_mla_backend.py:210`, the sibling
  the brief asked about. **The same argument applies to it**: it overrides the
  attention methods, re-sets `page_size`, `data_type` and `req_to_token` after
  `super().__init__()`, and replaces `self.workspace_buffer` with
  `get_buffer("trtllm_mla_zero_workspace", ...)`
  (`trtllm_mla_backend.py:272-292`) exactly as the MHA backend did. It is **not**
  touched in this branch: it has its own inventory to do (its parent is
  `FlashInferMLAAttnBackend`, not `FlashInferAttnBackend`, with a different
  attribute set), and bundling two backend re-parentings into one diff would
  make the hardware validation for each impossible to attribute.
- `FlashInferAttnBackend` itself, apart from widening one type annotation
  (`flashinfer_backend.py:2783`) that the subclass now violates.

## 8. Testing and verification

### What was run

- `/workshop/tools/run-precommit.sh` over all changed files: clean
  (`isort`, `ruff`, `ruff-format`, `codespell`, `check-registered-tests`,
  `check-test-constructor-bypass`, `check-indirect-imports` and the rest).
- `python3.13 -m compileall` on both changed modules: clean.
- An AST audit, re-run after the edit, proving that **every** `self.<attr>` read
  in `TRTLLMHAAttnBackend` and in `SdsaAttnBackend` resolves to something the
  class, the base class or the new `__init__` defines. Zero unresolved reads.
- An AST diff of the instance attributes set by (child `__init__` + parent
  `__init__`) before versus (child `__init__`) after: 36 removed, 0 added, 7
  relocated from parent to child, class attributes unchanged.
- An AST extraction of every `model_runner.<attr>` the new `__init__` reads,
  checked to be a subset of what the old child plus parent read: no new runner
  field is required.
- Repo-wide greps for each dropped attribute, each inherited method and each
  `isinstance` against the parent, classified in sections 4.5 and 5.4.

### What was not run, and why

The sandbox has **no GPU**, `sglang` is not installed and cannot be installed
(2 CPUs, ~7 GB RAM), and the default interpreter is Python 3.9 while the repo
needs 3.11+. **No test in this repository was executed.** Nothing below is a
measurement.

### Tests added

`test/registered/unit/layers/attention/test_trtllm_mha_paged_kv.py` already
constructs a `TRTLLMHAAttnBackend` on CPU under `register_cpu_ci`, so a real
structural test *is* placeable per `test/registered/unit/README.md`. A new class
`TestTRTLLMHAAttnBackendConstruction` was added to that file, next to the
fixture it reuses:

- `test_backend_is_a_plain_attention_backend` — asserts
  `issubclass(TRTLLMHAAttnBackend, AttentionBackend)` and
  `not issubclass(TRTLLMHAAttnBackend, FlashInferAttnBackend)`.
- `test_construction_binds_the_pool_plumbing_other_code_reads` — constructs the
  backend and asserts object identity or value for every attribute in the
  provenance table: `req_to_token_pool`, `token_to_kv_pool`, `runner_ids`,
  `req_to_token`, `max_kv_len`, `kv_cache_quant_method`, `skip_prefill`,
  `use_sliding_window_kv_pool`, `_swa_kv_pool`, `page_size`, `max_num_pages`,
  `device`, `data_type`, `q_data_type`, `forward_metadata`,
  `decode_cuda_graph_metadata`, `extend_dummy_seqs_capped_by_req_pool`,
  `needs_cpu_seq_lens`.
- `test_skip_prefill_is_recorded_for_draft_step_backends` — the draft chain's
  `skip_prefill=True` path.
- `test_no_flashinfer_wrappers_or_updaters_are_built` — asserts all 36 dropped
  names are absent, so re-adding the base class fails the test with a message
  naming them.
- `test_only_the_zero_init_trtllm_workspace_is_requested` — records every
  `get_buffer` name the constructor asks for and asserts
  `trtllm_mha_zero_workspace` is among them and `flashinfer_workspace` is not.
- `test_kv_write_scales_follow_the_pool_quantization` — the relocated method,
  both branches.

### Tests changed

Two registered tests monkeypatched `trtllm_mha_backend.FlashInferAttnBackend.
__init__` with a four-line stand-in. That patch is now dead, so both were
converted to supply the same state through the fake model runner instead, which
is what production does:

- `test/registered/attention/test_trtllm_mha_graph_metadata.py` — the
  `make_xqa_backend` fixture.
- `test/registered/unit/layers/attention/test_trtllm_mha_paged_kv.py` — the
  `_construct_backend` helper, plus a `_plain_kv_pool` stub and an optional
  `buffer_names` capture.

### What a reviewer with hardware must run

The CPU unit tier, which now carries the structural test:

```bash
python3 -m pytest test/registered/unit/layers/attention/test_trtllm_mha_paged_kv.py -v
```

The GPU correctness tiers for this backend. `trtllm_mha` needs SM90, SM100 or
SM120, so these must run on an H100/H200 (XQA + fmha_v2 path) **and** a B200
(trtllm-gen path):

```bash
python3 -m pytest test/registered/attention/unittests/dense/test_trtllm_mha.py -v
python3 -m pytest test/registered/attention/test_trtllm_mha_graph_metadata.py -v
python3 -m pytest test/registered/attention/test_trtllm_mha_encoder_only.py -v
python3 -m pytest test/registered/unit/layers/attention/test_trtllm_mha_unified_window.py -v
python3 -m pytest test/registered/unit/layers/attention/test_fused_draft_window_metadata.py -v
python3 -m pytest test/registered/unit/models/test_nemotron_shortcut_backends.py -v
python3 -m pytest test/registered/unit/kernel_plugins/nvidia/test_eagle_binding.py -v
```

On the pull request, the same thing through the contribution guide's rerun
mechanism — one comment, which dispatches the extra tiers the base PR run does
not cover:

```text
/rerun-test test/registered/attention/unittests/dense/test_trtllm_mha.py test/registered/attention/test_trtllm_mha_graph_metadata.py test/registered/unit/layers/attention/test_trtllm_mha_paged_kv.py test/registered/unit/layers/attention/test_trtllm_mha_unified_window.py test/registered/unit/layers/attention/test_fused_draft_window_metadata.py test/registered/unit/models/test_nemotron_shortcut_backends.py
```

Beyond the unit tiers, an end-to-end serving check is what actually proves
parity, because the refactor changes what is allocated at startup:

```bash
# Same greedy output before and after, target + EAGLE draft, on SM100.
python3 -m sglang.launch_server --model-path <a dense GQA model> \
    --attention-backend trtllm_mha --page-size 64 --disable-radix-cache
```

Compare deterministic greedy token ids and logprobs against the same command on
the base commit, in prefill and in decode, per the `code-cleanup` skill's
"model refactor" evidence bar. Also compare startup GPU memory: the shared
`flashinfer_workspace` buffer (`SGLANG_FLASHINFER_WORKSPACE_SIZE`, default
384 MiB at `python/sglang/srt/environ.py:1526`) and the FlashInfer wrapper
objects are no longer allocated on a trtllm_mha-only run.
`TODO: measure the saving on an H100 and a B200 before quoting a number.`

## 9. Risk, blast radius and rollback

### Blast radius

Only runs that build a `TRTLLMHAAttnBackend`: `--attention-backend trtllm_mha`,
`--prefill-attention-backend trtllm_mha`, `--decode-attention-backend
trtllm_mha`, `--speculative-draft-attention-backend trtllm_mha`, the Nemotron
Shortcut SDSA path, MiniMax sparse's dense backend and the Muse-Spark fused KV
store. Hardware: SM90 and SM120 (XQA decode, fmha_v2 prefill) and SM100
(trtllm-gen). No other backend, model or platform is touched. MLA models are
rejected by the registry (`attention_registry.py:419`), so nothing MLA is in
range.

### Residual risks

1. **No hardware run.** The strongest evidence here is static. Numerical parity
   is argued from "no kernel input changed", not demonstrated.
2. **Out-of-tree `isinstance`.** A plugin or fork that tests
   `isinstance(backend, FlashInferAttnBackend)` and expects a trtllm_mha backend
   to pass will break. In-tree there is none.
3. **Startup allocation order changed.** The shared `flashinfer_workspace`
   buffer is no longer allocated by this path. KV cache sizing is unaffected,
   because `alloc_memory_pool()` runs before `init_attention_backends()`
   (`managers/tp_worker.py:460`, `managers/scheduler.py:1294`), so
   `max_total_num_tokens` is already fixed when backends are built. The effect
   is strictly less memory held, but allocator fragmentation at a different
   point in startup is a real, if small, unknown.
4. **`self.workspace_size` on the second and later instances.** Today, the first
   TRT-LLM backend's `super().__init__()` can raise
   `SGLANG_FLASHINFER_WORKSPACE_SIZE` (to 2048 MiB under deterministic
   inference), and later instances then read the raised value into
   `self.workspace_size`. After the change they all read the same value. The
   actual buffer is unchanged in every ordering, because
   `get_buffer("trtllm_mha_zero_workspace", ...)` is memoised by name and only
   the first caller's factory runs — and the first caller's value is unchanged,
   since the child always read the environment variable before `super()`. The
   deterministic branch is unreachable anyway: `trtllm_mha` is not in
   `DETERMINISTIC_ATTENTION_BACKEND_CHOICES`
   (`arg_groups/choices.py:178`), and `arg_groups/overrides.py:1490` rejects
   anything outside that list. The Qwen branch sets 512 MiB, which equals
   `DEFAULT_WORKSPACE_SIZE_MB`, so it was already a no-op for this backend.
5. **`extend_dummy_seqs_capped_by_req_pool` is kept at a value whose stated
   reason does not apply.** Parity was chosen over correctness-of-rationale.
   Whether this backend wants the cap is a question for the owners.

### Rollback

Single-commit revert. The change is three edits to
`trtllm_mha_backend.py` (base class, `__init__` prologue, one copied method),
one annotation in `flashinfer_backend.py`, and two test updates. Reverting
restores the inheritance and the 36 attributes with it.

## 10. References

- Upstream issue: <https://github.com/sgl-project/sglang/issues/28808>
- Earlier partial attempt, closed unmerged:
  <https://github.com/sgl-project/sglang/pull/44102>
- `python/sglang/srt/layers/attention/trtllm_mha_backend.py` — the backend
- `python/sglang/srt/layers/attention/flashinfer_backend.py` — the former parent
- `python/sglang/srt/layers/attention/base_attn_backend.py` — the new parent
- `python/sglang/srt/layers/attention/sdsa_backend.py` — the one subclass
- `python/sglang/srt/layers/attention/trtllm_mla_backend.py` — the sibling that
  has the same problem and is not touched here
- `python/sglang/srt/layers/cp/zigzag.py` — the only `isinstance` against the
  former parent
- `test/registered/unit/README.md` — unit-test placement rules
- `docs/docs/developer_guide/contribution_guide.mdx` — code style, PR title
  format, `/rerun-test`
- Repo skills applied: `.agents/skills/code-cleanup/` (evidence bar for a
  behaviour-preserving refactor: whole-repo reader search including strings,
  preserve errors and defaults, "kept on purpose" and "for the owners"
  sections), `.agents/skills/mechanical-refactor-verify/` (the property is
  machine-checkable, not eyeballed — here the AST attribute diff and the
  structural test play the part of the reproduction proof, because this change
  is a prepare/postpare reshape rather than a pure relocation, so the
  byte-for-byte reproducer does not apply),
  `.agents/skills/write-sglang-test/` and `test/registered/unit/README.md` for
  test placement.
