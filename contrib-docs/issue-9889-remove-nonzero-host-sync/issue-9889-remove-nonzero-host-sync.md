# Issue 9889 — remove `torch.nonzero()` where it forces a host-device sync

## Summary

Upstream issue [sgl-project/sglang#9889](https://github.com/sgl-project/sglang/issues/9889)
asks whether three `torch.nonzero()` call sites force a host-device synchronization,
and tells contributors to verify before editing: "if it doesn't force a sync, then
updating it will do nothing and using some more advanced pytorch operations might be
even more overhead. So edit the code judiciously." This branch is the audit that
instruction asks for. It surveys all 83 `nonzero` / `argwhere` / `flatnonzero` call
sites under `python/sglang/srt/`, classifies each against four tests (device, consumer,
path temperature, rewrite cost), and finds that **none of them qualifies for a
rewrite**. The code change is therefore two inline comments that record, next to the two
surviving call sites from the issue, why they are host-side and must stay host-side.
No behaviour changes.

| Field | Value |
| --- | --- |
| Issue | sgl-project/sglang#9889 — `[Performance] Remove instances of torch.nonzero() where appropriate` |
| Upstream link | https://github.com/sgl-project/sglang/issues/9889 |
| Branch | `perf/issue-9889-remove-nonzero-host-sync` |
| Type | Perf (analysis; documentation-only code change) |
| Affected modules | `python/sglang/srt/configs/janus_pro.py`, `python/sglang/srt/models/phi4mm_utils.py` |
| Labels | `good first issue`, `performance` |

## Background

### What a host-device synchronization is

A CUDA stream is a queue. When Python calls `tensor_a + tensor_b` on CUDA tensors, the
host does not compute anything: it appends a kernel launch to the stream and returns
immediately. The device drains the queue at its own pace. That asynchrony is what lets
one Python thread keep a GPU busy — while the device runs step *N*, the host is already
building step *N+1*.

A **host-device synchronization** (a "sync", or a "stall") is any point where the host
thread has to stop and wait for the device to catch up. While it waits it enqueues
nothing, so if the queue runs dry the device idles too. In a serving loop that runs
tens of small kernels per forward, a handful of syncs per step is enough to turn a
GPU-bound workload into a host-bound one.

### Why a data-dependent output shape forces the host to wait

Most PyTorch operators have an output shape that is a pure function of the *input
shapes*. `torch.add(x, y)` on two `[1024, 8]` tensors produces `[1024, 8]`; the host
knows that without looking at a single value. It can allocate the output buffer,
enqueue the kernel, and move on.

`torch.nonzero(mask)` is different. Its output is `[K, mask.ndim]` where `K` is the
number of true elements — and `K` is a property of the *values*, which live in device
memory and may not even have been computed yet, because the kernel that produced
`mask` is still sitting in the queue.

PyTorch cannot return a tensor whose `.shape` is unknown. `mask.shape` is read by
Python, by the next operator's shape checks, and by the allocator. So the only thing
`nonzero` can do is:

1. enqueue a kernel that counts the true elements,
2. copy that single integer back to the host,
3. **block the host thread until that copy lands**, which means waiting for every
   kernel already queued ahead of it,
4. allocate a `[K, ndim]` buffer, and
5. enqueue the kernel that fills it.

Step 3 is the sync. Nothing about `nonzero` itself is slow; the cost is that the host
stops pipelining. The same reasoning applies to `torch.argwhere` (an alias for
`nonzero`), `torch.masked_select`, `torch.unique`, and boolean-mask indexing
(`x[bool_mask]`) — all of them have a data-dependent output size.

The repo already treats this as a known hazard. `python/sglang/srt/layers/attention/
qwen_sparse_attn_backend.py:1534` reads:

```python
# Each request's last row by scatter-max: nonzero() would read its size back
# (a stream sync); requests with no rows write the trash row.
```

and `python/sglang/srt/layers/attention/hybrid_linear_attn_backend.py:221`:

```python
# nonzero syncs; once per forward, shared by every layer.
```

### How a multimodal request reaches these call sites

The two surviving call sites from the issue sit on opposite sides of the host-device
boundary, which is why they need separate reasoning:

- `configs/janus_pro.py` is **preprocessing**. It runs inside the tokenizer process, on
  the output of `self.tokenizer.encode(...)` — a Python list of integers. No GPU is
  involved at all; there is no stream to synchronize.
- `models/phi4mm_utils.py` is reached from a **model forward** (`phi4mm_audio.py`), but
  the function builds its tensors on the host and the caller copies only the finished
  mask to the device. The `nonzero` runs before the data ever reaches a stream.

## Root cause and motivation

The issue quotes three call sites and a caution box:

> When input is on CUDA, [torch.nonzero()](https://docs.pytorch.org/docs/2.8/generated/torch.nonzero.html#torch.nonzero) causes host-device synchronization.

That statement is correct, and the conditional in it ("when input is on CUDA") is the
whole task. The issue then adds the constraint this branch takes literally:

> We should explore whether we can update these to reduce the host-device sync. You
> could profile it before trying to update to see if it really happens, or analyze the
> call sites deeply and test changes. However, if it doesn't force a sync, then
> updating it will do nothing and using some more advanced pytorch operations might be
> even more overhead. So edit the code judiciously.

Two of the three quoted sites are not on CUDA, and the third no longer exists:

- `configs/janus_pro.py:453` operates on `torch.LongTensor(self.tokenizer.encode(...))`,
  a host tensor.
- `models/phi4mm_utils.py:75` operates on tensors built by `torch.Tensor(list)` and
  `torch.arange(0, x_len)` with no `device=` argument, so also host tensors.
- `models/gemma3_mm.py:212` — the `(positions == 0).cpu().nonzero()` line the issue
  quotes — is gone. `prepare_attn_masks` was rewritten by
  [#10707](https://github.com/sgl-project/sglang/pull/10707) (merged 2026-02-09) to
  implement bidirectional image attention for the Triton backend, and the rewritten
  function contains no `nonzero`. It is now called from `gemma3_mm.py:397`.

Two independent reviewers reached the same conclusion on the issue thread.
`zzhbrr` single-stepped a live inference run and reported that "the tensors on which
the `torch.nonzero()` is executed are all on the CPU". `yinli-systems` re-checked
against `main` and reported that the issue "looks mostly stale now". A speculative
follow-up PR, [#19635](https://github.com/sgl-project/sglang/pull/19635), proposed
mechanical `as_tuple=True` substitutions at several sites; it was closed unmerged, and
the thread records that "the maintainer feedback there also says the touched nonzero
calls are not currently causing H2D synchronization".

So the motivation for this branch is not a rewrite. It is to (a) produce the deep
call-site analysis the issue actually asks for, covering the sites that appeared after
the issue was filed as well as the three it names, and (b) leave the conclusion next to
the code so the next reader does not re-derive it for a fourth time.

### The four tests

Each site was classified against four tests. A site has to pass **all four** to be
worth rewriting.

| Test | Question | If it fails |
| --- | --- | --- |
| (a) Device | Is the input tensor on CUDA at that point, or already on the host? | A host `nonzero` reads host memory. There is no stream to stall. |
| (b) Consumer | Does the result immediately feed something that already syncs — `.tolist()`, `.item()`, `len()`, a Python `if`, an f-string, `.cpu()`? | The sync is caused by the consumer, not by `nonzero`. Removing `nonzero` saves nothing. |
| (c) Temperature | Is the site on a per-request or per-forward path, rather than startup, weight loading, EPLB rebalance, a validator, or an error path? | A cold path is not worth the regression risk. |
| (d) Rewrite | Is there a sync-free rewrite of equal or lower cost that preserves semantics for empty and all-true inputs? | Any rewrite that is more expensive, more obscure, or changes edge-case behaviour is a net loss. |

### Call-site survey and verdicts

83 sites under `python/sglang/srt/`, from
`grep -rnE "\.nonzero\(|torch\.nonzero\(|torch\.argwhere\(|np\.nonzero\(|np\.flatnonzero\("`
with `count_nonzero` excluded. Adjacent lines inside one expression or one statement
pair are shown as one row.

#### The three sites named in the issue

| Site | Fails | Verdict | Reason |
| --- | --- | --- | --- |
| `configs/janus_pro.py:453` (now `:455`) | (a) | Leave; comment added | `input_ids` is `torch.LongTensor(self.tokenizer.encode(...))`, a host tensor; `add_image_token` then slices `input_ids` on the host with these indices. |
| `models/phi4mm_utils.py:75` (now `:78`) | (a) | Leave; comment added | `chunk_start_idx`, `start_pad`, `end_pad` and `seq_range` are all built with no `device=`; `phi4mm_audio.py:505` moves only the finished mask to the device afterwards. |
| `models/gemma3_mm.py:212` | — | Already resolved upstream | Removed by #10707; `prepare_attn_masks` no longer contains `nonzero`. |

#### Fails (a): the input is already on the host

| Site | Verdict | Reason |
| --- | --- | --- |
| `eplb/expert_location.py:470` | Leave | Reads `cpu_map`, and the result is `.tolist()`-ed. |
| `eplb/lplb_solver.py:142,144,146` | Leave | LPLB solver `__init__`; also fails (c) — rebalance setup — and the results feed `len(...)`. |
| `layers/attention/minicpm/sparse_utils.py:669,670` | Leave | `sparse_mask_cpu` is derived from a tensor built with `device="cpu"`; both results are `.tolist()`-ed. |
| `speculative/eagle_utils.py:213` | Leave | `keep = torch.ones(batch.extend_num_tokens, dtype=torch.bool)` has no `device=`; the result is deliberately `.pin_memory()`-ed and copied with `.to(device, non_blocking=True)`. Rewriting it would *introduce* a device round trip. |
| `mem_cache/unified_cache/unified_cache_linker.py:748,1225` | Leave | Both masks are `torch.zeros(..., dtype=torch.int)` on the host, used as all-reduce buffers. |
| `mem_cache/pool_host/page_interleave.py:98,115` | Leave | Host slot tensors; the docstring at `:98` already states "no device-to-host sync". |
| `mem_cache/kv/memory/snapshot.py:134` | Leave | Input is explicitly `valid.cpu()`. |
| `multimodal/processors/minicpmv4_7.py:76,77` | Leave | `build_image_bounds` is called at `:333` with `ids = torch.tensor(list(input_ids), dtype=torch.long)`; `torch.isin` against a host `torch.tensor(start_ids)` would fail on a device tensor anyway. |
| `multimodal/processors/moss_vl.py:214` | Leave | `input_ids = torch.as_tensor(processor_output["input_ids"], dtype=torch.long)` at `:565`, in the processor; also fails (b) via `len(image_token_indices)`. |
| `multimodal/processors/lfm3_omni.py:86,93` | Leave | Operates on the Hugging Face processor's host output; the preceding line already does `data_dict["feature_attention_mask"].sum(-1).tolist()`. |
| `multimodal/processors/base_processor.py:1267,1268,1275,1276` | Leave | Processor-side `input_ids`; all four results are `.tolist()`-ed into Python tuples. |
| `multimodal/token_space_mm_process/process_strategy.py:38,202` | Leave | `ids = torch.as_tensor(input_ids, dtype=torch.long)` from a Python list; `_to_contiguous_spans` ends in `.tolist()`. |
| `hardware_backend/npu/attention/ascend_dsv4_backend.py:943` | Leave | `seq_numbers = torch.arange(..., dtype=torch.int64)` with no `device=`; `int(final_len)` above already syncs. |
| `hardware_backend/npu/sparsity_driven_kv_offload/prefill_kv_plan.py:21` | Leave | Operands are `seq_lens_cpu` and `req_ids_cpu`. |
| `disaggregation/common/utils.py:191`, `disaggregation/mori/conn.py:140`, `managers/mm_utils.py:191,192`, `managers/schedule_policies/lpm_opportunity.py:106`, `layers/moe/paged_experts/disk_tier.py:742`, `mem_cache/pool_host/minimax_m3_nvfp4.py:45`, `rocm_muse_spark/expert_placement.py:336`, `sampling/logit_bias.py:115` | Leave | NumPy (`np.flatnonzero`). NumPy arrays are host memory by construction and cannot synchronize a CUDA stream. |

#### Fails (b): the consumer already synchronizes

| Site | Verdict | Reason |
| --- | --- | --- |
| `models/minicpmo.py:93` | Leave | The caller at `minicpmo.py:638` guards the whole block with `if spk_emb_mask.any():` — a Python `if` on a device tensor, which syncs immediately before `apply_spk_emb` is entered. |
| `mem_cache/kv_weight_version_tracker.py:140` | Leave | `_slot_version_ids` is on the allocator device, but `if (version_ids == _UNWRITTEN_VERSION_ID).any():` four lines above already syncs, and the result feeds `.tolist()`. |
| `layers/attention/deepseek_v4_backend.py:2185` | Leave | `torch.bincount(owner_rank, minlength=cp_size).tolist()` 13 lines above already syncs, and `counts[cp_rank]` is read on the host. |
| `layers/attention/dsv4/v41_indexer/scoring.py:441` | Leave | The enclosing loop is `for r in torch.unique_consecutive(req).tolist():`, and the body does `int(lens.max().item())`. |
| `layers/moe/paged_experts/disk_tier.py:873` | Leave | Guarded by `if not bool(missing.any()):`, whose own comment says "synchronizes with the replay"; result is `.tolist()`-ed. Also fails (c). |
| `eplb/expert_location.py:781` | Leave | Error-reporting path behind `if unresolved.numel() > 0:` with three `.tolist()` calls. Also fails (c). |
| `layers/quantization/compressed_tensors/schemes/compressed_tensors_w4a16_nvfp4_moe.py:195` | Leave | Inside `if mismatched.any():` on the way to `raise ValueError`. Also fails (c) — weight load. |
| `model_loader/loader.py:1622` | Leave | `.tolist()` during weight loading. Also fails (c). |
| `layers/attention/linear/verify_scratch_audit.py:178,184` | Leave | Audit helper; both are inside f-strings behind `if bool(...any()):`. Also fails (c). |
| `layers/attention/mamba/replay_state_indices_validator.py:50,69` | Leave | Validator building an error message. Also fails (c). |
| `multimodal/mrope_rope_index.py:103,257` (`argwhere`) | Leave | `input_tokens = input_ids.tolist()` follows within a few lines, and the function then walks the prompt with Python `list.index`. |
| `layers/rotary_embedding/bailing_mrope.py:271,281` (`argwhere`) | Leave | Each is followed on the next line by `int((input_ids[starts + 1] == ...).sum())`. |
| `dllm/algorithm/joint_threshold_indel.py:187,240,269` | Leave | The diffusion-LLM decode loop already reads `.any().item()` per step; each site is behind a `.numel()` guard. |
| `dllm/algorithm/nemotron_fast_diffuser.py:112` | Leave | The result is immediately `.flatten().tolist()`-ed to drive a Python `for`. |
| `mem_cache/sparsity/algorithms/quest_algorithm.py:109` | Leave | The same function opens with `max_pages = int((end_page - start_page).max().item())`. See also (d) below. |
| `layers/ple_host_table.py:469` | Leave | The input comes from `.unique(sorted=True)` — itself data-dependent — and the result drives a `.tolist()` loop of `posix_fadvise` calls. |
| `multimodal/transport/cuda_vmm.py:746` † | Leave | `count_nonzero(...).cpu().tolist()`. |
| `layers/attention/linear/gdn_backend.py:1287` † | Leave | `int(torch.count_nonzero(diff).item())` in a diagnostic. Also fails (c). |

† `count_nonzero` returns a scalar, so its output shape is static and it does not
synchronize by itself. These two rows are outside the 83 and are listed only because
they turn up in the same grep and their consumers (`.cpu().tolist()`, `.item()`) do
synchronize.
| `mem_cache/kv/memory/snapshot.py:103` | Leave | `copy_to_cpu` is bracketed by explicit `current_platform.synchronize()` calls and the result is `.cpu()`-ed; the function is synchronous by design. |

#### Fails (c): cold path

Every site in this group also fails (b); it is listed above with its primary reason and
a "also fails (c)" note. Cold paths encountered: EPLB rebalance
(`eplb/expert_location.py`, `eplb/lplb_solver.py`), weight loading
(`model_loader/loader.py`, `layers/quantization/.../compressed_tensors_w4a16_nvfp4_moe.py`),
audit and validator helpers (`verify_scratch_audit.py`,
`replay_state_indices_validator.py`), and disk-tier fault handling (`disk_tier.py`).

#### Fails (d): device tensor, warm path, but no cheaper sync-free rewrite

This is the interesting group. In every case the sync exists because **the host needs
the count to size what comes next** — an allocation, a kernel grid, or a
gather width. That is not an accident of `nonzero`; it is the shape of the algorithm.

| Site | Verdict | Reason |
| --- | --- | --- |
| `layers/multi_gate.py:125,130,132` | Leave | `create_multi_gate_mm_indices` uses `indices.shape[0]` to compute `block_counts`, `total_blocks` and the size of `token_indices` / `modality_ids`, so the host genuinely needs the three per-modality counts. A static worst-case bound would be `3 * ceil(num_tokens / BLOCK_M)` blocks instead of `ceil(n_text/BLOCK_M) + ceil(n_image/BLOCK_M) + ceil(n_audio/BLOCK_M)`, which costs more kernel work than the sync saves. Folding the three calls into one `argsort` plus one `bincount().tolist()` was considered: it trades `O(n)` for `O(n log n)` to remove two syncs that cost a kernel launch each, because the stream is already drained after the first. Rejected. |
| `layers/attention/hybrid_linear_attn_backend.py:221`, `layers/attention/mamba/mamba2_metadata.py:343`, `layers/attention/linear/gdn_backend.py:1030`, `layers/attention/linear/kda_backend.py:1003` | Leave | All four resolve `forward_batch.mamba_track_mask` to row indices and cache the result on the forward metadata, so the cost is one sync per forward shared by every layer. The comment at `hybrid_linear_attn_backend.py:221` already records that trade. A static form would need a reserved sink row in the conv-state pool to absorb padding indices. |
| `layers/attention/hybrid_linear_attn_backend.py:748,772` | Leave | The same block does `dst_masked[not_aligned]` — boolean-mask indexing, which has the identical data-dependent output size and syncs on its own. Removing the `nonzero` would not remove the sync. |
| `layers/attention/hybrid_linear_attn_backend.py:2380` | Leave | `dst[:, dst_indices[valid_indices]] = src[...]`. A sync-free form needs a reserved sink column in `dst` so invalid entries have somewhere harmless to land; that changes the pool allocation. |
| `layers/attention/linear/lightning_backend.py:370` | Leave | The result's width is cross-checked against `h_dst.numel()`, which is itself data-dependent metadata from an earlier step. |
| `model_executor/model_runner_components/ngram_embedding_manager.py:304` | Leave | `torch.ones(indices.numel(), ...)` and the `req_lens` argument need the count. Padding to `batch_size` would write the token table at index `-1` for skipped rows. |
| `mem_cache/page_interleave_pool.py:629` | Leave | Already memoized per `(loc.data_ptr(), loc.numel(), epoch)`, so it runs once per batch rather than once per layer, exactly as its docstring says. |
| `mem_cache/page_interleave_pool.py:953` | Leave | Cannot be memoized — the comment explains that indexer callers reuse and mutate their location tensors — and `owned_idx.numel()` decides whether a write target is appended at all. |
| `sampling/watermarking/gumbel/algorithm.py:177`, `sampling/watermarking/gumbel/state.py:257` | Leave | The gather width is the eligible-row count. A static form would run `select_watermark_tokens_torch` on every row of the batch, including ineligible ones. |
| `mem_cache/sparsity/algorithms/quest_algorithm.py:109` | Leave | Also fails (b). A sync-free scatter needs a reserved sink page in `page_k_min` / `page_k_max` / `page_valid`, since masked-out `(request, page)` pairs must not write a real page. That is an allocation change on an experimental sparsity path. |
| `mem_cache/memory_pool.py:2464` | Leave | Inside `if not (_is_cuda or _is_hip):`. The branch never executes on CUDA, so test (a) is unreachable there. |
| `layers/muse_spark/muse_spark_bf16_moe.py:560`, `rocm_muse_spark/model.py:1002` | Leave | The eager per-expert fallback loop, skipped when `torch.cuda.is_current_stream_capturing()` is true; the graph-captured path is a different function. |
| `layers/muse_spark/muse_spark_int4_moe.py:112` | Leave | The CPU-expert forward; also fails (a). |
| `layers/moe/paged_experts/runners.py:254` | Leave | Already the deliberate fallback arm: `routed.nonzero() if num_entries is None else routed.nonzero_static(size=num_entries)`. The docstring says the compaction is "found without a sync when the host knows how many there are". This is the pattern a qualifying site would be rewritten *into*, and it is already in place. |
| `hardware_backend/npu/attention/ascend_gdn_backend.py:46`, `ascend_kda_backend.py:83`, `ascend_dsv4_backend.py:978` | Leave | Ascend NPU backends. The issue is specifically about CUDA sync semantics; these mirror their CUDA counterparts and are out of scope for this branch. |

### Outcome

Zero of the 83 sites pass all four tests. The code change is therefore limited to the
two comments described below.

## Code walkthrough — before

### `python/sglang/srt/configs/janus_pro.py:446` (on `main`)

```python
        sft_format = prompt
        # tokenize
        input_ids = self.tokenizer.encode(sft_format)
        input_ids = torch.LongTensor(input_ids)

        # add image tokens to the input_ids
        image_token_mask: torch.Tensor = (input_ids == self.image_id).to(torch.bool)
        image_indices = image_token_mask.nonzero()          # <-- line 453, quoted by the issue
        input_ids, num_image_tokens = self.add_image_token(
            image_indices=image_indices,
            input_ids=input_ids,
        )
```

The thing to notice is line 449: `torch.LongTensor(input_ids)` builds a host tensor from
a Python list of token ids. `torch.LongTensor` has no device argument and always
allocates on the host. So `image_token_mask` is a host tensor and `image_indices` is a
host `[N, 1]` int64 tensor. The code reads host memory with a host loop; no CUDA stream
is involved. The nothing-to-fix property is real but invisible, which is why the issue
named this line and why three separate people have since re-derived the same answer on
the thread.

What `add_image_token` then does with those indices (`janus_pro.py:400-422`) confirms
the intent:

```python
        start = 0
        for index in image_indices:
            if self.add_special_token:
                end = index + 1
            else:
                end = index

            # original text tokens
            input_slices.append(input_ids[start:end])
```

A Python `for` over the index rows, slicing a host tensor. Even a sync-free `nonzero`
replacement would be immediately undone by this loop.

### `python/sglang/srt/models/phi4mm_utils.py:64` (on `main`)

```python
    chunk_start_idx = torch.Tensor(
        chunk_start_idx
    ).long()  # first idx of each chunk, such as [0,18,36,48].
    start_pad = torch.nn.functional.pad(
        chunk_start_idx, (1, 0)
    )  # append 0 to the beginning, so it becomes [0, 0, 18, 36, 48]
    end_pad = torch.nn.functional.pad(
        chunk_start_idx, (0, 1), value=x_len
    )  # append x_len to the end, so it becomes [0,18,36,48, x_len]
    seq_range = torch.arange(0, x_len).unsqueeze(-1)  # seq_range size: [x_len, 1]
    idx = ((seq_range < end_pad) & (seq_range >= start_pad)).nonzero()[   # <-- line 75
        :, 1
    ]  # idx size: [x_len]
```

Three things make this site safe, and none of them is stated in the code:

1. `torch.Tensor(list)` and `torch.arange(0, x_len)` take no `device=` argument, so
   every tensor in the function is on the host. `x_len` is a Python `int`
   (`phi4mm_audio.py:528` computes it as `int(self.compute_lens_change(...))`), not a
   device scalar.
2. The sole caller, `phi4mm_audio.py:505` inside `_streaming_mask`, passes
   `chunk_start_idx = np.arange(0, seq_len, chunk_size_train_eff)` — a NumPy array — and
   the device copy happens afterwards, at `phi4mm_audio.py:543`:
   `enc_streaming_mask = enc_streaming_mask.to(xs_pad.device)`. So the `nonzero` is on
   the host side of the host-to-device boundary.
3. `[:, 1]` takes the column index of each true element, which is only meaningful
   because `(start_pad[j], end_pad[j])` partition `[0, x_len)` and therefore exactly one
   column per row is true. Without that invariant the result would not have length
   `x_len` and every downstream shape would be wrong.

Point 3 is the part most at risk. `.nonzero()[:, 1]` looks like a candidate for a
mechanical swap to `argmax(dim=1)` or `.nonzero(as_tuple=True)[1]`. Both happen to be
exactly equivalent here (verified below), but only because of an invariant that nothing
in the file records.

## Code walkthrough — after

### `python/sglang/srt/configs/janus_pro.py:451` (on this branch)

```python
        # add image tokens to the input_ids
        image_token_mask: torch.Tensor = (input_ids == self.image_id).to(torch.bool)
        # input_ids is host-resident, built from the tokenizer's list above,
        # so this nonzero() reads host memory and syncs no device stream.
        image_indices = image_token_mask.nonzero()
```

Two lines, two facts: where the host-residency comes from (the tokenizer list above),
and what follows from it (no stream sync). The first clause is the load-bearing one —
the site is safe today because of how `input_ids` was constructed three lines earlier,
and a future change that moves Janus-Pro preprocessing onto the GPU would silently turn
this into a real sync on a per-request path.

### `python/sglang/srt/models/phi4mm_utils.py:74` (on this branch)

```python
    seq_range = torch.arange(0, x_len).unsqueeze(-1)  # seq_range size: [x_len, 1]
    # Every tensor here is host-resident, and the caller moves only the finished
    # mask to the device, so this nonzero() reads host memory and syncs no stream.
    # Chunk ranges partition [0, x_len), so [:, 1] is each row's one chunk index.
    idx = ((seq_range < end_pad) & (seq_range >= start_pad)).nonzero()[
        :, 1
    ]  # idx size: [x_len]
```

`adaptive_enc_mask` is reached from a model forward, so a reader scanning for syncs will
stop here; the first sentence tells them the device copy happens in the caller. The
second names the invariant that makes `[:, 1]` legal, so the next person who wants to
"optimize" this line knows what they have to preserve.

This is the one comment in the diff that runs to three lines.
`.claude/rules/comment-style.md` caps comments at one or two lines, with an exception for
"a genuinely intricate invariant". Two independent, non-recoverable facts constrain this
single statement — a cross-file fact about where the host-to-device copy happens, and a
precondition on `chunk_start_idx` that nothing in the signature carries — so the
exception applies. Everything else in that rule is satisfied: ASCII only, both line
breaks fall at clause boundaries, and the comment is attached to the line it constrains
rather than hoisted into a function preamble.

Both comments follow an existing in-repo convention rather than inventing one. Compare
`python/sglang/srt/layers/dcp/planner.py:122`
(`# Prefix lengths are dcp_size-aligned (widened allocator page), so no nonzero().`),
`python/sglang/srt/layers/attention/mamba/mamba2_metadata.py:93`
(`# copy into the track slots does not nonzero()-sync the stream.`), and the
`owned_rows` docstring at `python/sglang/srt/mem_cache/pool_host/page_interleave.py:98`
(`"...the device side is a plain gather: no device-to-host sync."`).

### What was deliberately not changed

- No `nonzero()` call was replaced by `nonzero(as_tuple=True)`. On a host tensor the
  tuple form saves one small allocation and changes nothing about synchronization; PR
  #19635 proposed exactly that across several files and was closed unmerged.
- `phi4mm_utils.py` was not switched to `argmax(dim=1)`. It is exactly equivalent under
  the partition invariant and avoids the `[x_len, 2]` intermediate, but the input is on
  the host, so it removes no sync — which is the edit the issue explicitly warns
  against — and it would silently return the *first* true column if the invariant were
  ever broken, whereas `.nonzero()[:, 1]` returns a wrong-length tensor and fails loudly.
- `models/gemma3_mm.py` was not touched. The line the issue quotes no longer exists.

## Flowcharts

### Diagram 1 — why a data-dependent output shape stalls the host

```mermaid
flowchart TB
    subgraph HOST["Host thread (Python)"]
        direction TB
        H1["enqueue kernel A<br/>out shape from in shapes"]
        H2["enqueue kernel B<br/>out shape from in shapes"]
        H3["mask = x &#61;&#61; token_id<br/>enqueue compare kernel"]
        H4["nonzero(mask)<br/>output shape = [K, ndim]<br/>K depends on VALUES"]
        H5{"host must know K<br/>to allocate the buffer<br/>and to report .shape"}
        H6["BLOCKED<br/>waiting for the count<br/>to arrive from the device"]
        H7["allocate [K, ndim]<br/>enqueue the gather kernel"]
        H8["enqueue kernel C ..."]
        H1 --> H2 --> H3 --> H4 --> H5 --> H6 --> H7 --> H8
    end
    subgraph DEV["CUDA stream (device)"]
        direction TB
        D1["run kernel A"]
        D2["run kernel B"]
        D3["run compare kernel"]
        D4["count true elements"]
        D5["copy the single int<br/>device to host"]
        D1 --> D2 --> D3 --> D4 --> D5
    end
    H3 -. "launch" .-> D3
    H4 -. "launch count" .-> D4
    D5 -->|"unblocks only after A, B and<br/>the compare have all finished"| H6
    classDef stall fill:#f6d5d5,stroke:#aa3333,stroke-width:2px;
    classDef ok fill:#d9ead3,stroke:#38761d;
    class H5,H6 stall;
    class H1,H2,H3,H8 ok;
```

**Reading it.** The left column is the Python thread, the right column is the stream.
Normally the two run independently: the host enqueues A, B and the compare kernel and
keeps going, because it can compute every output shape from the input shapes. `nonzero`
breaks that. To return a tensor at all, the host needs `K`, and `K` is only known after
the compare kernel has actually run — which, because a stream is ordered, means after A
and B have run too. The red boxes are where the host sits idle. The bill is not the
`nonzero` kernel; it is every kernel queued ahead of it. This is the same reason
`.item()`, `len()` on a data-dependent tensor, `masked_select` and `x[bool_mask]` all
stall, and it is why test (b) in the survey matters: if the next line was going to call
`.tolist()` anyway, the stall was already paid.

### Diagram 2 — assumed vs. actual, for the two sites this branch annotates

```mermaid
flowchart LR
    subgraph ASSUMED["What issue 9889 assumed"]
        direction TB
        A1["input_ids on CUDA"]
        A2["mask = input_ids &#61;&#61; image_id<br/>on CUDA"]
        A3["mask.nonzero()"]
        A4["HOST STALLS<br/>per request"]
        A1 --> A2 --> A3 --> A4
    end
    subgraph ACTUAL_J["Actual: configs/janus_pro.py:455"]
        direction TB
        J1["tokenizer.encode(prompt)<br/>Python list[int]"]
        J2["torch.LongTensor(...)<br/>HOST tensor"]
        J3["mask = input_ids &#61;&#61; image_id<br/>HOST"]
        J4["mask.nonzero()<br/>reads host memory"]
        J5["add_image_token:<br/>Python for over rows,<br/>host slicing"]
        J6["no stream exists yet"]
        J1 --> J2 --> J3 --> J4 --> J5 --> J6
    end
    subgraph ACTUAL_P["Actual: models/phi4mm_utils.py:78"]
        direction TB
        P1["phi4mm_audio._streaming_mask<br/>chunk_start_idx = np.arange(...)"]
        P2["torch.Tensor(...).long()<br/>torch.arange(0, x_len)<br/>HOST tensors"]
        P3["(seq_range &lt; end_pad)<br/>&amp; (seq_range &gt;= start_pad)<br/>HOST bool [x_len, n_chunks+1]"]
        P4[".nonzero()[:, 1]<br/>reads host memory"]
        P5["mask_left &amp; mask_right<br/>HOST [x_len, x_len]"]
        P6["phi4mm_audio.py:543<br/>.to(xs_pad.device)<br/>one H2D copy, async"]
        P1 --> P2 --> P3 --> P4 --> P5 --> P6
    end
    ASSUMED -. "test (a) fails" .-> ACTUAL_J
    ASSUMED -. "test (a) fails" .-> ACTUAL_P
    classDef stall fill:#f6d5d5,stroke:#aa3333,stroke-width:2px;
    classDef host fill:#d9e2f3,stroke:#2a4b8d;
    classDef dev fill:#d9ead3,stroke:#38761d;
    class A1,A2,A3,A4 stall;
    class J1,J2,J3,J4,J5,J6,P1,P2,P3,P4,P5 host;
    class P6 dev;
```

**Reading it.** The left panel is the mental model the issue starts from: a CUDA
`input_ids`, a CUDA mask, a per-request stall. The two right panels are what the code
does. In Janus-Pro the tensor is created from a Python list by `torch.LongTensor`, and
everything downstream is host slicing — there is no device tensor anywhere in
`process_one`. In Phi-4-MM the function is reached from a model forward, so it *looks*
like a device path, but every tensor inside `adaptive_enc_mask` is built without a
`device=` argument and the single host-to-device copy happens in the caller, after the
mask is finished (green box). The branch changes no arrow in either right-hand panel;
it writes the "HOST" labels into the source so the left panel is not reconstructed a
fourth time.

### Diagram 3 — the decision procedure applied to all 83 sites

```mermaid
flowchart TB
    S["a nonzero / argwhere / flatnonzero site"]
    A{"(a) is the input<br/>on CUDA here?"}
    B{"(b) does the consumer<br/>already sync?<br/>.tolist() .item() len()<br/>if-on-tensor .cpu() f-string"}
    C{"(c) per-request or<br/>per-forward path?"}
    D{"(d) sync-free rewrite<br/>at equal or lower cost,<br/>same empty/all-true<br/>semantics?"}
    FIX["REWRITE<br/>0 sites"]
    LA["leave: host tensor<br/>(largest group;<br/>includes all 9 NumPy sites<br/>and both issue sites)"]
    LB["leave: consumer<br/>already syncs"]
    LC["leave: cold path<br/>(every such site also<br/>fails (b); folded in)"]
    LD["leave: no cheaper<br/>sync-free form"]
    S --> A
    A -- "no" --> LA
    A -- "yes" --> B
    B -- "yes" --> LB
    B -- "no" --> C
    C -- "no" --> LC
    C -- "yes" --> D
    D -- "no" --> LD
    D -- "yes" --> FIX
    classDef leave fill:#d9e2f3,stroke:#2a4b8d;
    classDef fix fill:#d9ead3,stroke:#38761d;
    class LA,LB,LC,LD leave;
    class FIX fix;
```

**Reading it.** Every site exits on one of the four "leave" branches; none reaches the
green box. Per-branch counts are deliberately not printed: a handful of sites fail more
than one test (`quest_algorithm.py:109` fails both (b) and (d);
`muse_spark_int4_moe.py:112` fails both (a) and (d)), so any split of 83 into four
buckets depends on which failure you call primary. Count the table rows above for the
exact membership. The shape of the result is the point: `nonzero` is only worth
removing when the host does *not* need
the count, and in SGLang's runtime the host almost always does need it — to size an
allocation, a kernel grid, or a gather. The one place where the count is known in
advance, `layers/moe/paged_experts/runners.py:254`, already uses
`torch.nonzero_static(size=num_entries)`.

## Behavioural contract

What callers may rely on after this change:

- Nothing changed. Both edits are comments. `VLChatProcessor.process_one` and
  `adaptive_enc_mask` produce bit-identical results, on identical devices, with
  identical dtypes and shapes, for every input.
- `adaptive_enc_mask` still returns a **host** tensor. Its caller,
  `phi4mm_audio.AudioEmbedding.forward_embeddings`, still owns the host-to-device copy.
- `VLChatProcessor.process_one` still returns host tensors in `VLChatProcessorOutput`.

What the comments newly assert, and what a future change must therefore preserve or
re-check:

- `janus_pro.py`: `input_ids` in `process_one` is host-resident. If Janus-Pro
  preprocessing is ever moved onto a device, line 456 becomes a genuine per-request
  sync and `add_image_token`'s Python loop becomes a per-image sync.
- `phi4mm_utils.py`: `adaptive_enc_mask` builds on the host, and `chunk_start_idx`
  partitions `[0, x_len)` so that exactly one column per row is true. Passing a
  decreasing `chunk_start_idx`, or one that does not start at 0, violates the partition
  and makes `idx` the wrong length.

Intentionally left unchanged:

- All 81 other surveyed sites, for the reasons tabulated above.
- `models/gemma3_mm.py` — the quoted line was already removed by #10707.
- The `nonzero(as_tuple=False)` / `nonzero()` spelling everywhere. Switching to
  `as_tuple=True` is an allocation micro-change, not a sync change.
- `adaptive_enc_mask`'s per-forward cost. It rebuilds an `[x_len, x_len]` host bool mask
  and copies it to the device on every audio-encoder forward even though the result
  depends only on `(seq_len, batch_size, chunk_size, left_chunk)`. Caching it is a real
  optimization and a separate change; it is unrelated to `nonzero` and is not attempted
  here.

## Testing and verification

### What was run

The claims in both comments were verified by re-implementing `adaptive_enc_mask`
standalone (no `sglang` import) against CPU-only `torch` 2.4.1 and checking the three
properties the comments assert:

```bash
python3 /tmp/v9889/check.py
```

Output:

```text
torch 2.4.1 cuda avail: False
janus input_ids device: cpu | mask device: cpu | nonzero device: cpu | shape: (2, 1)
x_len=  48 chunk= 18 csi=[0, 18, 36] one_true=True len_ok=True ==argmax:True ==as_tuple:True devices=cpu/cpu
x_len=   1 chunk= 18 csi=[0] one_true=True len_ok=True ==argmax:True ==as_tuple:True devices=cpu/cpu
x_len=  18 chunk= 18 csi=[0] one_true=True len_ok=True ==argmax:True ==as_tuple:True devices=cpu/cpu
x_len= 100 chunk=  7 csi=[0, 7, 14, 21, 28, 35] one_true=True len_ok=True ==argmax:True ==as_tuple:True devices=cpu/cpu
x_len=   5 chunk=  1 csi=[0, 1, 2, 3, 4] one_true=True len_ok=True ==argmax:True ==as_tuple:True devices=cpu/cpu
adaptive [0,10,15,45] x_len=50: per-row True counts unique: [1] | idx len: 50
duplicate [0,10,10,45] x_len=50: per-row True counts unique: [1] | idx len: 50 (x_len=50)
```

That establishes:

1. `torch.LongTensor(python_list)` is on `cpu`, and so are the mask and the `nonzero`
   result — the Janus-Pro claim.
2. For every `chunk_start_idx` the real caller can produce
   (`np.arange(0, seq_len, chunk)`), including the single-chunk and `chunk == 1`
   degenerate cases, exactly one column per row is true and `idx` has length `x_len` —
   the Phi-4-MM partition claim.
3. `.nonzero()[:, 1]`, `.nonzero(as_tuple=True)[1]` and `argmax(dim=1)` agree exactly on
   all of those inputs, including the docstring's "adaptive chunk size `[0,10,15,45]`"
   case and a duplicated start index. So the rewrite the issue hints at is *correct*
   here; it is simply not *useful*, because the input is on the host.

Line numbers in the survey table were re-grepped after the last edit.

Lint:

```bash
/workshop/tools/run-precommit.sh /workshop/work/9889 \
  python/sglang/srt/configs/janus_pro.py \
  python/sglang/srt/models/phi4mm_utils.py \
  contrib-docs/issue-9889-remove-nonzero-host-sync/*
/usr/bin/python3.13 -m compileall -q \
  python/sglang/srt/configs/janus_pro.py python/sglang/srt/models/phi4mm_utils.py
```

### What was not run, and why

- **No GPU.** The sandbox has no CUDA device, so the central claim of the issue — that
  `nonzero` on a CUDA tensor stalls the host — was not measured here. It is PyTorch's
  documented behaviour and the repo already encodes it in several comments.
- **No profiler trace.** The issue suggests profiling. Confirming a *negative* (these
  sites do not sync) by profiling needs a GPU and the two models; `zzhbrr` did the
  equivalent by single-stepping a live run and reported CPU tensors at both sites.
- **No SGLang test suite.** `sglang` is not installed and cannot be installed in this
  sandbox (2 CPUs, ~7 GB RAM, Python 3.9 default). Neither Janus-Pro nor Phi-4-MM was
  served.
- **No new unit test.** Both edits are comments, so there is no behaviour to regress.
  If a reviewer wants the host-residency invariant pinned in CI, the natural home is a
  new `test/registered/unit/models/test_phi4mm_utils.py` asserting
  `adaptive_enc_mask(...).device.type == "cpu"` and that each row of the returned mask
  matches a reference implementation; `adaptive_enc_mask` is a pure function and needs
  no weights, so it fits the CPU-only rules in `test/registered/unit/README.md`.

A reviewer with an H100 and the two checkpoints can confirm the negative directly:

```bash
# Janus-Pro: no sync in the tokenizer process
python3 -m sglang.launch_server --model-path deepseek-ai/Janus-Pro-7B \
  --trust-remote-code --port 30000
# Phi-4-MM: audio encoder forward
python3 -m sglang.launch_server --model-path microsoft/Phi-4-multimodal-instruct \
  --trust-remote-code --port 30000
```

and, in either server process, wrap the forward in
`torch.cuda.set_sync_debug_mode("warn")` — the mechanism
`python/sglang/multimodal_gen/test/unit/host_sync_guard.py` uses for its `no_cuda_sync`
guard — then check that no warning names `janus_pro.py` or `phi4mm_utils.py`.

## Risk, blast radius and rollback

| Aspect | Assessment |
| --- | --- |
| Runtime behaviour | None. Both hunks are comment-only; the Python bytecode is unchanged. |
| Hardware / backends | None. No device-specific code, no kernel, no dispatch. |
| Models | Janus-Pro and Phi-4-multimodal are the only files touched, and only their comments. |
| Blast radius | Two files, five added lines, zero removed lines. |
| Rollback | `git revert` the commit, or delete the five comment lines. Nothing depends on them. |
| Residual risk | The comments are assertions about code the sandbox could not execute. If `torch.LongTensor` or `torch.arange` semantics were to change, or if a future refactor moved either call site onto a device without updating the comment, the comment would become wrong — which is a documentation defect, not a runtime one. |

The genuine risk of this branch is the opposite of a code risk: by concluding "leave it
alone", it forgoes any speedup. That is the intended outcome. The issue's own guidance
is that a rewrite of a non-syncing site "will do nothing and using some more advanced
pytorch operations might be even more overhead".

## References

- Upstream issue: [sgl-project/sglang#9889](https://github.com/sgl-project/sglang/issues/9889)
- Related, merged: [#10707](https://github.com/sgl-project/sglang/pull/10707) —
  `[Feature] Support bidirectional attention for Gemma-3`, which rewrote
  `prepare_attn_masks` and removed the `gemma3_mm.py` call site the issue quotes
- Related, closed unmerged: [#19635](https://github.com/sgl-project/sglang/pull/19635) —
  `[Performance] Remove/replace torch.nonzero() where appropriate`, the mechanical
  `as_tuple=True` substitution this branch deliberately does not repeat
- Related discussion: [#10309](https://github.com/sgl-project/sglang/issues/10309) —
  `Question about the multimodal attention mask in Gemma-3`
- PyTorch reference: [`torch.nonzero`](https://docs.pytorch.org/docs/2.8/generated/torch.nonzero.html#torch.nonzero),
  linked from the issue's caution box, which documents that the call forces a
  host-device synchronization when its input is a CUDA tensor

Files changed by this branch:

- `python/sglang/srt/configs/janus_pro.py` — comment at `:453-454`
- `python/sglang/srt/models/phi4mm_utils.py` — comment at `:75-77`
- `contrib-docs/issue-9889-remove-nonzero-host-sync/` — this doc section

Files read but not changed, cited above:

- `python/sglang/srt/models/phi4mm_audio.py:505,543` — the only caller of
  `adaptive_enc_mask`
- `python/sglang/srt/models/gemma3_mm.py:202,397` — the rewritten `prepare_attn_masks`
- `python/sglang/srt/layers/moe/paged_experts/runners.py:254` — the in-repo
  `nonzero_static` precedent
- `python/sglang/srt/layers/attention/hybrid_linear_attn_backend.py:221`,
  `python/sglang/srt/layers/attention/qwen_sparse_attn_backend.py:1534`,
  `python/sglang/srt/layers/attention/mamba/mamba2_metadata.py:93`,
  `python/sglang/srt/layers/dcp/planner.py:122`,
  `python/sglang/srt/mem_cache/pool_host/page_interleave.py:98` — the existing
  convention for commenting sync behaviour
- `python/sglang/multimodal_gen/test/unit/host_sync_guard.py` — the repo's
  `no_cuda_sync` / `forbid_host_syncs` guards, which already list
  `torch.Tensor.nonzero`, `torch.nonzero` and `torch.argwhere` as host reads
- `docs/docs/developer_guide/contribution_guide.mdx:235` — "Minimize device
  synchronization. Reduce expensive CPU-GPU synchronization operations, such as
  `tensor.item()` or `tensor.cpu()`, whenever possible. Use vectorized code."
- `.claude/rules/comment-style.md` — the one-or-two-line cap and the
  "genuinely intricate invariant" exception the Phi-4-MM comment relies on
- `test/registered/unit/README.md` — unit test placement rules

Repo skills consulted: `.agents/skills/code-cleanup/SKILL.md`, which classifies this as
a behaviour-preserving change and points to `.claude/rules/comment-style.md` for
comment-only diffs. `write-sglang-test` was not needed, since no test was added;
`test/registered/unit/README.md` was read directly for the placement note above.
