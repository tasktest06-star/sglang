# Sliding-window attention for Phi-3 and Starcoder2

## Summary

Upstream issue 59463 reports that SGLang runs full causal attention for
checkpoints that declare a sliding window: `microsoft/Phi-3-mini-4k-instruct`
(`sliding_window=2047`, `max_position_embeddings=4096`), `bigcode/starcoder2-3b`
(`sliding_window=4096`), and `mistralai/Mistral-7B-Instruct-v0.1`
(`sliding_window=4096`). The reporter saw outputs matching Hugging Face below
the window and degrading past it. This branch gives `Phi3ForCausalLM` and
`Starcoder2ForCausalLM` the window their configs state, both on every windowed
layer and on the model-level query the runner reads, and leaves every other
architecture — plain Llama included — byte-for-byte unchanged. Mistral and the
generic Transformers fallback are deliberately not changed; the reasons are in
[Behavioural contract](#behavioural-contract).

| Field | Value |
| --- | --- |
| Issue | sgl-project/sglang#59463 |
| Upstream link | https://github.com/sgl-project/sglang/issues/59463 |
| Branch | `issue-59463-sliding-window` |
| Type | Fix |
| Affected modules | `python/sglang/srt/models/llama.py`, `python/sglang/srt/models/starcoder2.py`, `python/sglang/srt/models/utils.py`, `test/registered/unit/models/test_attention_layer_construction.py` |

## Background

A sliding-window (SWA) layer attends only to the most recent tokens instead of
the whole prefix. Hugging Face states the window as `config.sliding_window`,
counting the current token: `sliding_window=2047` means a query sees itself plus
2046 earlier tokens. SGLang counts only the tokens *before* the current one, so
its value is one less. Two comments in the tree state that convention:
`python/sglang/srt/layers/attention/flashattention_backend.py:2073` ("we don't
do `layer.sliding_window_size - 1` since in
`model.get_attention_sliding_window_size()` we already `- 1`") and
`python/sglang/srt/model_executor/pool_configurator.py:209-211` ("the target's
`sliding_window_size` counts the tokens before the current one (Muse: config
window 2048 -> 2047)").

Serving a windowed model takes two statements from the model code, and both are
mandatory:

1. **Per layer.** Each `RadixAttention` carries its own window
   (`python/sglang/srt/layers/radix_attention.py:70` and `:110`, where
   `sliding_window_size or -1` makes `-1` and `None` both mean "no window").
   Attention backends read `layer.sliding_window_size` per layer, so an
   interleaved model can mix windowed and full layers.
2. **Per model.** `resolve_sliding_window_size`
   (`python/sglang/srt/model_executor/model_runner_components/load_model_utils.py:221-234`)
   asks the model class for `get_attention_sliding_window_size()` and stores the
   answer on the runner. Backends build their window rails and SWA metadata from
   that one number.

If a model builds windowed layers but answers no model-level window, the Triton
backend builds no rail and the first extend fails the assertion at
`python/sglang/srt/layers/attention/triton_backend.py:2117-2121`: "layer N is a
sliding-window layer but this extend forward built no window_kv_indices". The
two halves have to agree, which is why this change puts both in the same class.

The repo decides *which* layers slide as follows:

- `mixed_sliding_layer_types` (`python/sglang/srt/configs/model_config.py:3303-3320`)
  calls a config interleaved only when `sliding_window` is truthy **and** the
  first `num_hidden_layers` entries of `layer_types` contain both
  `"sliding_attention"` and `"full_attention"`. That, or a listed architecture,
  is what makes `ModelConfig.is_hybrid_swa` true and brings in the split
  full/SWA KV pool.
- `layer_types` holding a single kind, or absent, is not interleaved. Model code
  reads `layer_types[layer_id]` itself when it wants a per-layer answer, as
  `python/sglang/srt/models/olmo2.py:127-131` does.
- `sliding_window` absent, `None` or `0` means no window anywhere.
- `use_sliding_window=False` means the window is off. Qwen-family configs carry
  that flag and their `__post_init__` nulls `sliding_window` when it is false —
  `python/sglang/srt/hf_transformers/common.py:289-296` documents exactly this
  behaviour, and `python/sglang/srt/configs/flint.py:97` and
  `python/sglang/srt/configs/iquest_q1.py:131` do the same for their own configs.

The established way to express all of this is a module-level
`get_attention_sliding_window_size(config)` returning `config.sliding_window - 1`,
a per-layer decision in the attention `__init__`, and a model method of the same
name. `gemma2.py:54-55,175-186,405-406`, `olmo2.py:61-62,127-154,424-425`,
`exaone4.py:52-56,166-193,513-514` and `mellum.py:121-125,341-371,546-547` all
follow it. This branch follows it too.

## Root cause / motivation

`LlamaAttention` built its `RadixAttention` with no `sliding_window_size`
argument, so the parameter took its default of `-1`, which means unwindowed. The
file contained no occurrence of `sliding_window` at all, and
`Phi3ForCausalLM` inherited that silence. `Starcoder2Attention` had the same
omission. Neither class defined `get_attention_sliding_window_size`, so
`resolve_sliding_window_size` fell through to its config branches, which only
fire for a hybrid-SWA model or one with an `attention_chunk_size` — neither is
true of a Phi-3 or Starcoder2 config. The result: full causal attention on every
layer, no warning, and output that tracks Hugging Face only while the prompt
stays inside the window.

The issue is specific about the symptom: outputs match Hugging Face below 2047
tokens and collapse into gibberish beyond it. That is the signature of a window
the serving engine never applied.

## Code walkthrough — before

`python/sglang/srt/models/llama.py:241-249` (as on `main`):

```python
        self.attn = RadixAttention(
            self.num_heads,
            self.head_dim,
            self.scaling,
            num_kv_heads=self.num_kv_heads,
            layer_id=layer_id,
            quant_config=quant_config,
            prefix=add_prefix("attn", prefix),
        )
```

No `sliding_window_size` argument, so every Llama-family layer — Phi-3's
included — is unwindowed.

`python/sglang/srt/models/starcoder2.py:111-119` (as on `main`):

```python
        self.attn = RadixAttention(
            self.num_heads,
            self.head_dim,
            self.scaling,
            num_kv_heads=self.num_kv_heads,
            layer_id=layer_id,
            quant_config=quant_config,
            prefix=f"{prefix}.attn",
        )
```

The same omission, and `Starcoder2Config.sliding_window` is read nowhere else in
the file.

`python/sglang/srt/models/llama.py:919-924` (as on `main`) — the whole of the
Phi-3 architecture:

```python
class Phi3ForCausalLM(LlamaForCausalLM):
    # The checkpoint stores qkv_proj and gate_up_proj already fused.
    packed_modules_mapping = {
        "qkv_proj": ["qkv_proj"],
        "gate_up_proj": ["gate_up_proj"],
    }
```

Nothing here answers the runner's window query either.

## Code walkthrough — after

`python/sglang/srt/models/utils.py:42-57` — the shared config reading, placed
next to the other config helpers in that module so `llama.py` and
`starcoder2.py` share one copy:

```python
def get_attention_sliding_window_size(config: PretrainedConfig) -> Optional[int]:
    """The window of an architecture that states one window for all its sliding
    layers, counted the way SGLang counts it: the tokens before the current one,
    where HF's ``config.sliding_window`` counts the current one too.

    None when the config states no window, states the window off, or states one
    no narrower than the context it declares -- a window that reaches the whole
    declared context masks nothing, so such a checkpoint keeps the
    full-attention paths it runs on today."""
    window = getattr(config, "sliding_window", None)
    if not window or not getattr(config, "use_sliding_window", True):
        return None
    max_position = getattr(config, "max_position_embeddings", None)
    if max_position is not None and window >= max_position:
        return None
    return window - 1
```

Three decisions are worth stating:

- **`window - 1`** is the convention every other model in the tree uses, and the
  one the FlashAttention backend documents at
  `flashattention_backend.py:2073-2086`, where the window reaches the kernel as
  `window_size=(layer.sliding_window_size, 0)` and FlashAttention's left bound
  is inclusive of the query.
- **`use_sliding_window`** is read, not invented: it is a real Hugging Face field
  on Qwen-family configs, and honouring it can only ever *disable* a window, so
  it cannot widen the blast radius.
- **A window no narrower than `max_position_embeddings` is no window.** A query
  at the last position of the declared context still reaches position 0, so the
  mask is a no-op. This matters because several live checkpoints state such a
  window: `microsoft/phi-4` (`sliding_window=131072`,
  `max_position_embeddings=16384`) and `microsoft/Phi-3-mini-128k-instruct`
  (`262144` over `131072`). Returning `None` for them keeps those models on
  exactly the code path they run today instead of moving them onto SWA metadata
  for no behavioural gain. The assumption this records: a user who raises
  `--context-length` past `max_position_embeddings` on such a checkpoint gets
  full attention where Hugging Face would start masking.

`python/sglang/srt/models/utils.py:60-74` — the per-layer answer:

```python
def layer_sliding_window_size(config: PretrainedConfig, layer_id: int) -> int:
    """``get_attention_sliding_window_size`` for one layer of such an
    architecture, as ``RadixAttention`` takes it.

    ``layer_types`` states every layer's kind when the config carries it, an
    all-sliding schedule included, so it decides which layers slide; a config
    that carries none states one schedule for the whole model."""
    window = get_attention_sliding_window_size(config)
    if window is None:
        return -1
    layer_types = getattr(config, "layer_types", None)
    if layer_types and layer_id < len(layer_types):
        return window if layer_types[layer_id] == "sliding_attention" else -1
    return window
```

`layer_types` is honoured because recent `transformers` releases write every
layer's kind into it, so a config that lists `"full_attention"` for a layer must
not get a window there. When the list mixes both kinds, `ModelConfig` also calls
the model hybrid SWA and `check_layer_types_hybrid_swa_split`
(`python/sglang/srt/model_executor/model_runner_components/layer_setup.py:187-207`)
cross-checks the per-layer windows the model built against the KV pool split —
so this rule is verified at startup rather than trusted.

`python/sglang/srt/models/llama.py:189` and `:252` — the window becomes a
parameter of `LlamaAttention`, defaulted to the unwindowed value, exactly as
`mellum.py:154,243` does for its attention:

```python
        sliding_window_size: int = -1,
```

```python
            sliding_window_size=sliding_window_size,
```

`python/sglang/srt/models/llama.py:925-945` — Phi-3 gets the attention class
that fills it in, and the two-line subclasses that route the model to it.
`LlamaDecoderLayer.attention_cls` and `LlamaModel.decoder_layer_cls` already
exist as extension points, so no shared code changes behaviour:

```python
class Phi3Attention(LlamaAttention):
    """Attention of a Phi-3 layer, which attends over `config.sliding_window`.

    The plain Llama layer stays unwindowed: a Llama config that states a window
    either states it per layer, or states one the architecture ignores."""

    def __init__(self, config: LlamaConfig, layer_id: int = 0, **kwargs) -> None:
        super().__init__(
            config=config,
            layer_id=layer_id,
            sliding_window_size=layer_sliding_window_size(config, layer_id),
            **kwargs,
        )


class Phi3DecoderLayer(LlamaDecoderLayer):
    attention_cls = Phi3Attention


class Phi3Model(LlamaModel):
    decoder_layer_cls = Phi3DecoderLayer
```

A subclass chain is used instead of reading the window inside `LlamaAttention`
because the read must not reach the architectures that share that class:
`Llama4ForCausalLM`, `LlamaForCausalLMEagle3`, `Ministral3ForCausalLM`,
`Ernie4ForCausalLM`, `NemotronNas`, `phi4mm` and others all build
`LlamaAttention` or inherit `LlamaForCausalLM`, and none of them answers the
runner's window query the way a windowed model must.

`python/sglang/srt/models/llama.py:955-966` — the other half, on the class that
owns the layers:

```python
    def _init_model(
        self,
        config: LlamaConfig,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ):
        return Phi3Model(config, quant_config=quant_config, prefix=prefix)

    def get_attention_sliding_window_size(self) -> Optional[int]:
        # The runner reads this for the window its attention backend rails on;
        # it must answer what Phi3Attention gave its windowed layers.
        return get_attention_sliding_window_size(self.config)
```

`get_attention_sliding_window_size` is added to `Phi3ForCausalLM` and **not** to
`LlamaForCausalLM`, because `resolve_sliding_window_size` prefers the model
method over everything else: putting it on the base class would make
`Llama4ForCausalLM` answer `None` and lose the `attention_chunk_size` window it
resolves today through the third branch of that function.

`python/sglang/srt/models/starcoder2.py:121` and `:307-310` — the same two
statements, in a file whose attention, decoder layer, model and causal-LM class
are all its own:

```python
            sliding_window_size=layer_sliding_window_size(config, layer_id),
```

```python
    def get_attention_sliding_window_size(self) -> Optional[int]:
        # The runner reads this for the window its attention backend rails on;
        # it must answer what Starcoder2Attention gave its windowed layers.
        return get_attention_sliding_window_size(self.config)
```

## Flowcharts

### Where a window comes from, and where it has to arrive

```mermaid
flowchart TD
    cfg["HF config\nsliding_window, layer_types,\nuse_sliding_window, max_position_embeddings"]
    helper["models/utils.py\nget_attention_sliding_window_size(config)\n-> window - 1, or None"]
    layer["layer_sliding_window_size(config, layer_id)\n-> window, or -1"]
    attn["Phi3Attention / Starcoder2Attention\nRadixAttention(sliding_window_size=...)"]
    method["Phi3ForCausalLM / Starcoder2ForCausalLM\nget_attention_sliding_window_size()"]
    resolve["load_model_utils.resolve_sliding_window_size\nmodel method, else hybrid-SWA config,\nelse attention_chunk_size"]
    runner["ModelRunner.sliding_window_size"]
    backend["Attention backend\nper-layer mask + window rail"]

    cfg --> helper
    helper --> layer
    layer --> attn
    helper --> method
    method --> resolve
    resolve --> runner
    attn --> backend
    runner --> backend
```

Reading it: one config read feeds both halves. The per-layer branch decides each
`RadixAttention`'s mask; the model-method branch decides the runner-wide number
the backend builds its rails and SWA metadata from. Both branches call the same
helper, so they cannot disagree — which is the property the Triton assertion at
`triton_backend.py:2117-2121` demands.

### Before vs. after, for one decode step on Phi-3-mini-4k

```mermaid
flowchart LR
    subgraph before["Before: window dropped"]
        b1["config.sliding_window = 2047"]
        b2["RadixAttention(sliding_window_size default -1)"]
        b3["runner.sliding_window_size = None"]
        b4["full causal attention\nover the whole prefix"]
        b1 -. never read .-> b2
        b2 --> b4
        b3 --> b4
    end
    subgraph after["After: window applied"]
        a1["config.sliding_window = 2047"]
        a2["RadixAttention(sliding_window_size=2046)"]
        a3["runner.sliding_window_size = 2046"]
        a4["attention over the last 2047 tokens\nHF parity past the window"]
        a1 --> a2
        a1 --> a3
        a2 --> a4
        a3 --> a4
    end
```

Reading it: the only difference at serving time is the mask and the metadata
built for it. The KV cache is untouched — `kv_cache_builder.py:470-474` forwards
a window to the prefix tree only for a hybrid-SWA model, and Phi-3 is not one, so
the full KV of every token is still stored and still reusable as a prefix. The
window is applied at attention time only.

## Behavioural contract

What callers may rely on after this change:

- `Phi3ForCausalLM` and `Starcoder2ForCausalLM` apply the window their config
  states, on every layer the config does not call `"full_attention"`, and report
  the same window to the runner. `sliding_window - 1` is the reported value.
- A config with no `sliding_window`, with `sliding_window` `None` or `0`, with
  `use_sliding_window=False`, or with a window no narrower than
  `max_position_embeddings` produces exactly today's behaviour: window `-1` on
  every layer and `None` from the model method.
- The KV cache layout, the prefix cache, scheduler admission and the memory
  pools are unchanged. A non-hybrid windowed model keeps one full KV pool; the
  window costs no memory and saves none.
- `--disable-hybrid-swa-memory` is unrelated to this change. It drops the split
  KV pool for architectures that have one; it never disables an attention
  window, and Phi-3 and Starcoder2 have no split pool either way.

Intentionally left unchanged:

- **`LlamaAttention` and `LlamaForCausalLM`.** A plain Llama layer stays
  unwindowed and `LlamaForCausalLM` still exposes no
  `get_attention_sliding_window_size`. The new `sliding_window_size` parameter
  defaults to `-1`, so every existing caller — including `nemotron_nas.py`, which
  constructs `LlamaAttention` directly — is unaffected.
- **`MistralForCausalLM`** (`python/sglang/srt/models/mistral.py:33-34`), even
  though `mistralai/Mistral-7B-Instruct-v0.1` is one of the three checkpoints in
  the issue. Two multimodal wrappers build it as an inner text model:
  `LlavaMistralForCausalLM` passes it the *outer* `LlavaConfig`
  (`python/sglang/srt/models/llava.py:621`) and `PixtralVLM` passes a
  native-format text config (`python/sglang/srt/models/pixtral.py:151`). In both
  cases the top-level class, not `MistralForCausalLM`, is what the runner asks
  for the window, so windowing the inner model alone produces the half-enabled
  state that trips the Triton rail assertion. Fixing it properly means adding a
  delegating `get_attention_sliding_window_size` to those wrappers — the pattern
  `gemma3_mm.py:306-310` uses — and checking what `llava-v1.6-mistral-7b` and
  Pixtral's converted config actually carry in `sliding_window`. That needs the
  checkpoints, which this change could not fetch, so it is left for a follow-up.
- **The generic Transformers fallback**
  (`TransformersBase._create_attention_instances`,
  `python/sglang/srt/models/transformers.py:936-957`). It still ignores a window
  when `layer_types` is absent. Its existing `layer_types` branch passes
  `global_sliding_window` raw, without the `- 1` that `RadixAttention` expects —
  a convention mismatch inherited from the vLLM code it was ported from. Adding
  the uniform case with the correct convention would leave two conventions in one
  function, and correcting the existing branch would change output for every
  model served through `--impl transformers` with an interleaved config, which is
  a second behavioural change the issue did not ask for and that cannot be
  validated without a GPU. The path also serves arbitrary architectures, so a
  uniform-window rule there applies to every HF config with a `sliding_window`
  key, including ones whose Hugging Face module ignores it.
- **`torch_native_llama.py`**, which carries its own `LlamaAttention` and
  `TorchNativePhi3ForCausalLM`. It is a reference implementation for
  `--model-impl`-style experiments and was not touched.
- **`phi3_small.py`**, whose window is blocksparse and comes from different
  config fields.

## Testing and verification

Added to `test/registered/unit/models/test_attention_layer_construction.py`
(CPU gate, `register_cpu_ci(est_time=10, suite="base-a-test-cpu")`, already
registered at the top of that file):

- `TestPhi3SlidingWindow.test_the_stated_window_reaches_every_layer_and_the_runner`
  — a Phi-3-mini-4k-style `Phi3Config` gives every layer `2046` and the model
  method answers `2046`.
- `TestPhi3SlidingWindow.test_a_window_reaching_the_declared_context_is_no_window`
  — `262144` over a `131072` context gives `-1` and `None`.
- `TestPhi3SlidingWindow.test_layer_types_decide_which_layers_slide` — with
  `layer_types = ["sliding_attention", "full_attention"]` the windows are
  `[2046, -1]`.
- `TestLlamaStaysUnwindowed.test_a_llama_layer_takes_no_window_from_its_config`
  — a `LlamaConfig` gives `-1` whether or not it states a window.
- `TestLlamaStaysUnwindowed.test_llama_states_no_window_to_the_runner` —
  `LlamaForCausalLM` exposes no `get_attention_sliding_window_size`, which is
  what keeps Llama 4 on its `attention_chunk_size` window.
- `TestStarcoder2SlidingWindow` — the same two-sided check for a
  starcoder2-3b-style config, plus the `sliding_window=None` case.

What was run:

```bash
/workshop/tools/run-precommit.sh /workshop/work/59463 \
  python/sglang/srt/models/llama.py \
  python/sglang/srt/models/starcoder2.py \
  python/sglang/srt/models/utils.py \
  test/registered/unit/models/test_attention_layer_construction.py
/usr/bin/python3.13 -m compileall -q <the same four files>
```

Both are clean. A standalone script re-derived the window for twelve real
config shapes (Phi-3-mini-4k, Phi-3-mini-128k, phi-4, starcoder2-3b,
Mistral-7B-v0.1, a plain Llama config, `sliding_window=None`,
`sliding_window=0`, `use_sliding_window=False`, no `max_position_embeddings`,
all-sliding `layer_types`, all-full `layer_types`) and matched the expected
value in every case — but that script ran a *copy* of the helper logic, because
the sandbox cannot import `sglang`.

What was **not** run, and why:

- **The new unit test.** The sandbox has no GPU and `sglang` is not installed and
  cannot be installed there, so nothing that imports `sglang.srt` can execute. A
  reviewer should run:

  ```bash
  pytest test/registered/unit/models/test_attention_layer_construction.py -v
  ```

- **Any generation.** No checkpoint and no accelerator were available, so the
  claim that output now tracks Hugging Face past the window is argued from the
  mask convention, not measured. The check that settles the issue is a long-prompt
  comparison against `transformers` on `microsoft/Phi-3-mini-4k-instruct` — a
  prompt over 2047 tokens, greedy decoding, same tokenizer — plus an accuracy run
  per `.claude/rules/prefer-sgl-eval.md`:

  ```bash
  python -m sglang.launch_server --model-path microsoft/Phi-3-mini-4k-instruct
  sgl-eval run gsm8k --base-url http://127.0.0.1:30000/v1 --num-examples 200
  ```

- **Backend coverage.** Which backends honour the per-layer window was read from
  the source (FlashAttention, FlashInfer, Triton, aiter, trtllm_mha,
  torch_native, Intel AMX/XPU, Ascend all read `layer.sliding_window_size`), not
  exercised.

## Risk, blast radius and rollback

- **Output changes, by design, for exactly two architectures**: checkpoints
  served as `Phi3ForCausalLM` or `Starcoder2ForCausalLM` whose config states a
  window narrower than `max_position_embeddings`. That is the fix. Anyone who
  tuned prompts or evals against the unwindowed behaviour will see different
  text.
- **The main hazard is a window applied where it does not belong.** It is
  contained three ways: the read lives on Phi-3's own attention subclass rather
  than `LlamaAttention`, so no other Llama-family architecture can pick it up;
  `layer_types` is honoured, so a config that calls a layer `"full_attention"`
  keeps it full; and a window no narrower than the declared context is treated as
  no window, which keeps `microsoft/phi-4` and the 128k Phi-3 variants on their
  current path. `TestLlamaStaysUnwindowed` exists to keep the first of those
  true. The residual exposure is a `Phi3ForCausalLM` or `Starcoder2ForCausalLM`
  checkpoint that states a narrow `sliding_window` its trained behaviour does not
  actually use; such a checkpoint would now be masked where before it was not.
- **Newly refused configurations.** A windowed layer is rejected outright by the
  `hpc_ops` backend (`hpc_ops_backend.py:342-345`), by Triton's dense one-shot
  prefill (`triton_backend.py:2381-2383`) and by DCP Triton extend
  (`triton_backend.py:2436-2442`). Serving Phi-3 or Starcoder2 in one of those
  configurations now raises at startup or on the first forward instead of
  silently running full attention. That is a loud failure rather than a wrong
  answer, but it is a behaviour change for anyone in that configuration.
- **Hardware and backends affected**: all of them, since the change is in model
  construction rather than a kernel. No NVIDIA/AMD/NPU-specific code was touched.
- **Performance**: a windowed layer builds extra metadata and a window rail. For
  Phi-3-mini-4k the window is 2047 of a 4096-token context, so the attention
  itself does less work past the window; no measurement was taken.
  `TODO: measure decode throughput on an H100 before quoting a number.`
- **Rollback**: revert the commit. The change is four files and introduces no
  flag, no env var, no migration and no persisted state. A narrower rollback is
  to delete the `get_attention_sliding_window_size` method from the model class
  *and* the `sliding_window_size=` argument from its attention in the same edit —
  removing only one of the two leaves the half-enabled state the Triton rail
  assertion rejects.

## References

- Upstream issue: https://github.com/sgl-project/sglang/issues/59463
- Window convention: `python/sglang/srt/layers/attention/flashattention_backend.py:2073-2086`,
  `python/sglang/srt/model_executor/pool_configurator.py:209-211`
- Resolution of the model-level window:
  `python/sglang/srt/model_executor/model_runner_components/load_model_utils.py:221-256`,
  `python/sglang/srt/model_executor/model_runner.py:1742-1744`
- Interleaved vs. uniform: `python/sglang/srt/configs/model_config.py:3303-3343`,
  `python/sglang/srt/model_executor/model_runner_components/layer_setup.py:187-207`
- Models that already follow the pattern: `python/sglang/srt/models/gemma2.py`,
  `python/sglang/srt/models/olmo2.py`, `python/sglang/srt/models/exaone4.py`,
  `python/sglang/srt/models/mellum.py`
- Files changed: `python/sglang/srt/models/llama.py`,
  `python/sglang/srt/models/starcoder2.py`, `python/sglang/srt/models/utils.py`,
  `test/registered/unit/models/test_attention_layer_construction.py`
- Repo rules and skills followed: `.claude/rules/comment-style.md`,
  `.claude/rules/general-code-style.md`, `.claude/rules/unit-test-admission.md`,
  `.claude/skills/write-sglang-test/SKILL.md`, `test/registered/unit/README.md`
