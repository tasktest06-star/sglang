# Transformers backend: reject sequence-classification checkpoints

## Summary

A `*ForSequenceClassification` or `*ForRewardModel` checkpoint served through
SGLang's Transformers backend loaded without an error or a warning, dropped the
trained `score.*` / `classifier.*` head weights, and answered every request with
a `hidden_size`-dimensional L2-normalized pooled embedding instead of
`num_labels` classification logits. This branch makes that configuration fail at
model construction with an error that names the checkpoint architecture and
tells you what to run instead. It does not add the missing head: the branch
converts a silent wrong answer into a diagnosable startup failure, and the head
itself remains open work.

| Field | Value |
| --- | --- |
| Issue | sgl-project/sglang#59464 |
| Upstream link | https://github.com/sgl-project/sglang/issues/59464 |
| Branch | `issue-59464-seqcls-head` |
| Type | Fix |
| Affected modules | `python/sglang/srt/models/transformers.py`, `docs/docs/supported-models/transformers_fallback.mdx`, `test/registered/unit/models/test_transformers.py` |

## Background

SGLang implements most popular architectures natively under
`python/sglang/srt/models/`. For everything else it has a **Transformers
backend** (`python/sglang/srt/models/transformers.py`): it builds the Hugging
Face backbone with `AutoModel.from_config`, swaps the linear layers for SGLang's
tensor-parallel ones, swaps attention for a `RadixAttention` instance, and wraps
the result in one of twelve entry classes. `--model-impl auto` (the default)
picks the native implementation when one exists and this backend otherwise;
`--model-impl transformers` forces this backend even when a native
implementation exists.

Which entry class you get is decided in
`python/sglang/srt/model_loader/utils.py` by `_get_transformers_backend_arch`.
It composes a class name from three independent bits:

- `MultiModal` when the config has a vision or audio sub-config,
- `MoE` when the config advertises experts,
- a task suffix: `ForCausalLM` for generation, and for pooling models either
  `ForSequenceClassification` (when the architecture name contains
  `sequenceclassification` or `rewardmodel`) or `EmbeddingModel`.

Two concepts matter for the rest of this document.

**A pooler** turns the per-token hidden states of a prefill into one vector per
request. `sglang/srt/layers/pooler.py` implements `LAST`, `CLS` and `MEAN`
pooling and an optional L2 normalization. An embedding model stops there and
returns that vector.

**A classification head** (HF calls it `score` on decoder models and
`classifier` on encoder models) is a trained `nn.Linear(hidden_size,
num_labels)` applied *after* pooling. Its output is the model's actual product:
a class logit vector, or for a reward model with `num_labels=1` a single scalar
reward. SGLang's native classification models call
`sglang.srt.layers.pooler.score_and_pool`, which pools and then applies that
head.

**Weight loading** goes through `AutoWeightsLoader`
(`python/sglang/srt/model_loader/auto_loader.py`). It first rewrites every
checkpoint weight name with a `WeightsMapper`, then walks the live module tree
and routes each name to the matching submodule or parameter. A name with no
destination raises `ValueError: No module or parameter named ...` **unless** its
prefix is listed in `ignore_unexpected_prefixes`, in which case it is dropped
with no log line at all.

## Root cause / motivation

The four `Transformers*ForSequenceClassification` entry classes were declared
as subclasses of `EmbeddingMixin`, which builds a `Pooler` and nothing else.
There is no `score` or `classifier` module anywhere in
`python/sglang/srt/models/transformers.py`, so there is nothing for the
checkpoint's head weights to load into — and `ignore_unexpected_prefixes`
listed exactly those prefixes, so the loader discarded them without a word.

The issue states the consequence plainly: a reward model such as
`Skywork/Skywork-Reward-V2-Qwen3-0.6B` (`num_labels=1`) "returns a 1024-d
normalized vector instead of a scalar reward".

### What the `score.` -> `classifier.` mapping is actually for

`TransformersBase.hf_to_sglang_mapper` contains four entries that look like the
beginnings of a head implementation:

```text
"model.score.":      "classifier.",
"model.classifier.": "classifier.",
"score.":            "classifier.",
"classifier.":       "classifier.",
```

They are not. Mapping a prefix to itself (`"classifier." -> "classifier."`) does
nothing on its own, and no module named `classifier` exists. Their only effect is
to stop the catch-all entries (`"model." -> "model."` and `"" -> "model."`) from
rewriting head names into the backbone namespace. Replaying
`WeightsMapper._map_name` with and without these four entries makes the purpose
exact:

```text
with the four entries:        without them:
  score.weight            ->    score.weight
    -> classifier.weight          -> model.score.weight
  model.score.weight      ->    model.score.weight
    -> classifier.weight          -> model.score.weight
  classifier.weight       ->    classifier.weight
    -> classifier.weight          -> model.classifier.weight
```

`ignore_unexpected_prefixes` lists `"classifier."` and `"score."`. A name that
arrives as `model.score.weight` matches neither, so the loader would raise
`No module or parameter named 'model.score'`. The mapping exists to funnel every
spelling of the head into the one prefix the ignore list covers — it is the
*silencer*, not a half-finished loader. **No part of a head path exists in this
backend.** That finding is why this branch diagnoses rather than implements.

### Why option (B), diagnose, and not option (A), implement the head

Writing the head is not a matter of adding one `nn.Linear`. The entry class is
chosen from the architecture *name*, so a single generic head has to be correct
for every HF family whose name ends in `ForSequenceClassification`, and those
families do not share a head shape:

- Decoder families (`MistralForSequenceClassification`,
  `Gemma3TextForSequenceClassification`, `Qwen3ForSequenceClassification`) use
  HF's generic head: pool the last non-pad token, then one bias-free
  `nn.Linear(hidden_size, num_labels)` named `score`. SGLang's native
  `Qwen3ForSequenceClassification` reproduces exactly this.
- Encoder families (`BertForSequenceClassification`,
  `DebertaV2ForSequenceClassification`, `ModernBertForSequenceClassification`)
  put trained layers *between* pooling and the head: a `pooler.dense` + `tanh`
  for BERT and DeBERTa, a `head.dense` + activation + `head.norm` for ModernBERT.
  A bare linear on the pooled CLS state silently drops those layers.

A generic single-linear head would therefore replace one silent wrong answer
with another for a whole family of checkpoints, and none of it is testable in
this sandbox: there is no GPU, no checkpoint, and `sglang` is not installable, so
no claim about numerical output could be verified. A refusal is correct for every
family, is verifiable by reading, and leaves the per-family head work to a change
that can be measured.

### Is `normalize` defaulting to `True` also wrong?

Yes, independently of the head — `python/sglang/srt/models/transformers.py:1143`
reads:

```python
normalize = bool(getattr(self.config, "normalize", True))
```

`normalize=True` is a defensible default for an *embedding* model. For a
classification head it destroys the output: L2-normalizing a `num_labels`-vector
discards its magnitude, and at `num_labels=1` it maps every score to exactly
`+1` or `-1`. Both of SGLang's other answers on this agree: native
`Qwen3ForSequenceClassification`
(`python/sglang/srt/models/qwen3_classification.py:145-151`) sets
`normalize = False` as soon as the config carries `id2label` or `label2id`, and
`_classification_spec` in
`python/sglang/srt/configs/embedding_model_spec.py:267-286` declares
`normalize=False` for the whole classification family. Whoever implements the
head must set `normalize=False`.

That line is also a defensive `getattr` of the kind
`.claude/rules/no-getattr-defensive.md` discourages (`normalize` is not a
`PretrainedConfig` field, so the default is load-bearing rather than defensive,
but the pattern hides which configs actually carry the key). This branch does not
touch it: with no head in the backend there is nothing for a different default to
correct, and changing the embedding default is a separate behavioural decision.

### Which architectures reach this path

The entry class is reached when **all three** hold:

1. `model_config.is_generation` is `False`. For architectures listed in
   `is_generation_model` (`python/sglang/srt/configs/model_config.py:2977-3009`
   — `Qwen2ForSequenceClassification`, `Qwen3ForSequenceClassification`,
   `LlamaForSequenceClassification`, `Qwen2ForRewardModel`,
   `Qwen3ForRewardModel`, `InternLM2ForRewardModel`,
   `BertForSequenceClassification`, `XLMRobertaForSequenceClassification`,
   `Gemma2ForSequenceClassification`, `Mistral3ForSequenceClassification`, ...)
   this holds unconditionally; for any other architecture it requires
   `--is-embedding`.
2. The architecture name contains `sequenceclassification` or `rewardmodel`
   (`_is_sequence_classification_model`).
3. The architecture has no native SGLang implementation, **or**
   `--model-impl transformers` was passed.

So, concretely:

| Example architecture | `--model-impl auto` | `--model-impl transformers` |
| --- | --- | --- |
| `Qwen3ForSequenceClassification`, `Qwen2ForRewardModel`, `LlamaForSequenceClassification`, `Gemma2ForSequenceClassification`, `BertForSequenceClassification`, `XLMRobertaForSequenceClassification`, `Mistral3ForSequenceClassification`, `Qwen3ForRewardModel`, `InternLM2ForRewardModel`, `NanbeigeForSequenceClassification` | native, correct | **hits the bug** |
| `MistralForSequenceClassification`, `Gemma3TextForSequenceClassification`, `Phi3ForSequenceClassification`, `MixtralForSequenceClassification`, any other HF `*ForSequenceClassification` with no native implementation | **hits the bug** (with `--is-embedding`) | **hits the bug** |

### The reference for "correct"

`python/sglang/srt/models/qwen3_classification.py:132-151` is what this backend
should eventually look like. `Qwen3ForSequenceClassification` builds
`self.score = nn.Linear(config.hidden_size, config.num_labels, bias=False)`,
sets `normalize=False` when the config declares labels, and forwards through
`score_and_pool(self.score, self.pooler, hidden_states, forward_batch,
input_ids)` — a shared helper
(`python/sglang/srt/layers/pooler.py:163-238`) that also covers multi-item
scoring and the `return_pooled_hidden_states` path. Its `load_weights` even
rejects a `score.bias` the bias-free head cannot hold
(`python/sglang/srt/models/qwen3_classification.py:88-92`). Serving
`Skywork/Skywork-Reward-V2-Qwen3-0.6B` on the default `--model-impl auto` takes
that path and is correct today; only `--model-impl transformers` breaks it.

## Code walkthrough — before

`python/sglang/srt/models/transformers.py:592` (on `main`) — the silencer, with
no accompanying head:

```python
        self.ignore_unexpected_prefixes.extend(["classifier.", "score."])
```

Every `score.*` and `classifier.*` weight that survives the mapper lands here and
is dropped. `AutoWeightsLoader` logs nothing on this branch — see
`_can_ignore_unexpected` and its two call sites,
`python/sglang/srt/model_loader/auto_loader.py:195-198` and `:275-278`, which
`continue` without a log line.

`python/sglang/srt/models/transformers.py:1656-1675` (on `main`) — four entry
classes, each an embedding model:

```python
class TransformersForSequenceClassification(EmbeddingMixin, TransformersBase):
    pass


class TransformersMoEForSequenceClassification(
    MoEMixin, EmbeddingMixin, TransformersBase
):
    pass


class TransformersMultiModalForSequenceClassification(
    MultiModalMixin, EmbeddingMixin, TransformersBase
):
    pass


class TransformersMultiModalMoEForSequenceClassification(
    MultiModalMixin, MoEMixin, EmbeddingMixin, TransformersBase
):
    pass
```

`EmbeddingMixin` is the whole of their behaviour
(`python/sglang/srt/models/transformers.py:1132-1141` on `main`):

```python
class EmbeddingMixin:
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.ignore_unexpected_prefixes.append("lm_head.")
        if not self.pp_group.is_last_rank:
            return
        pooling_name = str(getattr(self.config, "pooling_type", "LAST")).upper()
        pooling_type = PoolingType.CLS if pooling_name == "CLS" else PoolingType.LAST
        normalize = bool(getattr(self.config, "normalize", True))
        self.pooler = Pooler(pooling_type=pooling_type, normalize=normalize)
```

`TransformersBase.forward` then returns `self.pooler(hidden_states,
forward_batch)` whenever `get_embedding` is set, and a `Pooler` returns a pooled,
normalized `hidden_size`-vector. There is no point at which `num_labels` is read.

## Code walkthrough — after

`python/sglang/srt/models/transformers.py:592-595` — the ignore list is
unchanged, because dropping the head is correct for the causal and embedding
entry classes (serving a reward checkpoint as a plain embedding model is a real
request). What it gains is a statement of what it does and why the mapper 45
lines above is part of it:

```python
        # Drops a trained classification head rather than loading it: the mapper
        # above funnels every score./classifier. spelling into "classifier.",
        # which no class here owns as a module.
        self.ignore_unexpected_prefixes.extend(["classifier.", "score."])
```

`python/sglang/srt/models/transformers.py:1659-1673` — the message, as a pure
function of the config so a CPU unit test can assert on it without constructing a
model:

```python
def _sequence_classification_unsupported_message(config: PretrainedConfig) -> str:
    """Why a classification checkpoint cannot be served by the Transformers backend."""
    architecture = (config.architectures or ["This architecture"])[0]
    return (
        f"{architecture} resolves to the Transformers backend, which has no "
        "sequence-classification head: the checkpoint's score./classifier. weights "
        "are dropped at load time, so every request would return a pooled "
        "hidden-state embedding instead of num_labels classification logits. "
        "Serve it with an SGLang-native implementation of this architecture if one "
        "exists (--model-impl sglang), or, to ask for the pooled backbone embedding "
        "instead of classification scores, override the architecture with "
        '--json-model-override-args \'{"architectures": ["<BackboneModel>"]}\'. '
        "Head support is tracked in "
        "https://github.com/sgl-project/sglang/issues/59464"
    )
```

Three decisions are worth stating. The message names the **checkpoint's own**
architecture (`config.architectures[0]`, for example
`MistralForSequenceClassification`) rather than the resolved backend class name,
because that is the string the user typed into a config and can search for.
`config.architectures` is read directly, not through `getattr` with a default:
`PretrainedConfig.__init__` always sets the attribute, so a `getattr` would only
hide a rename — the `or [...]` guards the documented `None`, which is a value,
not a missing field. And it offers two concrete escapes rather than only naming
the problem: `--model-impl sglang` for an architecture that has a native
implementation, and a `--json-model-override-args` architecture override for
someone who genuinely wants the pooled backbone embedding and not a score.

`python/sglang/srt/models/transformers.py:1676-1687` — the refusal:

```python
class TransformersForSequenceClassification(EmbeddingMixin, TransformersBase):
    """Refuses to load. Registered so the architecture still resolves to a class
    whose error names the gap, instead of to the pooled-embedding path whose
    output silently looks like a score."""

    def __init__(
        self,
        config: PretrainedConfig,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ) -> None:
        raise ValueError(_sequence_classification_unsupported_message(config))
```

The raise happens **before** `super().__init__()`, so nothing is built: no
meta-device `AutoModel`, no tensor-parallel linear allocation, no attention
instances, no weight download. The class stays in `EntryClass` on purpose. The
alternative — raising in `resolve_transformers_arch` in
`python/sglang/srt/model_loader/utils.py` — would fail marginally earlier but
leave these four classes unreachable dead code, and would move the error away
from the thing that is actually missing. Keeping the error here also means a
future head implementation deletes this `__init__` and fills the same class.

`python/sglang/srt/models/transformers.py:1690-1705` — the other three variants
now inherit the guard instead of re-listing `EmbeddingMixin`:

```python
class TransformersMoEForSequenceClassification(
    MoEMixin, TransformersForSequenceClassification
):
    pass


class TransformersMultiModalForSequenceClassification(
    MultiModalMixin, TransformersForSequenceClassification
):
    pass


class TransformersMultiModalMoEForSequenceClassification(
    MultiModalMixin, MoEMixin, TransformersForSequenceClassification
):
    pass
```

This avoids repeating the `__init__` four times and gives a future head a single
home. It preserves the method resolution order exactly — `MultiModalMixin` still
precedes `MoEMixin`, which still precedes `EmbeddingMixin`, which still precedes
`TransformersBase`:

```text
before: [MultiModalMixin, MoEMixin, EmbeddingMixin, TransformersBase]
after:  [MultiModalMixin, MoEMixin, TransformersForSequenceClassification,
         EmbeddingMixin, TransformersBase]
```

`TransformersBase.__init_subclass__` merges `hf_to_sglang_mapper` across the
whole MRO, so re-parenting could in principle change the merged mapping. Replayed
offline for all four classes, the merged dictionaries are byte-identical before
and after (the inserted class contributes only the base mapper it already
inherited, and the one colliding key,
`"language_model.model." -> "model.language_model."`, has the same value in both
contributors).

`docs/docs/supported-models/transformers_fallback.mdx:4` claimed the fallback
"works for ... embedding, and sequence-classification models". The claim was
false, so the sentence now stops at embedding models and a following paragraph
states the limitation, the startup failure, the tracking issue, and the list of
natively supported classification architectures.

## Flowcharts

### Figure 1 — where a classification checkpoint goes

```mermaid
flowchart TD
    A["Checkpoint config.architectures<br/>e.g. MistralForSequenceClassification"] --> B{"Native SGLang impl?<br/>ModelRegistry.is_arch_supported"}
    B -- "yes and --model-impl auto" --> C["Native class, e.g.<br/>Qwen3ForSequenceClassification<br/>score head + score_and_pool"]
    B -- "no, or --model-impl transformers" --> D["resolve_transformers_arch<br/>model_loader/utils.py:111"]
    D --> E["_get_transformers_backend_arch<br/>model_loader/utils.py:79"]
    E --> F{"model_config.is_generation?"}
    F -- "True" --> G["Transformers*ForCausalLM"]
    F -- "False" --> H{"arch name has<br/>sequenceclassification<br/>or rewardmodel?"}
    H -- "no" --> I["Transformers*EmbeddingModel"]
    H -- "yes" --> J["Transformers*ForSequenceClassification"]
    J --> K["_initialize_model<br/>model_loader/loader.py:373"]
    K --> L["ValueError:<br/>no sequence-classification head"]

    style C fill:#dff0d8,stroke:#3c763d
    style J fill:#fcf8e3,stroke:#8a6d3b
    style L fill:#f2dede,stroke:#a94442
```

*Figure 1. Architecture resolution for a classification checkpoint, ending in
the new refusal.*

Reading it: the architecture name decides everything. A natively implemented
architecture on the default `--model-impl auto` takes the green path and is
correct today. Everything else lands in `resolve_transformers_arch`, which
composes a backend class name from three independent facts; only the combination
"pooling model" **and** "name says classification" reaches the yellow class, and
constructing it now ends at the red node instead of building a pooler. The two
other suffixes, `ForCausalLM` and `EmbeddingModel`, are untouched — which is why
the test asserts that neither inherits the guard.

### Figure 2 — before vs. after, for one request

```mermaid
flowchart LR
    subgraph BEFORE["Before: silent wrong answer"]
        direction TB
        B1["Load Skywork-Reward-V2-Qwen3-0.6B<br/>--model-impl transformers"] --> B2["AutoWeightsLoader<br/>score.weight -> classifier.weight"]
        B2 --> B3["ignore_unexpected_prefixes<br/>drops it, no log line"]
        B3 --> B4["Server starts, reports healthy"]
        B4 --> B5["POST /v1/embeddings"]
        B5 --> B6["Pooler(LAST, normalize=True)"]
        B6 --> B7["1024 floats, unit L2 norm<br/>head never applied"]
    end

    subgraph AFTER["After: diagnosable failure"]
        direction TB
        A1["Load Skywork-Reward-V2-Qwen3-0.6B<br/>--model-impl transformers"] --> A2["TransformersForSequenceClassification<br/>.__init__"]
        A2 --> A3["ValueError names the architecture,<br/>names num_labels, names<br/>--model-impl sglang and the<br/>architecture override"]
        A3 --> A4["Server refuses to start"]
        A4 --> A5["Operator drops --model-impl transformers"]
        A5 --> A6["Native Qwen3ForSequenceClassification<br/>score_and_pool -> 1 scalar reward"]
    end

    style B7 fill:#f2dede,stroke:#a94442
    style A3 fill:#fcf8e3,stroke:#8a6d3b
    style A6 fill:#dff0d8,stroke:#3c763d
```

*Figure 2. The same reward-model deployment before and after the change.*

Reading it: before, the only observable difference between a working reward model
and a broken one was the shape and the values of the returned vector — the load
succeeded, the health check passed, and `/v1/embeddings` answered 200. Nothing in
the logs mentioned the dropped head. After, the failure is at startup, in one
message, and the message contains the next command to run. The important thing
the right-hand column does *not* claim is that the Transformers backend now
serves this checkpoint: the fix routes the operator to a path that works, it does
not make this path work.

## Behavioural contract

What callers may rely on after this change:

- Constructing any of `TransformersForSequenceClassification`,
  `TransformersMoEForSequenceClassification`,
  `TransformersMultiModalForSequenceClassification` or
  `TransformersMultiModalMoEForSequenceClassification` raises `ValueError`
  before any model state is allocated. The message contains
  `config.architectures[0]`, the phrase `no sequence-classification head`, the
  word `num_labels`, and `--model-impl sglang`.
- Serving a `*ForSequenceClassification` / `*ForRewardModel` checkpoint via the
  Transformers backend fails at server startup rather than at first request.
- All four classes remain registered in `EntryClass`, so architecture resolution
  still maps these names to a class and the error is the backend's own, not a
  generic "architecture not supported".
- Every other entry class — all `ForCausalLM` and all `EmbeddingModel` variants —
  behaves exactly as before, including the dropping of `score.*` / `classifier.*`
  weights when a classification checkpoint is deliberately served as a causal or
  embedding model.

Intentionally left unchanged:

- **No classification head is added.** `num_labels` is still never read by this
  backend. Upstream issue sgl-project/sglang#59464 stays open.
- **`normalize` still defaults to `True`** in `EmbeddingMixin`
  (`python/sglang/srt/models/transformers.py:1143`), and the defensive `getattr`
  around it is left in place. Both are wrong for a classification head and right
  for an embedding model; with no head present there is nothing to correct, and
  changing the embedding default is a separate decision.
- **`ignore_unexpected_prefixes` still lists `"classifier."` and `"score."`**,
  and the four `score.` / `classifier.` mapper entries stay. Removing them would
  turn head weights into `model.score.*`, which no ignore rule covers, and would
  break serving a classification checkpoint as a causal or embedding model with
  `No module or parameter named 'model.score'`.
- **No new server argument or environment variable**, and no escape hatch that
  restores the old output. The old output was numerically meaningless as a score.

## Testing and verification

Added to `test/registered/unit/models/test_transformers.py` (the existing
CPU-only unit test file for this backend, registered with
`register_cpu_ci(est_time=5, suite="base-a-test-cpu")`), class
`TestSequenceClassificationGuard`:

1. `test_guard_covers_the_classification_entry_classes_only` — every `EntryClass`
   whose name ends in `ForSequenceClassification` subclasses the guarded class
   and raises `ValueError` matching `no sequence-classification head`; every
   other entry class does **not** subclass it. The negative half is the point: it
   turns red if the guard is ever hoisted into `EmbeddingMixin` or
   `TransformersBase`, which would break embedding and causal serving, and the
   positive half turns red if a fifth classification variant is added without the
   guard.
2. `test_message_names_the_architecture_and_a_way_out` — the message carries the
   checkpoint architecture, `num_labels`, and `--model-impl sglang`. Without this
   the guard could degrade into a bare "not supported" that tells an operator
   nothing.
3. `test_only_classification_checkpoints_resolve_to_the_guarded_class` — pins
   `_get_transformers_backend_arch` for four inputs:
   `MistralForSequenceClassification` and `Qwen2ForRewardModel` (pooling) resolve
   to `TransformersForSequenceClassification`; `MistralModel` (pooling) resolves
   to `TransformersEmbeddingModel`; `MistralForCausalLM` (generation) resolves to
   `TransformersForCausalLM`. The guard is only worth anything for checkpoints the
   resolver actually sends to it, so a routing change that redirected a reward
   checkpoint to `TransformersEmbeddingModel` would restore the silent wrong
   answer without tripping tests 1 and 2.

### What was run

```bash
/usr/bin/python3.13 -m compileall -q \
  python/sglang/srt/models/transformers.py \
  test/registered/unit/models/test_transformers.py

/workshop/tools/run-precommit.sh /workshop/work/59464 \
  python/sglang/srt/models/transformers.py \
  test/registered/unit/models/test_transformers.py \
  docs/docs/supported-models/transformers_fallback.mdx
```

Both clean (`ruff-format` rewrote the test file once; re-running was clean).

Three standalone Python checks, none of which import `sglang`, confirmed the
reasoning in this document:

- Replaying `WeightsMapper._map_name`'s prefix sort with and without the four
  `score.` / `classifier.` entries, producing the mapping table in "Root cause".
- Replaying `TransformersBase.__init_subclass__`'s mapper merge over the old and
  new MROs for all four classes: the merged dictionaries are equal.
- Replaying the class hierarchy with stub mixins: all four classes raise
  `ValueError` from `TransformersForSequenceClassification.__init__`, and the
  stand-in `TransformersBase.__init__` (which asserts if reached) never runs.

### What was not run, and why

- **The new unit test has not been executed.** `sglang` is not installed in this
  sandbox and cannot be installed (no GPU, 2 CPUs, ~7 GB RAM), so
  `sglang.srt.models.transformers` cannot be imported. The test's logic was
  validated against standalone replicas of the functions it calls, not against
  the real imports. A reviewer should run:

  ```bash
  pytest test/registered/unit/models/test_transformers.py -v
  ```

- **No server was launched and no checkpoint was loaded**, so the startup error
  has not been observed end to end. A reviewer with a GPU should confirm the
  before/after on a real reward model:

  ```bash
  # Before this change: starts, and /v1/embeddings returns 1024 normalized floats.
  # After this change: exits with the new ValueError naming Qwen3ForSequenceClassification.
  python3 -m sglang.launch_server \
    --model-path Skywork/Skywork-Reward-V2-Qwen3-0.6B \
    --model-impl transformers \
    --is-embedding \
    --port 30000

  # Unaffected control: the native path, which returns a scalar reward.
  python3 -m sglang.launch_server \
    --model-path Skywork/Skywork-Reward-V2-Qwen3-0.6B \
    --is-embedding \
    --port 30000
  ```

- **No accuracy or performance measurement.** This change adds no compute path,
  so there is nothing to measure.

## Risk, blast radius and rollback

Blast radius is narrow and hardware-independent: the change touches only the four
`Transformers*ForSequenceClassification` entry classes, one comment, and one docs
page. No kernel, attention backend, quantization path, or accelerator-specific
code is involved, so CUDA, ROCm, XPU and NPU behave identically.

The behavioural risk is the deliberate one: a deployment that is currently
serving a `*ForSequenceClassification` checkpoint through the Transformers
backend will stop starting. That deployment is returning normalized pooled
embeddings where it reports classification scores, so failing is the intended
outcome; the error message carries the two supported alternatives. No test in
`test/registered/` serves a classification checkpoint through this backend —
`test_transformers_models.py`, `test_transformers_backend_eval.py` and
`test_weight_loader_v2_e2e.py` all use generation models — so CI is unaffected.

Secondary risk: the re-parenting of the three variant classes changes their MRO
and therefore, in principle, the merged `hf_to_sglang_mapper`. This was checked
offline and is byte-identical, and is in any case unreachable while the
constructor raises.

Rollback is a single revert of the commit. Reverting restores the old silent
behaviour exactly — the ignore list, the mapper and `EmbeddingMixin` were not
modified.

## References

- Upstream issue: [sgl-project/sglang#59464](https://github.com/sgl-project/sglang/issues/59464)
- `python/sglang/srt/models/transformers.py` — the Transformers backend; entry
  classes at the bottom of the file, `TransformersBase.hf_to_sglang_mapper` at
  line 541, `ignore_unexpected_prefixes` at line 595, `EmbeddingMixin` at line
  1135, the guard at lines 1659-1705.
- `python/sglang/srt/model_loader/utils.py:72-100` — `_is_sequence_classification_model`
  and `_get_transformers_backend_arch`, the routing that selects these classes.
- `python/sglang/srt/model_loader/auto_loader.py:82-113, 195-198, 275-281` —
  `WeightsMapper._map_name` and the unlogged `ignore_unexpected_prefixes` branch.
- `python/sglang/srt/models/qwen3_classification.py:132-151` — the native
  reference implementation of a correct classification head.
- `python/sglang/srt/layers/pooler.py:163-238` — `score_and_pool`, the shared
  head-plus-pooling helper a future head implementation should reuse.
- `python/sglang/srt/configs/embedding_model_spec.py:267-286` —
  `_classification_spec`, which declares `normalize=False` for the family.
- `python/sglang/srt/configs/model_config.py:2977-3009` — `is_generation_model`,
  which decides whether an architecture is a pooling model without `--is-embedding`.
- `docs/docs/supported-models/transformers_fallback.mdx` — the page whose
  capability claim this branch corrects.
- Repo rules followed: `.claude/rules/comment-style.md`,
  `.claude/rules/general-code-style.md`,
  `.claude/rules/unit-test-admission.md`,
  `.claude/rules/no-getattr-defensive.md`, and the
  `write-sglang-test` skill plus `test/registered/unit/README.md` for test
  placement and CI registration.
