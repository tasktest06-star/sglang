# Image number limitation for image processors (issue #8540)

## Summary

Upstream issue #8540 asks for a cap on the number of images a single multimodal
request may carry, so that one request cannot drive the server out of memory.
It proposes three steps: a per-processor constant, validation in the base
processor, and a server argument that changes the value. This branch adds the
missing per-processor piece and wires it into the request-validation gate that
already exists. `BaseMultimodalProcessor` gains an `IMAGE_NUM_LIMITATION` class
attribute that defaults to `None` (unlimited), a subclass may override it, and
`--limit-mm-data-per-request` overrides both. The gate stays where it already
is, `TokenizerManager._validate_mm_limits`, so no per-model processor file
changes. The same change also fixes the item count, which previously counted
the `None` placeholders that batch normalization inserts for text-only entries.

| Field | Value |
| --- | --- |
| Issue | `[Feature] Implement Image Number Limitation for Image Processors` |
| Upstream link | https://github.com/sgl-project/sglang/issues/8540 |
| Branch | `feat/issue-8540-image-count-limit` |
| Type | Feat |
| Affected modules | `srt/multimodal/processors/base_processor.py`, `srt/multimodal/mm_utils.py`, `srt/managers/tokenizer_manager.py`, `srt/arg_groups/fields/mm.py` |

The diff is 85 insertions and 14 deletions across four source files and the
generated server-argument reference, plus one new unit test.

## Background

### How a multimodal request reaches a GPU

A chat request with images arrives at an HTTP entrypoint
(`/v1/chat/completions`, handled by `srt/entrypoints/openai/serving_chat.py`,
or `/generate`, handled by `srt/entrypoints/http_server.py`). The entrypoint
turns the request into a `GenerateReqInput`, whose `image_data`, `video_data`
and `audio_data` fields hold whatever the caller sent: URLs, file paths, base64
strings, raw bytes, PIL images, or pre-computed embeddings.

`TokenizerManager.generate_request` (`srt/managers/tokenizer_manager.py:1327`)
then calls `_tokenize_one_request` (`:1634`) once per request. For a request
that carries media, that method:

1. checks the request against the served model (for example, it rejects audio
   when the checkpoint's audio tower is disabled),
2. enters `media_budget()`, the host-memory accounting context,
3. calls `_validate_mm_limits(obj)`,
4. calls `mm_processor.process_mm_data_async(...)`, which fetches and decodes
   the media and runs the Hugging Face image processor,
5. sends the resulting `MultimodalDataItem`s to the scheduler over ZMQ.

Step 4 is where the memory goes. Everything before it is cheap: the request
holds only URLs or encoded bytes.

### What "fast image processor" means here

Transformers ships a "fast" image processor for most vision models: instead of
PIL and NumPy on the CPU, it resizes and normalizes with `torchvision` tensor
ops, which SGLang can place on a GPU. `--mm-preprocessing-device` and
`_fast_image_processor_device` decide the device; by default this is the same
device as `--base-gpu-id`, which is the GPU the scheduler loads weights and the
KV cache pool onto.

Preprocessing one image materializes several full-resolution float tensors at
once: the decoded `uint8` image, the resized float copy, the normalized copy,
and the patch-split view. For a 4K image (3840x2160) a single float32 RGB copy
is `3840 * 2160 * 3 * 4` bytes, about 95 MiB, so a handful of live copies per
image reaches the "roughly 1 GiB for each 4K image" that the issue reports.
That memory is allocated in the tokenizer process, on a device whose free
memory the scheduler has already budgeted for KV cache.

`BaseMultimodalProcessor.retry_on_cpu_after_gpu_oom`
(`srt/multimodal/processors/base_processor.py:271`) exists because this already
happens: when preprocessing hits a CUDA OOM, `retry_on_cpu_after_gpu_oom`
(`srt/multimodal/serving_preprocessing.py:39`) logs a warning and redoes the
work on the CPU. That is a recovery path, not a bound. It fires after the
allocation failed, it does not stop the next request from doing the same, and
when the retry is not available the caller gets a 500.

### What already existed

`--limit-mm-data-per-request` is an existing server argument
(`srt/arg_groups/fields/mm.py:171`) that takes a JSON object such as
`'{"image": 5, "video": 1, "audio": 1}'`. `_validate_mm_limits`
(`srt/managers/tokenizer_manager.py:2369` on `main`) enforces it, and the rust
`api_server` enforces the same limits in its prefetch stage
(`rust/sglang-server/src/api_server/core/prefetch.rs`) with a byte-identical
error message. So step 3 of the issue, "incorporate a server argument", is
already done upstream, and so is the enforcement point.

What did not exist is steps 1 and 2: a per-processor constant and a default. A
search for the names the issue uses finds nothing:

```bash
grep -rn "IMAGE_NUM_LIMIT\|image_num_limit" python/sglang/srt/
# no matches on main
```

`InternVLProcessor.IMAGE_MAX_NUM = 12`
(`srt/multimodal/processors/internvl.py:33`) looks like a per-processor image
cap but is not one. It is the maximum number of dynamic *tiles* InternVL cuts a
single image into, used as `max_num=IMAGE_MAX_NUM` in
`dynamic_preprocess` (`internvl.py:144`); it bounds work per image, not images
per request. Comments on the issue that read it as an existing per-processor
count limit are mistaken.

`max_image_tokens` is also unrelated: it is a token budget (for example
`srt/configs/muse_glimmer_processing.py:96`), which bounds how many prompt
tokens one image expands into after preprocessing. A token budget does not stop
a request from preprocessing 200 images; the cost this issue is about is paid
before any token count is known.

## Root cause / motivation

The upstream issue states it plainly:

> At present, there is no limitation on the number of images during the
> processing of mm data. It is necessary to impose such a limitation to prevent
> potential OOM and other problems.
>
> (When using fast image processor, the GPU memory usage is roughly **1GiB**
> for each **4K** image)

Three gaps make that true on `main`:

1. **No default.** `_validate_mm_limits` returns immediately when
   `--limit-mm-data-per-request` is unset, which is the default. An operator
   who has never heard of the flag runs with no cap at all, and a single
   request with 200 images is accepted and preprocessed.
2. **No way for a model to express its own cost.** Two models do not have the
   same per-image cost, so the right cap is model-dependent, but a processor
   has nowhere to say so. The issue's step 1 asks for exactly this.
3. **The count is wrong for padded batches.** `len(data)` counts every list
   element, including the `None` placeholders that
   `GenerateReqInput._normalize_image_data` (`srt/managers/io_struct.py:788`)
   inserts so a batch's media lists line up with its prompts. A batch entry
   whose `image_data` is `[None]` carries no image, as `has_valid_data`
   (`srt/multimodal/mm_utils.py:63`) agrees, but the old counter scored it as
   one. A limit of `0` for a modality is a real configuration — the
   EmbeddingGemma2 cookbook page uses
   `--limit-mm-data-per-request '{"image": 0, "video": 0, "audio": 0}'` to keep
   the vision tower off the GPU — so a batch entry that carries audio and an
   `image_data` of `[None]` was rejected for an image it never sent.

## Code walkthrough — before

### `python/sglang/srt/managers/tokenizer_manager.py:2369`

```python
    def _validate_mm_limits(
        self, obj: Union[GenerateReqInput, EmbeddingReqInput]
    ) -> None:
        if not get_mm().limit_mm_data_per_request:   # (1) unset means no cap
            return

        for modality, limit in get_mm().limit_mm_data_per_request.items():
            data = getattr(obj, f"{modality}_data", None)
            if data:                                 # (2) [None] is truthy
                count = len(data) if isinstance(data, list) else 1   # (3)
                if count > limit:
                    raise ValueError(
                        f"{modality.capitalize()} count {count} exceeds limit {limit} per request."
                    )
```

1. The server argument is the only source of a limit. Unset, which is the
   default, means the gate does nothing.
2. `[None]`, the placeholder a text-only batch entry carries, passes this
   truthiness check.
3. `len()` counts placeholders and does not flatten a nested list, so the count
   does not match what `has_valid_data` calls media.

The mechanism around it is already right, and this branch keeps it: raising
`ValueError` from here is how every other request-validation failure in this
method reports itself, and the entrypoints turn it into a 400
(`srt/entrypoints/openai/serving_base.py:153`,
`srt/entrypoints/http_server.py:1078`).

### `python/sglang/srt/multimodal/processors/base_processor.py:276`

The class-attribute block that per-model processors override has no image-count
entry. `auto_mm_preprocess_cache_size_mb` is the precedent this branch follows,
down to the comment that spells out the override rule:

```python
    # Models opt in by assigning a non-zero default. A user-provided server
    # argument overrides this value; zero disables storage and cache-key work.
    auto_mm_preprocess_cache_size_mb = 0
    ...
    # Set only where the vision tower casts pixel values to the model dtype
    # before any arithmetic; the processor then sends them in that dtype.
    pixel_values_in_model_dtype = False
```

### `python/sglang/srt/arg_groups/fields/mm.py:171`

```python
    limit_mm_data_per_request: A[
        Optional[Union[str, Dict[str, int]]],
        Arg(
            help='Limit the number of multimodal inputs per request. e.g. \'{"image": 1, "video": 1, "audio": 1}\'',
            type_parser=json.loads,
        ),
    ] = None
```

The help text says what the flag sets but not what happens to a modality left
out, nor whether a video counts once or once per frame.

## Code walkthrough — after

### `python/sglang/srt/multimodal/processors/base_processor.py:296`

```python
    # Images one request may carry. None means unlimited, so every model keeps
    # the behaviour it has today; a model assigns a number when its own
    # preprocessing makes a large image batch expensive (a fast image processor
    # holds roughly 1 GiB of GPU memory per 4K image). An explicit
    # --limit-mm-data-per-request entry for "image" overrides this value. The
    # gate that reads it is `mm_utils.validate_mm_item_limits`, called from
    # `TokenizerManager._validate_mm_limits` before any media is fetched.
    IMAGE_NUM_LIMITATION: Optional[int] = None
```

Decisions behind this:

- **The name is the issue's.** `IMAGE_NUM_LIMITATION` is what the issue's step 1
  asks for and what the design discussion on #21838 and #38660 converged on.
  Upper case matches the neighbouring per-processor constants
  (`IMAGE_MAX_NUM`, `VIDEO_MAX_NUM`, `IM_START_TOKEN_ID`); the lower-case
  attributes in this block are flags rather than numbers a model tunes.
- **The default is `None`, not the `5` the issue suggests.** A default of 5
  would reject requests that work today, which is a breaking change for anyone
  already sending six images, and the right number is model-dependent and not
  measurable in this sandbox. `None` keeps every served model behaving exactly
  as it does on `main` until an operator opts in. This is an assumption, and it
  is a deliberate departure from the issue text: see "Behavioural contract".
- **It lives on the base class, not in each processor.** One attribute with an
  inherited default means a model opts in with a single line, and none of the 74
  files under `srt/multimodal/processors/` change.

### `python/sglang/srt/multimodal/mm_utils.py:86`

```python
def resolve_mm_item_limits(mm_processor) -> Dict[str, int]:
    """Media items one request may carry, keyed by modality name.

    Precedence, highest first:

    1. ``--limit-mm-data-per-request``, an operator's explicit choice;
    2. the processor's class-level ``IMAGE_NUM_LIMITATION``, for images only;
    3. the base default, which is unlimited.

    A modality absent from the result is unlimited. Explicitly configured
    modalities keep their configured order, so a request over two limits at
    once is reported against the same modality the rust api_server reports
    (see ``rust/sglang-server/src/api_server/core/prefetch.rs``).

    ``mm_processor`` is read with ``getattr`` because the token-space
    processors do not derive from ``BaseMultimodalProcessor``; they take the
    unlimited default until they declare the attribute themselves.
    """
    limits: Dict[str, int] = dict(get_mm().limit_mm_data_per_request or {})
    image_limit = getattr(mm_processor, "IMAGE_NUM_LIMITATION", None)
    if image_limit is not None:
        limits.setdefault("image", image_limit)
    return limits
```

Decisions behind this:

- **`setdefault`, not `update`, encodes the precedence.** The server argument is
  copied first and the processor default only fills a gap, so an explicit
  `{"image": 10}` beats a processor that asked for 2, in both directions. A
  configured `{"image": 0}` also survives, which `limits.get("image") or ...`
  would have dropped.
- **Copying the configured dict first preserves its order.** The loop reports
  the first over-limit modality, and the rust prefetch gate does the same in
  the same order. An inherited image limit is appended last, so it never
  displaces an operator's configured modality in the error.
- **`getattr` instead of an attribute access or a method.**
  `TokenSpaceSGLangProcessor`
  (`srt/multimodal/token_space_mm_process/serving_processor.py:59`) is a valid
  `mm_processor` and does not subclass `BaseMultimodalProcessor`, so a method
  on the base class would raise `AttributeError` for those models.
- **It lives in `mm_utils.py`, next to `has_valid_data`.** That module already
  holds the request-level media helpers this one has to agree with, it already
  imports `get_mm`, and putting the resolver there keeps `base_processor.py`
  (1764 lines, against the contribution guide's 2000-line ceiling) from growing
  and avoids a new module-level import between the two files. The constant
  itself stays on the base processor, which is what the issue's step 1 asks for.

### `python/sglang/srt/multimodal/mm_utils.py:111`

```python
def validate_mm_item_limits(mm_processor, obj) -> None:
    """Raise ``ValueError`` when ``obj`` carries more media than this server takes.

    ``obj`` is a ``GenerateReqInput`` or ``EmbeddingReqInput``; only its
    ``<modality>_data`` fields are read. The caller runs this before any media
    is fetched, decoded or handed to a vision tower, so an over-limit request
    costs no host or device memory.

    One item of ``image_data`` is one image, whatever its resolution. A video
    counts once against the ``video`` limit, not once per decoded frame,
    because the frame count is chosen downstream and the caller only sees what
    it sent.
    """
    for modality, limit in resolve_mm_item_limits(mm_processor).items():
        count = count_valid_data(getattr(obj, f"{modality}_data", None))
        if count > limit:
            raise ValueError(
                f"{modality.capitalize()} count {count} exceeds limit {limit} per request."
            )
```

Decisions behind this:

- **The loop is a plain function, not a method.** A CPU test can then call the
  gate directly with a real `GenerateReqInput` and a real processor class,
  instead of assembling a `TokenizerManager` with `__new__` and hand-set
  attributes. `scripts/lint/check_test_constructor_bypass.py` rejects new
  `__new__` call sites in tests and names this exact remedy: "move the logic
  under test into a plain module the test constructs directly".
- **No early return for an empty limit set.** Iterating an empty dict is the
  same no-op, with one branch fewer to keep in step with the resolver.
- **The error message is unchanged from `main`, deliberately.** The rust
  `api_server` reproduces this string byte for byte and asserts on it
  (`rust/sglang-server/src/api_server/core/prefetch.rs`, test
  `per_modality_limits_match_python_before_fetching`). It already names both the
  actual count and the limit, which is what a caller needs.
- **`ValueError`, not `assert` and not truncation.** An assertion would be
  stripped under `python -O` and would read as a 500; silently dropping images
  would answer a question the caller did not ask.

### `python/sglang/srt/multimodal/mm_utils.py:71`

```python
def count_valid_data(data) -> int:
    """Media items one request carries for a modality.

    Counts the same items :func:`has_valid_data` reads as media, so a ``None``
    placeholder does not count: batch normalization fills the media list of a
    text-only batch entry with ``None``, and counting those would reject a
    request that carries no media at all.
    """
    if data is None:
        return 0
    if isinstance(data, list):
        return sum(1 for item in flatten_nested_list(data) if item is not None)
    return 1
```

This sits next to `has_valid_data` and mirrors it exactly: same `None` handling,
same `flatten_nested_list`, so "does this request carry media" and "how much
media does it carry" cannot disagree. `count_valid_data(x) > 0` is now
equivalent to `has_valid_data(x)`.

### `python/sglang/srt/managers/tokenizer_manager.py:2369`

```python
    def _validate_mm_limits(
        self, obj: Union[GenerateReqInput, EmbeddingReqInput]
    ) -> None:
        """Reject a request that carries more media than this server accepts.

        The cap is ``--limit-mm-data-per-request``, else the processor's own
        ``IMAGE_NUM_LIMITATION`` for images, else unlimited. Too many items is
        the caller's error, so ``validate_mm_item_limits`` raises
        ``ValueError``, which the HTTP and OpenAI entrypoints return as a 400
        rather than a 500.
        """
        validate_mm_item_limits(self.mm_processor, obj)
```

Decisions behind this:

- **The gate did not move.** The issue says "modify the `baseprocessor` to
  utilize this constant for request validation", but the base processor's own
  entry points (`load_mm_data`, `validate_mm_data`) are reached only by the 57
  of the 74 files under `srt/multimodal/processors/` that mention them, and only
  after the request has been admitted and its media fetched. `_validate_mm_limits`,
  called at `tokenizer_manager.py:1757`, is the one point every media-bearing
  request passes through before any fetch, and `self.mm_processor` is guaranteed
  non-`None` there (`:1744` only enters this block when it is set). The constant
  lives on the base processor, as the issue asks; the enforcement reads it from
  the single chokepoint, so no per-model processor file changes.
- **The method stays, as a one-line delegation.** `_validate_mm_limits` is the
  name the rust port's comments point at and the name existing tests patch
  (`test_tokenizer_manager_audio_rejection.py`), so renaming or removing it
  would churn more than it gains.

### `python/sglang/srt/arg_groups/fields/mm.py:174`

```python
            help='Limit the number of multimodal inputs per request. e.g. \'{"image": 1, "video": 1, "audio": 1}\'. '
            "A request over a limit is rejected with a 400 before any media is "
            "fetched. A modality left out is unlimited, except that images fall "
            "back to the processor's IMAGE_NUM_LIMITATION where it sets one. A "
            "video counts once, not once per decoded frame.",
```

The matching row in `docs/docs/advanced_features/server_arguments.mdx` carries
the same text, which is what
`test/registered/unit/server_args/test_server_args_docs_coverage.py` asks for
("lift the help text from the field's `Arg(help=...)`").

### Counting rule, stated precisely

| Input | Counts as |
| --- | --- |
| One URL, path, base64 string, byte string or PIL image in `image_data` | 1 image |
| Five images in one chat message, or spread over five messages | 5 images, because they arrive as five `image_data` entries |
| A nested list, e.g. `[["a.png", "b.png"]]` | 2 images (the list is flattened) |
| A `None` entry, `[]`, or `[None]` | 0 images |
| One `{"format": "precomputed_embedding", ...}` item | 1 image |
| One video in `video_data` | 1 video, never N frames |
| One audio clip in `audio_data` | 1 audio |

Videos count once per clip and not once per frame on purpose. The frame count
is chosen downstream, by `frame_count_limit` in
`base_processor.submit_data_loading_tasks` and by model-specific settings such
as `InternVLProcessor.DEFAULT_VIDEO_NUM_FRAMES`; a caller that sends one clip
and is told "Image count 32 exceeds limit 5" would be told about a number it
never chose. An operator who wants to bound frame-expanded work sets the
`video` limit, which is enforced here in the same loop.

## Flowcharts

### Diagram 1 — where the gate sits in the multimodal request lifecycle

```mermaid
flowchart TD
    A["HTTP POST /v1/chat/completions<br/>or /generate"] --> B["entrypoint builds GenerateReqInput<br/>image_data / video_data / audio_data<br/>still URLs or encoded bytes"]
    B --> C["TokenizerManager.generate_request<br/>tokenizer_manager.py:1327"]
    C --> D["_tokenize_one_request<br/>tokenizer_manager.py:1634"]
    D --> E{"obj.contains_mm_input()?"}
    E -- no --> F["tokenize text only"]
    E -- yes --> G["media_budget() context"]
    G --> H["GATE: _validate_mm_limits -> validate_mm_item_limits<br/>tokenizer_manager.py:2369, mm_utils.py:111"]
    H --> I["resolve_mm_item_limits<br/>mm_utils.py:86"]
    I --> I1["--limit-mm-data-per-request"]
    I --> I2["processor IMAGE_NUM_LIMITATION<br/>base_processor.py:303"]
    I --> I3["base default: unlimited"]
    H -- "count > limit" --> X["raise ValueError<br/>-> 400 Bad Request<br/>nothing fetched"]
    H -- "within limits" --> J["mm_processor.process_mm_data_async"]
    J --> K["load_mm_data -> _load_media_lists<br/>fetch URLs, decode images"]
    K --> L["HF fast image processor<br/>resize + normalize on base_gpu_id<br/>~1 GiB of GPU memory per 4K image"]
    L --> M["MultimodalDataItem list -> ZMQ"]
    M --> N["Scheduler prefill -> vision tower forward"]

    style H fill:#fff3cd,stroke:#856404
    style X fill:#f8d7da,stroke:#721c24
    style L fill:#d1ecf1,stroke:#0c5460
```

Reading it: everything above the gate is metadata. The request holds strings and
byte buffers, and nothing has been fetched or allocated on a device. The gate is
the last point at which rejecting a request is free. One step later,
`_load_media_lists` fetches and decodes every item, and the step after that hands
them to the fast image processor on `--base-gpu-id`, which is the same device
the scheduler sized its KV cache pool against. The limit is resolved from three
sources in order, and the first that sets a value for the modality wins.

### Diagram 2 — before vs. after, for an over-limit request

```mermaid
flowchart TD
    subgraph BEFORE["Before: 40 images, --limit-mm-data-per-request unset"]
        B1["POST with 40 image URLs"] --> B2["_validate_mm_limits"]
        B2 --> B3{"limit_mm_data_per_request set?"}
        B3 -- "no (the default)" --> B4["return: no cap"]
        B4 --> B5["fetch and decode 40 images"]
        B5 --> B6["fast image processor on base_gpu_id"]
        B6 --> B7["CUDA OOM in the tokenizer process"]
        B7 --> B8["retry_on_cpu_after_gpu_oom:<br/>warn and redo on CPU,<br/>or 500 if unavailable"]
        B8 --> B9["scheduler on the same GPU<br/>sees less free memory than budgeted"]
    end

    subgraph AFTER["After: same request, processor or operator set a cap of 5"]
        A1["POST with 40 image URLs"] --> A2["_validate_mm_limits<br/>-> validate_mm_item_limits"]
        A2 --> A3["resolve_mm_item_limits<br/>server arg > IMAGE_NUM_LIMITATION > unlimited"]
        A3 --> A4["count_valid_data(image_data) = 40"]
        A4 --> A5{"40 > 5?"}
        A5 -- yes --> A6["ValueError: Image count 40 exceeds limit 5 per request."]
        A6 --> A7["400 Bad Request<br/>no fetch, no decode, no GPU allocation"]
    end

    style B7 fill:#f8d7da,stroke:#721c24
    style B9 fill:#f8d7da,stroke:#721c24
    style A7 fill:#d4edda,stroke:#155724
```

Reading it: the two paths diverge at the same line. Before, an unset server
argument short-circuits the gate, so the request is admitted and the cost is
discovered as a CUDA OOM several steps later, inside the tokenizer process, on
the device the scheduler shares. The existing CPU retry turns that into
degraded latency rather than a crash, but it fires after the allocation failed
and does not stop the next such request. After, the gate has a value to compare
against even with the server argument unset, so the request is refused at the
cheapest possible point, with a message that names both the count and the limit.
Note that in both columns the default is still unlimited; the "after" column is
what happens once a processor or an operator sets a cap.

## Behavioural contract

What callers may rely on after this change:

- **Default behaviour is unchanged.** `BaseMultimodalProcessor.IMAGE_NUM_LIMITATION`
  is `None`, no in-tree processor overrides it, and
  `--limit-mm-data-per-request` still defaults to unset. A deployment that does
  not set the flag accepts exactly the requests it accepted before. This is the
  recorded assumption of this branch, and it departs from the issue's suggested
  `IMAGE_NUM_LIMITATION = 5`.
- **Precedence is fixed and total:** an explicit `--limit-mm-data-per-request`
  entry for a modality beats the processor's `IMAGE_NUM_LIMITATION`, which beats
  the base default of unlimited. A limit of `0` is a real limit, not "unset".
- **Rejection is a 400 with a stable message:**
  `"<Modality> count <n> exceeds limit <m> per request."` The rust `api_server`
  produces the same string for the same condition.
- **Rejection happens before any media is fetched.** An over-limit request
  consumes no media bandwidth, no host memory for decoded pixels, and no device
  memory.
- **Counting follows the table above.** In particular one video is one item, not
  one item per frame.
- **A `None` media placeholder no longer counts.** This is the one behaviour
  change visible with the flag set: a batch entry whose `image_data` is `[None]`
  or `[[None]]` is now counted as zero images instead of one. Only a
  configuration of `{"image": 0}` could observe the old behaviour, and only by
  rejecting a request that carried no image.

Intentionally left unchanged:

- **No new server argument.** `--limit-mm-data-per-request` already covers the
  issue's step 3. A second flag such as `--max-images-per-request` would be a
  duplicate surface with undefined interaction.
- **No per-model `IMAGE_NUM_LIMITATION` values.** Setting one for any shipped
  model would reject requests that work today, and the right number per model
  cannot be measured here.
- **`max_image_tokens` is untouched.** It is a separate, orthogonal budget: it
  bounds how many prompt tokens one image expands into *after* preprocessing,
  whereas `IMAGE_NUM_LIMITATION` bounds how many images are preprocessed at all.
  A server may set both; neither implies the other, and they are checked at
  different stages.
- **The rust `api_server` prefetch gate is untouched.** It reads
  `--limit-mm-data-per-request` as passed through
  `srt/rust_server/config.py:237` and does not see a processor's
  `IMAGE_NUM_LIMITATION`. With the default of `None` the two paths agree
  exactly. A future model that sets `IMAGE_NUM_LIMITATION` would be capped on
  the python tokenizer path but not in rust-server mode, where the operator must
  set the flag. This gap is recorded rather than closed, to keep the diff to the
  python path the issue names.
- **`InternVLProcessor.IMAGE_MAX_NUM`** stays a tile count. It is not an image
  count and is not consulted by the gate.

## Testing and verification

### What was run

- `/usr/bin/python3.13 -m compileall -q` on all four changed source files and
  the new test: clean.
- The repo pre-commit suite via `/workshop/tools/run-precommit.sh` on every
  changed file, until clean.
- Every assertion the new unit test makes, replayed against the **real function
  bodies**: a standalone script parses `mm_utils.py` with `ast`, lifts
  `count_valid_data`, `resolve_mm_item_limits` and `validate_mm_item_limits` out
  of it verbatim, and executes them under `python3.13 -I` with only `get_mm` and
  `flatten_nested_list` stubbed and `GenerateReqInput` replaced by a
  `SimpleNamespace` carrying the same three `<modality>_data` attributes. All 33
  assertions pass, covering every row of the counting and precedence tables
  above. This is not a substitute for running the test, because it does not
  exercise the imports, the CI registration or `CustomTestCase`, but it does
  exercise the shipped logic.

### What was not run, and why

**The test suite was not executed.** This sandbox has no GPU, `sglang` is not
installed and cannot be installed here, and the default interpreter is Python
3.9 while the package requires 3.11 or newer. The new unit test is CPU-only and
loads no weights by design, but it imports `sglang.srt.multimodal.mm_utils`,
`sglang.srt.multimodal.processors.base_processor` and
`sglang.srt.managers.io_struct`, so it cannot run until `sglang` is importable.

A reviewer with a working environment should run:

```bash
pytest test/registered/unit/multimodal/test_mm_item_limits.py -v
```

and, for the two existing tests that touch the same surfaces (the call site of
the gate, and the server-argument documentation row):

```bash
pytest test/registered/unit/managers/test_tokenizer_manager_audio_rejection.py \
       test/registered/unit/server_args/test_server_args_docs_coverage.py -v
```

An end-to-end check, which also needs a GPU and a VLM checkpoint:

```bash
python3 -m sglang.launch_server \
  --model-path Qwen/Qwen2.5-VL-7B-Instruct \
  --limit-mm-data-per-request '{"image": 2}' \
  --port 30000
# a request with three images must return 400 with
# "Image count 3 exceeds limit 2 per request."
```

### What the new test covers

`test/registered/unit/multimodal/test_mm_item_limits.py` calls
`validate_mm_item_limits` and `resolve_mm_item_limits` directly with a real
`GenerateReqInput` and two real `BaseMultimodalProcessor` subclasses defined in
the test file, one taking the base default and one overriding
`IMAGE_NUM_LIMITATION = 2`. The subclasses are passed as classes, not
instances: the limit is a class attribute, so `getattr` reads the same value
either way, and the test needs no server, HF processor or weights. Only
`--limit-mm-data-per-request` is mocked, by patching `get_mm` in `mm_utils`;
every assertion is on a real return value or a real raised error. Cases:

| Case | Assertion |
| --- | --- |
| Under the limit, and exactly at it | 1, 4 and 5 images pass a limit of 5 |
| Over the limit | `ValueError` matching `Image count 6 exceeds limit 5 per request.` |
| Limit unset | 64 images pass with both `None` and `{}` |
| Processor override beats the base default | 3 images pass the base processor, fail the capped one |
| Server argument beats the override | capped-at-2 processor accepts 4 under `{"image": 4}`, rejects 2 under `{"image": 1}` |
| `None` placeholders | `None`, `[]`, `[None]`, `[[None]]` all pass `{"image": 0}` |
| Video counts per clip | one clip passes `{"video": 1}`, two clips fail |
| Image cap is image-only | nine audios and nine videos pass a capped processor with no server argument |
| Configured order | the first configured over-limit modality is the one reported |
| `resolve_mm_item_limits` | base default is `None`; an object with no attribute is unlimited; configured modalities keep their order with an inherited image limit appended last; a configured `0` is not read as unset |
| `count_valid_data` | the nine rows of the counting table above |

The call site itself, `_validate_mm_limits` being reached on the multimodal
path, is already asserted by
`test/registered/unit/managers/test_tokenizer_manager_audio_rejection.py::test_audio_not_rejected_when_audio_is_not_declared`.

## Risk, blast radius and rollback

**Blast radius.** The gate runs on every media-bearing request on the python
tokenizer path, for every model and every accelerator. It is pure Python on
metadata: no device code, no new allocation, no change to any kernel, backend or
attention path. Cost is one dict copy and one `getattr` per request, plus a
flatten of the media lists that `contains_mm_input` already walked.

**Residual risks.**

- With no server argument and no processor override, `resolve_mm_item_limits`
  returns `{}`, the validation loop has nothing to iterate, and the request
  proceeds exactly as on `main`. There is no behavioural risk for the default
  configuration; the risk surface is entirely in deployments that already set
  `--limit-mm-data-per-request`.
- For those deployments, the one semantic change is that `None` placeholders no
  longer count. This can only turn a rejection into an acceptance, never the
  reverse, and only for a request that carried no media for that modality.
- No new module-level import edge was added. `tokenizer_manager.py` already
  imported `has_valid_data` from `srt/multimodal/mm_utils.py`; this change adds
  `validate_mm_item_limits` to that same import, so there is no new import cycle
  to reason about. `mm_utils.py` gains no import at all: it already had
  `get_mm` and `flatten_nested_list`, and it reads `IMAGE_NUM_LIMITATION` by
  `getattr` rather than importing the processor class.
- A processor that sets `IMAGE_NUM_LIMITATION` is not capped in rust-server
  mode. No processor sets it, so nothing is affected today, but a future model
  author must know to set the flag as well. See "Behavioural contract".

**Rollback.** Revert the commit. The edits are independent of each other and of
any state: `IMAGE_NUM_LIMITATION` is read in one place, `count_valid_data` and
`resolve_mm_item_limits` are each called in one place, and
`validate_mm_item_limits` has one caller. Restoring the old body of
`_validate_mm_limits` is enough to get `main`'s behaviour back; the new
attribute and the three helpers are then unused and harmless.

## References

- Upstream issue: https://github.com/sgl-project/sglang/issues/8540
- Earlier attempts referenced in the issue thread: #8553, #19606, #21838, #38660
- Multimodal request lifecycle walkthrough linked from the issue:
  https://github.com/zhaochenyang20/Awesome-ML-SYS-Tutorial/blob/main/sglang/code-walk-through/multimodal_request_lifecycle.md
- Files changed:
  - `python/sglang/srt/multimodal/processors/base_processor.py`
  - `python/sglang/srt/multimodal/mm_utils.py`
  - `python/sglang/srt/managers/tokenizer_manager.py`
  - `python/sglang/srt/arg_groups/fields/mm.py`
  - `docs/docs/advanced_features/server_arguments.mdx`
  - `test/registered/unit/multimodal/test_mm_item_limits.py`
- Files read but not changed:
  - `python/sglang/srt/arg_groups/serving_hook.py` (validates the flag's modality keys)
  - `python/sglang/srt/rust_server/config.py`, `rust/sglang-server/src/api_server/core/prefetch.rs` (the rust enforcement of the same flag)
  - `python/sglang/srt/multimodal/processors/internvl.py` (`IMAGE_MAX_NUM` is a tile count)
  - `python/sglang/srt/multimodal/serving_preprocessing.py` (`retry_on_cpu_after_gpu_oom`)
- Repo skills consulted: `.agents/skills/write-sglang-test` for test placement,
  registration and the no-weights rule; `test/registered/unit/README.md`.
