# Varied input formats for the remaining VLM processors

## Summary

Issue #6483 asks for the remaining per-model vision-language processors to accept
every input format the common path already handles. This branch starts with an
audit of all 66 processor entry points under
`python/sglang/srt/multimodal/processors/`, then fixes the four places where a
processor resolves media or detects a preprocessed input itself instead of
delegating to the shared code. Three of those four are models named on the
issue's checklist (Phi-4-multimodal, InternVL, MiniCPM); the fourth, Inkling2,
is the only processor in the tree that fetched client URLs with
`urllib.request.urlopen` and read client paths with `Path(...).read_bytes()`,
outside SGLang's media policy.

| Field | Value |
| --- | --- |
| Issue | `[Feature] Support varied input formats for remaining VLM` |
| Upstream link | https://github.com/sgl-project/sglang/issues/6483 (parent: https://github.com/sgl-project/sglang/issues/5964) |
| Branch | `feat/issue-6483-vlm-input-formats` |
| Type | Fix |
| Affected modules | `srt/multimodal/inkling2/{image_processing,processor}.py`, `srt/multimodal/processors/{internvl,minicpm,phi4mm}.py`, `srt/models/phi4mm.py` |

## Background

### What a multimodal request carries

A request to a vision-language model carries media alongside text. SGLang accepts
three shapes, documented in `docs/docs/advanced_features/vlm_query.mdx`:

1. **Raw content** — the bytes of an image, video or audio clip, named in one of
   several ways: an `http(s)` URL, a `data:` URI, a `file://` URI, a local
   filesystem path, raw `bytes`, a `PIL.Image`, or an `ImageData` wrapper.
2. **Processor output** — the dict a Hugging Face processor returns
   (`pixel_values`, `image_grid_thw`, ...), tagged with
   `format: "processor_output"`. The caller ran the preprocessing.
3. **Precomputed embedding** — the rows the vision tower would have produced,
   tagged with `format: "precomputed_embedding"` and carried in `feature`. The
   caller ran the vision tower too, so the server skips it.

`MultimodalInputFormat` in `python/sglang/srt/multimodal/modality.py` names the
three: `NORMAL`, `PROCESSOR_OUTPUT`, `PRECOMPUTED_EMBEDDING`.

### What a data URI is

A data URI inlines a file into a URL instead of pointing at one. It looks like:

```text
data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAACkAAAAnCAIAAAD...
```

The part before the comma is the media type plus the encoding; the part after is
the file's bytes in base64, an encoding that writes three bytes as four
characters from `A-Za-z0-9+/`. Clients use it so a request is self-contained: no
second fetch, no shared filesystem. It matters here because a data URI is a
`str`, like a URL and like a path, so each processor that inspects strings itself
has to get the discrimination right — and some did not. A bare base64 payload
with no `data:` prefix is also accepted by the common path, and it is the case
most often missed, because base64 of a JPEG begins with `/9j/`, so it starts with
the same `/` as an absolute path.

### Where format handling lives today

One function resolves raw content for every model:
`media_io.get_image_bytes` at `python/sglang/srt/multimodal/media_io.py:1085`,
reached from `media_io.load_image` (`:1042`), which in turn is reached from
`MultimodalProcessorMixin._load_single_item`
(`python/sglang/srt/multimodal/multimodal_processor_mixin.py:331`). A processor
gets there by calling `BaseMultimodalProcessor.load_mm_data`
(`python/sglang/srt/multimodal/processors/base_processor.py:994`) or
`fast_load_mm_data` (`:1074`).

`get_image_bytes` accepts exactly these forms, in this order:

```python
def get_image_bytes(image_file: Union[str, bytes]) -> bytes:
    """Normalize various image inputs into raw bytes."""
    if isinstance(image_file, bytes):
        charge_media_buffer(image_file)
        return image_file
    if image_file.startswith(("http://", "https://")):
        timeout = media_url_timeout(3)
        return download_remote_media(image_file, timeout=timeout)
    if image_file.startswith("file://"):
        return read_local_media_file(unquote(urlparse(image_file).path))
    # Raw base64 JPEG also starts with "/" ("/9j/..."), so only existing paths
    # take the path branch.
    if image_file.startswith("/") and is_local_media_path(image_file):
        return read_local_media_file(image_file)
    if isinstance(image_file, str) and image_file.startswith("data:"):
        _, encoded = image_file.split(",", 1)
        return _decode_bare_base64(encoded)
    if isinstance(image_file, str):
        return _decode_bare_base64(image_file)
    raise NotImplementedError(f"Invalid image: {image_file}")
```

`load_image` adds `PIL.Image` and `ImageData` on top. `load_video` and
`load_audio` cover the same string forms for their modalities.

One function detects the two preprocessed formats:
`MultimodalProcessorMixin._get_preprocessed_input_format`
(`multimodal_processor_mixin.py:408`), wrapped by `_is_preprocessed_input`
(`:430`). It accepts six spellings of the `format` field — for each of the two
formats: the `MultimodalInputFormat` member, its `.name`
(`"PROCESSOR_OUTPUT"`), and the lower-case string (`"processor_output"`).

One function turns all three formats into scheduler items:
`BaseMultimodalProcessor.process_and_combine_mm_data`
(`base_processor.py:1486`). It splits the loaded items into dicts and non-dicts,
sends the non-dicts to the Hugging Face processor, and routes each dict by
`_get_preprocessed_input_format`.

### The two halves of per-model support

Format support is not only a processor concern. A precomputed embedding reaches
the scheduler as a `MultimodalDataItem` whose `format` is
`PRECOMPUTED_EMBEDDING` and whose `feature` holds the caller's rows. The model's
`get_image_feature` / `get_audio_feature` then has to return those rows instead of
running its encoder on them. Models that already do this use one of two idioms:

- an explicit format check, as in `python/sglang/srt/models/minicpmv.py:850`:
  `if items and items[0].format == MultimodalInputFormat.PRECOMPUTED_EMBEDDING:`
- a shape heuristic, as in `python/sglang/srt/models/kimi_vl.py` and
  `qwen2_5_vl.py`: `pixel_values.dim() == 2 and pixel_values.shape[-1] == hidden_size`.

So "this model supports precomputed embeddings" means both the processor routes
the dict and the model returns its rows unchanged.

### The media policy a bespoke loader skips

`media_io` enforces a process-wide policy, configured once by
`configure_media_url_security` (`media_io.py:136`) from the server arguments in
`python/sglang/srt/arg_groups/fields/mm.py`:

| Control | Flag | Default |
| --- | --- | --- |
| Hostname allowlist for client URLs | `--allowed-media-domains` | unset (any public host) |
| Fetching private, loopback, link-local and cloud-metadata addresses | `--allow-private-media-hosts` | off |
| Naming local files at all | `--allow-local-media-files` / `--no-allow-local-media-files` | on |
| Restricting local files to directories | `--allowed-local-media-paths` | unset |
| Per-download size cap | `--media-url-max-file-size-mb` | 64 |
| Per-download deadline | `--media-url-timeout` | unset |

A client-supplied URL is a server-side request forgery (SSRF) vector: an
unauthenticated client picks the address the server connects to, and can aim it
at `169.254.169.254` or at an internal service. A client-supplied path is a local
file disclosure vector: the client picks which file the server reads and embeds
in a prompt. `approved_media_addresses` (`media_io.py:265`) resolves the host and
rejects every non-public address by default; `_open_local_media_file`
(`media_io.py:647`) refuses when local files are off, checks the directory
allowlist against the canonical real path, walks that path with `O_NOFOLLOW` so a
replaced component cannot redirect the read, rejects anything that is not a
regular file, and applies the size cap. None of that applies to a processor that
opens the file itself.

## Root cause / motivation

The issue is a tracking list:

> Currently SGL has supported varied format inputs for some of VLMs. We should
> support all remaining VLM and add tests (Parent issue: #5964)
> - [x] QwenVL, [x] Gemma, [x] KimiVL
> - [ ] Phi4mm, [ ] internvl, [ ] mllama4, [ ] pixtral, [ ] deepseek_vl_v2,
>       [ ] minicpm, [ ] janus_pro

Part of that list is stale. InternVL was done by #19127 and MiniCPM by #19614,
both after the issue was filed. Pixtral, Llama 4, DeepSeek-VL2 and Janus-Pro
reach `process_and_combine_mm_data`, so their processors already route all three
formats. What remains is narrower and more specific than the checklist suggests,
and the audit below pins it down.

The audit found four real defects, all of the same shape: **a processor doing for
itself what one shared function already does for every model.**

1. `InternVLProcessor._has_special_format` (`internvl.py:256` on `main`) and
   `MiniCPMMultimodalProcessor._has_special_format` (`minicpm.py:40` on `main`)
   re-implement `_is_preprocessed_input` and match only two of the six spellings
   the shared detector accepts. A request that sends
   `format=MultimodalInputFormat.PRECOMPUTED_EMBEDDING` — the natural spelling
   from the offline Engine, where the enum is importable — falls through to the
   raw-media branch and the dict reaches dynamic tiling.
2. `Phi4MMMultimodalProcessor` wraps every loaded clip in a
   `(waveform, sample_rate)` tuple, including a preprocessed dict that
   `_load_single_item` deliberately passed through. `process_and_combine_mm_data`
   routes by `isinstance(item, dict)`, so a tuple-wrapped dict is classified as
   raw audio and handed to the Hugging Face processor. The same mistake also
   makes `_inputs_are_preprocessed` (`base_processor.py:1750`) return False,
   which opens a CUDA context for a request that needs no GPU.
3. `Phi4MMForCausalLM.get_image_feature` / `get_audio_feature` have no
   encoder bypass, so even a correctly routed precomputed embedding would be fed
   through the vision encoder or the audio embedding layer.
4. `Inkling2ImageProcessor._load_image_bytes` resolves URLs and paths itself,
   outside the media policy. This is the security finding; see
   "Security findings" below.

## Code walkthrough — before

### `python/sglang/srt/multimodal/inkling2/image_processing.py:37` (on `main`)

```python
def _load_image_bytes(image: bytes | str | os.PathLike | Image.Image) -> bytes:
    if isinstance(image, (bytes, bytearray, memoryview)):
        return bytes(image)
    if isinstance(image, Image.Image):
        buffer = io.BytesIO()
        mode = "RGBA" if image.has_transparency_data else "RGB"
        with image.convert(mode) as pixels:
            pixels.save(buffer, format="PNG")
        return buffer.getvalue()
    if isinstance(image, os.PathLike):
        return Path(image).read_bytes()            # (1) ungated filesystem read
    if not isinstance(image, str):
        raise TypeError("Expected image bytes, a PIL image, a path, or an image URL")
    if image.startswith("data:"):
        header, separator, payload = image.partition(",")
        if not separator or ";base64" not in header:
            raise ValueError("Expected a base64 data URI")
        return base64.b64decode(payload, validate=True)   # (2) no byte budget
    if image.startswith(("http://", "https://")):
        with urlopen(image, timeout=30) as response:      # (3) no SSRF policy
            return response.read()
    if "://" in image and not image.startswith("file://"):
        raise ValueError("Unsupported image URL scheme")
    return Path(image.removeprefix("file://")).read_bytes()  # (4) ungated read
```

Lines (1) and (4) read whatever path the client named. They do not consult
`--allow-local-media-files`, do not check `--allowed-local-media-paths`, do not
walk the path with `O_NOFOLLOW`, do not verify the target is a regular file, and
do not apply the size cap. Line (3) is the only `urllib.request.urlopen` call on
client data anywhere under `python/sglang/srt/multimodal/`; it bypasses the
private-address check, the domain allowlist, the five-redirect cap, the streaming
size cap and `--media-url-timeout`. Line (2) decodes base64 without charging the
request's media byte budget, which `media_io._decode_bare_base64` does through
`charge_base64`.

The fall-through at the end also means a **bare base64 payload is treated as a
filename**: the common path accepts it, Inkling2 tried to open it.

### `python/sglang/srt/multimodal/inkling2/processor.py:33` (on `main`)

```python
def _resolve_image(image):
    if isinstance(image, Mapping):
        image = image["url"]
    elif isinstance(image, ImageData):
        image = image.url
    if isinstance(image, str) and image.startswith(("http://", "https://")):
        return download_remote_media(image, timeout=30)
    return image
```

This one does use the guarded downloader, but with a hard-coded 30-second
timeout, so `--media-url-timeout` has no effect on this model. It also leaves
every non-`http(s)` string for `_load_image_bytes` above to resolve.

### `python/sglang/srt/multimodal/processors/internvl.py:256` (on `main`)

```python
    @staticmethod
    def _has_special_format(image_data, video_data):
        """Check if any input items use processor_output or precomputed_embedding format."""
        for data in list(image_data or []) + list(video_data or []):
            if isinstance(data, dict) and data.get("format") in (
                "processor_output",
                "precomputed_embedding",
            ):
                return True
        return False
```

Compare the shared detector it duplicates, `multimodal_processor_mixin.py:408`:

```python
    @staticmethod
    def _get_preprocessed_input_format(data):
        if not isinstance(data, dict):
            return None
        data_format = data.get("format")
        if isinstance(data_format, MultimodalInputFormat):
            return data_format
        if data_format in (
            MultimodalInputFormat.PROCESSOR_OUTPUT.name,
            "processor_output",
        ):
            return MultimodalInputFormat.PROCESSOR_OUTPUT
        if data_format in (
            MultimodalInputFormat.PRECOMPUTED_EMBEDDING.name,
            "precomputed_embedding",
        ):
            return MultimodalInputFormat.PRECOMPUTED_EMBEDDING
        return None
```

The local copy misses the enum member and the `.name` spelling. The downstream
code that actually builds the item — `process_and_combine_mm_data` — uses the
shared detector, so the two disagree: InternVL sends the request down the raw
branch, and if it ever got past tiling the base class would still treat the dict
as preprocessed.

`minicpm.py:40` carries the same ten lines with `audio_data` in place of
`video_data`, and `minicpm.py:76` narrows further to one spelling:

```python
                if d.get("format") == "processor_output":
```

### `python/sglang/srt/multimodal/processors/phi4mm.py:85` (on `main`)

```python
        if base_output.audios is not None:
            # hugging-face microsoft/Phi-4-multimodal-instruct's processing_phi4mm.py file requires the audio input to be tuple of (audio, sample_rate)
            # ref: https://huggingface.co/microsoft/Phi-4-multimodal-instruct/blob/main/processing_phi4mm.py
            base_output.audios = [
                (audio, self.AUDIO_SAMPLE_RATE) for audio in base_output.audios
            ]
```

`base_output.audios` is a list, so the `is not None` guard is always true and is
not the problem. The problem is that the comprehension wraps every element.
`_load_single_item` returns a preprocessed dict untouched by design
(`multimodal_processor_mixin.py:349`), and `process_and_combine_mm_data`
classifies by `isinstance(item, dict)` (`base_processor.py:1516`), so after the
wrap a preprocessed clip is no longer recognisable.

### `python/sglang/srt/models/phi4mm.py:409` and `:426` (on `main`)

```python
    def get_image_feature(self, items: List[MultimodalDataItem]) -> torch.Tensor:
        dtype = next(self.vision_encoder.parameters()).dtype
        pixel_values = torch.cat([item.feature for item in items], dim=0).type(dtype)
        ...
        image_embeds = self.vision_encoder(pixel_values, image_sizes, image_attention_mask)
```

Both getters run their encoder unconditionally. A `PRECOMPUTED_EMBEDDING` item
carries language-model-space rows in `feature` and no `image_sizes` or
`audio_attention_mask`, so today it fails inside the getter.

## Code walkthrough — after

### `python/sglang/srt/multimodal/inkling2/image_processing.py:37`

```python
def _load_image_bytes(image: bytes | str | os.PathLike | Image.Image) -> bytes:
    """Normalize one image input to the encoded bytes this model preprocesses.

    Only a PIL image is re-encoded here. Every other form -- raw bytes, an
    http(s) URL, a ``file://`` URI, a local path, a ``data:`` URI, bare base64 --
    goes to the shared ``get_image_bytes``, so Inkling2 resolves client media
    under the same policy as every other model: a remote fetch runs through the
    guarded downloader (private-address and domain checks, redirect and size
    caps, ``--media-url-timeout``), a local path honours
    ``--allow-local-media-files`` and ``--allowed-local-media-paths``, and every
    byte is charged to the request's media budget.
    """
    if isinstance(image, (bytearray, memoryview)):
        image = bytes(image)
    elif isinstance(image, Image.Image):
        buffer = io.BytesIO()
        mode = "RGBA" if image.has_transparency_data else "RGB"
        with image.convert(mode) as pixels:
            pixels.save(buffer, format="PNG")
        return buffer.getvalue()
    elif isinstance(image, os.PathLike):
        image = os.fsdecode(image)
    if not isinstance(image, (bytes, str)):
        raise TypeError("Expected image bytes, a PIL image, a path, or an image URL")
    return get_image_bytes(image)
```

Why this shape rather than adding a gate to each branch:

- **One call replaces five branches.** Deleting the branches is what keeps this
  model in step with the policy from now on. A gate added per branch would have
  to be re-added the next time `media_io` grows a control.
- **PIL stays local.** `get_image_bytes` takes `str | bytes`; re-encoding a PIL
  image to PNG is this model's own choice of container (Inkling2 preprocesses
  from encoded bytes, not from a decoded array), so that branch stays.
- **`os.fsdecode`, not `os.fspath`.** `fspath` can return `bytes` for a
  bytes-path, which `get_image_bytes` would then read as image content. `fsdecode`
  always yields a `str`, so a path object follows the path rules.
- **`bytearray`/`memoryview` normalize first**, because `get_image_bytes` checks
  `isinstance(..., bytes)` exactly.

Behaviour this changes beyond the gates: a bare base64 payload now decodes
instead of being opened as a file; a percent-encoded `file://` URI is now
unquoted; a relative path is now rejected (the common path only takes absolute
paths that exist, to keep base64 unambiguous); and `data:` URIs without
`;base64` are now decoded as literal text rather than refused, matching
`get_image_bytes`.

### `python/sglang/srt/multimodal/inkling2/processor.py:33`

```python
def _resolve_image(image):
    """Unwrap the request's media container down to the item the loader takes.

    The URL itself is resolved by ``Inkling2ImageProcessor``, which delegates to
    the shared ``get_image_bytes``; resolving it a second time here would apply a
    hard-coded timeout instead of the operator's ``--media-url-timeout``.
    """
    if isinstance(image, Mapping):
        return image["url"]
    if isinstance(image, ImageData):
        return image.url
    return image
```

The function keeps only the part the shared loader cannot do: unwrapping the
request's `ImageData`/`{"url": ...}` container. The download moves to
`get_image_bytes`, which reads the configured timeout.

### `python/sglang/srt/multimodal/processors/internvl.py:345`

The ten-line `_has_special_format` is deleted; the call site asks the shared
detector directly, the same way `qwen_vl.py:1198` and `cosmos3_edge.py:668`
already do:

```python
        # Handle processor_output and precomputed_embedding formats. The shared
        # detector decides, so every spelling the common path accepts -- the
        # MultimodalInputFormat member and its name as well as the lower-case
        # string the offline Engine examples use -- reaches this branch.
        if isinstance(input_text, list) or any(
            self._is_preprocessed_input(item)
            for item in [*(image_data or []), *(video_data or [])]
        ):
```

Inlining rather than rewriting the helper is deliberate: a per-model helper whose
whole body is `any(self._is_preprocessed_input(...))` is the thing that drifted
in the first place, and `any(...)` at the call site is the idiom the rest of the
tree uses.

### `python/sglang/srt/multimodal/processors/minicpm.py:66` and `:175`

The same deletion, plus the narrow check inside the key-rename block becomes the
shared one:

```python
                if (
                    self._get_preprocessed_input_format(d)
                    is MultimodalInputFormat.PROCESSOR_OUTPUT
                ):
```

This matters for correctness, not only tidiness: that block renames the Hugging
Face processor's `tgt_sizes` to the `tgt_size` the base class maps, and flattens
the nested batch dimension. Skipping it for a request that spelled the format as
the enum would produce an item the model cannot read.

### `python/sglang/srt/multimodal/processors/phi4mm.py:85`

```python
        # hugging-face microsoft/Phi-4-multimodal-instruct's processing_phi4mm.py file requires the audio input to be tuple of (audio, sample_rate)
        # ref: https://huggingface.co/microsoft/Phi-4-multimodal-instruct/blob/main/processing_phi4mm.py
        # A clip supplied as a processor output or a precomputed embedding
        # reaches us as the dict the shared loader passes through untouched, and
        # has to stay one: process_and_combine_mm_data sends dict items to the
        # preprocessed branch and everything else to the HF processor, so a
        # tuple-wrapped dict would arrive at that processor as raw audio.
        base_output.audios = [
            (
                (audio, self.AUDIO_SAMPLE_RATE)
                if not self._is_preprocessed_input(audio)
                else audio
            )
            for audio in base_output.audios or []
        ]
```

The raw-audio case stays the leading branch, so reading the code top to bottom
still shows the common behaviour first. The `or []` replaces the ineffective
`is not None` guard.

### `python/sglang/srt/models/phi4mm.py:536`

```python
def _caller_embeddings(items: List[MultimodalDataItem]) -> Optional[torch.Tensor]:
    """The caller's own embeddings, when the request sent those instead of media.

    ``process_and_combine_mm_data`` marks such an item PRECOMPUTED_EMBEDDING and
    leaves the tensor in ``feature``. Those rows are already in language-model
    space, so the vision or audio encoder must not run on them. Checking the
    first item is enough: ``validate_mm_data`` admits a precomputed item only as
    the sole item of its modality.
    """
    if not items or items[0].format is not MultimodalInputFormat.PRECOMPUTED_EMBEDDING:
        return None
    return torch.cat([item.feature for item in items])
```

Both getters now start with:

```python
        precomputed = _caller_embeddings(items)
        if precomputed is not None:
            return precomputed.type(dtype)
```

Why the explicit format check and not the shape heuristic Qwen-VL and Kimi-VL
use: the heuristic (`dim() == 2 and shape[-1] == hidden_size`) can misfire when a
model's patch dimension happens to equal its hidden size, and Phi-4 has two
modalities with different feature ranks. `items[0].format` is what the processor
actually set. The guard is placed first because it is a guard clause: the branch
is unreachable for raw media, so it cannot change the encoder path.

One helper serves both getters rather than two copies of the check. It is a
module-level utility, placed at the bottom of the file per the contribution
guide's "core data structures at the top, utilities at the bottom".

## Flowcharts

### A media item from request body to vision tower

```mermaid
flowchart TD
    REQ["HTTP request body<br/>image_url / image_data"] --> VAL["validate_mm_data<br/>multimodal_processor_mixin.py:505<br/>at most one preprocessed item per modality"]
    VAL --> LMD["load_mm_data / fast_load_mm_data<br/>base_processor.py:994 / :1074"]
    LMD --> LSI["_load_single_item<br/>multimodal_processor_mixin.py:331"]
    LSI --> DET{"_is_preprocessed_input<br/>mixin:430<br/>dict with a format field?"}

    DET -- "yes: PROCESSOR_OUTPUT<br/>or PRECOMPUTED_EMBEDDING" --> PASS["pass the dict through untouched"]
    DET -- "no: NORMAL" --> MOD{"modality"}

    MOD -- image --> LI["load_image  media_io.py:1042<br/>PIL.Image, ImageData"]
    MOD -- video --> LV["load_video  media_io.py:1152"]
    MOD -- audio --> LA["load_audio  media_io.py:743"]

    LI --> GIB["get_image_bytes  media_io.py:1085"]
    GIB --> F1["bytes -> charge_media_buffer"]
    GIB --> F2["http(s):// -> download_remote_media<br/>host, redirect, size and time policy"]
    GIB --> F3["file:// -> read_local_media_file<br/>local-file policy"]
    GIB --> F4["absolute existing path -> read_local_media_file"]
    GIB --> F5["data: URI -> _decode_bare_base64"]
    GIB --> F6["bare base64 -> _decode_bare_base64"]
    F1 --> DEC["_load_image: GPU JPEG or PIL decode, EXIF orientation"]
    F2 --> DEC
    F3 --> DEC
    F4 --> DEC
    F5 --> DEC
    F6 --> DEC

    DEC --> COMB["process_and_combine_mm_data<br/>base_processor.py:1486"]
    LV --> COMB
    LA --> COMB
    PASS --> COMB

    COMB --> SPLIT{"isinstance(item, dict)"}
    SPLIT -- no --> HF["Hugging Face processor<br/>-> MultimodalDataItem(format=NORMAL)"]
    SPLIT -- "yes, PROCESSOR_OUTPUT" --> CPO["collect_mm_items_from_processor_output<br/>-> item(format=PROCESSOR_OUTPUT)"]
    SPLIT -- "yes, PRECOMPUTED_EMBEDDING" --> CPE["item(format=PRECOMPUTED_EMBEDDING, feature=caller rows)"]

    HF --> SCHED["scheduler: get_embedding_and_mask<br/>mm_schedule.py:1288"]
    CPO --> SCHED
    CPE --> SCHED
    SCHED --> TOWER{"model get_*_feature<br/>bypasses on PRECOMPUTED_EMBEDDING?"}
    TOWER -- yes --> OUT["caller rows used as-is"]
    TOWER -- no --> VIT["vision or audio encoder runs"]
    VIT --> OUT
```

Reading it: every raw form is recognised in exactly one place,
`get_image_bytes`, and the policy checks hang off two of its branches — the
remote fetch and the two local-file reads. The preprocessed formats are
recognised in exactly one other place, `_is_preprocessed_input`, which
`_load_single_item` consults so the dict survives loading, and which
`process_and_combine_mm_data` consults again to build the item. The last
decision, at the bottom, is the model's: a precomputed embedding only skips the
encoder if `get_image_feature` or `get_audio_feature` returns it unchanged. A
processor that resolves strings itself replaces the whole middle of this diagram
with its own code, and loses whichever branches it did not reproduce.

### Before and after, for Inkling2's image loader

```mermaid
flowchart LR
    subgraph BEFORE["before: inkling2/image_processing.py:37 resolves media itself"]
        direction TB
        B0["client image string"] --> B1{"starts with data:?"}
        B1 -- yes --> B2["base64.b64decode<br/>no byte budget"]
        B1 -- no --> B3{"starts with http(s)?"}
        B3 -- yes --> B4["urlopen(image, timeout=30)<br/>no host check, no caps"]
        B3 -- no --> B5{"other scheme?"}
        B5 -- yes --> B6["ValueError"]
        B5 -- no --> B7["Path(...).read_bytes()<br/>no local-file policy, no size cap"]
        B7 -. "bare base64 lands here" .-> B8["OSError: file name too long"]
    end

    subgraph AFTER["after: one call to the shared loader"]
        direction TB
        A0["client image string"] --> A1["get_image_bytes<br/>media_io.py:1085"]
        A1 --> A2["http(s): download_remote_media<br/>+ host, redirect, size, timeout policy"]
        A1 --> A3["file:// and absolute paths:<br/>read_local_media_file + local-file policy"]
        A1 --> A4["data: URI and bare base64:<br/>_decode_bare_base64 + byte budget"]
    end

    BEFORE ==>|"delete 5 branches, delegate"| AFTER
```

Reading it: the left side is five string tests, three of which reach the
filesystem or the network with no policy in between, and one dead end where a
bare base64 payload is opened as a filename. The right side is one call. The PIL
branch, not shown, is unchanged on both sides — it is the only part of this
function that is genuinely model-specific, because Inkling2 preprocesses from
encoded bytes and has to choose a container for an already-decoded image.

## Per-processor classification

All 66 entry points (classes with a `models` attribute) under
`python/sglang/srt/multimodal/processors/`, plus the Inkling2 processor module.

**Raw formats** — where the URL / path / base64 / bytes / PIL discrimination happens:

- `shared` — through `load_mm_data` → `_load_single_item` → `media_io`.
- `direct` — calls a `media_io` function itself, so the same policy applies but
  the base class does not see the item.
- `own` — resolves the string in model code.

**Preprocessed formats** — how `processor_output` and `precomputed_embedding` are handled:

- `base` — `process_and_combine_mm_data` routes the dict.
- `base + guard` — the same, plus an explicit `_is_preprocessed_input` or
  `_all_mm_data_is_preprocessed` check in the processor.
- `own assembly` — the processor builds `MultimodalDataItem`s itself, so a
  preprocessed dict reaches model preprocessing instead.
- `rejected` — the processor or loader raises a client error.

| Processor file | Raw formats | Preprocessed formats | Notes |
| --- | --- | --- | --- |
| `bailing_mm.py` | own | base | Security finding 2: the raw URL goes to the checkpoint's `process_vision_info` |
| `clip.py` | shared | base | |
| `cohere2_vision.py` | shared | base | |
| `cosmos3_edge.py` | shared | base + guard | Refuses mixing raw and preprocessed in one request |
| `deepseek_ocr.py` | shared | base | |
| `deepseek_v41.py` | shared | own assembly | Follow-up: patchifies `base.images` per placeholder |
| `deepseek_vl_v2.py` | shared | base | Follow-up: model has no encoder bypass (`models/deepseek_vl2.py:274`) |
| `diffusion_gemma.py` | shared | base | |
| `dots_note_omni.py` | shared | own assembly | Follow-up |
| `dots_vlm.py` | shared | base | |
| `embedding_gemma2.py` | shared | base | Audio override falls back to `media_io.load_audio` |
| `ernie45_vl.py` | shared | base | Resize guarded by `isinstance(..., Image.Image)` |
| `gemma3.py` | shared | base | Done by #6136; model short-circuits on shape |
| `gemma3n.py` | shared | base | |
| `gemma4.py` | shared | base | |
| `gemma4_unified.py` | shared | base | Inherits `Gemma4SGLangProcessor` |
| `glm4v.py` | shared | base | |
| `glm_image.py` | shared | base | |
| `glmasr.py` | shared | base | |
| `hy_v4_vl.py` | shared | base + guard | Rejects precomputed embeddings by design |
| `inkling.py` | own | own assembly | Follow-up: gated loaders, but `data:` skips the byte budget and bare base64 is unsupported |
| `inkling2.py` | **shared (this branch)** | own assembly | Security finding 1, fixed |
| `interns1pro.py` | shared | base | Inherits `QwenVLImageProcessor` |
| `internvl.py` | shared | **base + guard (fixed)** | Was: private detector matching 2 of 6 spellings |
| `janus_pro.py` | shared | base | Follow-up: model has no encoder bypass (`models/deepseek_janus_pro.py:1751`) |
| `kimi_k25.py` | shared | base | |
| `kimi_k3.py` | shared | base + guard | |
| `kimi_vl.py` | shared | base | Done by #6599; model short-circuits on shape |
| `lfm2_vl.py` | shared | base | |
| `lfm3_audio.py` | shared | own assembly | Follow-up: `_expand_audio` over `base.audios` |
| `lfm3_omni.py` | shared | base | |
| `lfm3_vl.py` | shared | base | |
| `lightonocr.py` | shared | base | Delegates to `PixtralProcessor`, then remaps offsets |
| `llava.py` | direct | own assembly | Follow-up: uses `get_image_bytes`/`load_image`, own CPU pool |
| `locate_anything.py` | shared | base | |
| `midashenglm.py` | shared | base | |
| `mimo_v2.py` | shared | own assembly | Follow-up; `MiMoProcessor.fetch_image` duplicates the loader but is unreachable in serving |
| `mimo_v2_asr.py` | shared | own assembly | Follow-up |
| `minicpm.py` | shared | **base + guard (fixed)** | Was: private detector; key rename also matched one spelling |
| `minicpmv4_6.py` | shared | own assembly | Follow-up |
| `minicpmv4_7.py` | shared | own assembly | Inherits `MiniCPMV4_6MultimodalProcessor` |
| `minimax_m3_vl.py` | shared | base | Resize guarded; "precomputed inputs keep their own processing" |
| `mlama.py` | shared | base | |
| `mllama4.py` | shared | base | Follow-up: model has no encoder bypass (`models/mllama4.py:556`) |
| `moss_vl.py` | shared, direct for video | own assembly | Justified: the HF video processor needs a filesystem path, so video is written to a temp file through the gated loaders |
| `muse_glimmer.py` | shared | base | |
| `muse_spark_omni.py` | shared | own assembly + guard | Follow-up |
| `nano_nemotron_vl.py` | shared | own assembly + guard | Follow-up |
| `nemotron35_reranker.py` | shared | base | Inherits `PixtralProcessor` |
| `nemotron_parse.py` | shared | own assembly | Follow-up |
| `nemotron_shortcut.py` | shared | base | Inherits `PixtralProcessor` |
| `nvila.py` | shared | base | |
| `paddleocr_vlm.py` | shared | base | Inherits `QwenVLImageProcessor` |
| `phi4mm.py` | shared | **base (fixed)** | Was: tuple-wrapped every clip, hiding preprocessed audio |
| `pixtral.py` | shared | base + guard | Follow-up: model has no encoder bypass (`models/pixtral.py:246`) |
| `points_v15_chat.py` | shared | base | Inherits `QwenVLImageProcessor` |
| `qwen3_asr.py` | shared | base | |
| `qwen_audio.py` | shared | base | |
| `qwen_vl.py` | shared | base + guard | Reference implementation from #6136 |
| `sarashina2_vision.py` | shared | base | |
| `step3_vl.py` | shared | base | |
| `transformers_auto.py` | shared, direct | base | `_load_images` calls `media_io.load_image` |
| `unlimited_ocr.py` | shared | base | |
| `unlimited_ocr_v2.py` | shared | base | |
| `voxtral.py` | shared | base | |
| `whisper.py` | direct | rejected | `load_audio` raises `ValueError` on a dict, which is a clean 400 |

Helper modules in the same directory, for completeness: `base_processor.py`,
`executor.py`, `hash_executor.py`, `processor_config.py`,
`gemma4_validation.py`, `kimi_common.py` (a `_load_single_item` override that
delegates to `super()`), `mimo_audio.py` (an audio pipeline shared by `mimo_v2`
and `mimo_v2_asr`; it re-implements `load_audio`'s string dispatch but uses the
gated `download_remote_media` and `local_media_decoder_source`), and
`minimax_m31_media.py` (Hugging Face-style image and video processors, not an
entry point).

## Security findings

### 1. Inkling2 read client paths and fetched client URLs outside the policy (fixed)

`python/sglang/srt/multimodal/inkling2/image_processing.py:37` on `main` reached
the filesystem with `Path(image.removeprefix("file://")).read_bytes()` and
`Path(image).read_bytes()`, and the network with `urlopen(image, timeout=30)`.
It is reachable from a request:
`Inkling2MultimodalProcessor.assemble` → `image_processor.preprocess(...)` →
`_encode` → `_load_image_bytes`, with `_resolve_image` only intercepting
`http(s)`.

Stated precisely, because the severity depends on configuration:

- With default settings, `--allow-local-media-files` is on and
  `--allowed-local-media-paths` is unset, so the common path *also* reads an
  absolute path the client names. On a default server, Inkling2 was no more
  permissive than any other model for that case.
- The difference appears as soon as an operator hardens. Under
  `--no-allow-local-media-files` or `--allowed-local-media-paths /srv/media`, the
  common path refuses and Inkling2 still read the file. The same is true of the
  size cap (`--media-url-max-file-size-mb`), the regular-file check (a FIFO or a
  device node), and the `O_NOFOLLOW` canonical-path walk that stops a symlink
  swapped in under an allowlisted directory.
- The `urlopen` branch had no equivalent at all: no private-address check, so
  `http://169.254.169.254/...` and any internal service were reachable; no domain
  allowlist; no redirect cap; no streaming size cap; and a hard-coded timeout.
  In the current code path `_resolve_image` happened to intercept `http(s)`
  strings before they reached it, so the SSRF was latent rather than live — but
  `build_encoder_inputs` (`inkling2/processor.py:47`) calls `preprocess` without
  `_resolve_image`, and any future caller would have hit it.

The fix routes all of it through `get_image_bytes`. The branch does **not** widen
what the common path accepts; it narrows Inkling2 to what the common path already
allows. In particular it does not add a local-path format anywhere, and it
inherits the refusal when the operator turns local files off.

### 2. Ling-3.0-flash-VL hands the raw client URL to checkpoint code (reported, not fixed)

`python/sglang/srt/multimodal/processors/bailing_mm.py:215`:

```python
        images, videos, audios = self._processor.process_vision_info(
            conversations=[{"content": contents}]
        )
```

`contents` is built at `bailing_mm.py:200-214` from `self._request_url(item)`,
which returns the client's URL string verbatim. `process_vision_info` is not in
this repository — it comes from the checkpoint's remote processing code — so
whatever it does to fetch those URLs is outside SGLang's media policy entirely:
no private-address check, no domain allowlist, no redirect or size caps, no
`--allow-local-media-files` gate, and no media byte budget. The common
`qwen-vl-utils` implementation of that helper uses `requests.get(url)` for
`http(s)` and `Image.open(path)` for everything else, which would make this a live
SSRF and local-file-read path on a server that hardened the flags.

Not fixed here because the fix depends on what `process_vision_info` accepts in
place of a URL, and that cannot be determined from this repository. The shape a
fix should take: resolve each item through `load_mm_data` first and pass the
decoded images and videos to the processor, as `transformers_auto.py:95` does,
or — if the helper must do its own frame sampling — pre-resolve each URL to a
`data:` URI through `get_image_bytes` so the policy runs before the checkpoint
code sees anything.

### 3. Base64 decoded without the request byte budget (reported, not fixed)

`media_io._decode_bare_base64` charges the decoded size against the request's
`media_budget` (`media_budget.py:78`, cap `MAX_REQUEST_BYTES`). Four processors
decode base64 themselves and charge nothing, so a request with several large data
URIs can exceed the aggregate allowance:

- `inkling.py:88` — `base64.b64decode(payload)`, also without `validate=True`
- `mimo_v2.py:490` and `mimo_v2.py:1445` — `base64.b64decode(...)`
- `mimo_audio.py:188` — `pybase64.b64decode(..., validate=True)`
- `moss_vl.py:458` — `pybase64.b64decode(encoded, validate=True)`

Each of these is a memory-pressure concern rather than a disclosure one, and each
sits in a model-specific pipeline whose numerics this branch is not equipped to
re-verify. Listed so the next person does not have to find them again.

### What was checked and found clean

No processor opens a client-named path with a bare `open()` or `Path.read_bytes`
any more. Every remaining filesystem read of client data goes through
`read_local_media_file`, `local_media_decoder_source` or `check_local_media_file`,
and every remaining remote fetch through `download_remote_media`. After this
branch, `grep -rn "urlopen" python/sglang/srt/multimodal/` matches only a
comment inside `media_io.py:321`.

## Behavioural contract

What callers may rely on after this change:

- InternVL and MiniCPM accept all six spellings of the `format` field, the same
  set the offline Engine's own `MultimodalInputFormat` enum produces. The
  lower-case strings the documentation uses behave exactly as before.
- Phi-4-multimodal accepts an audio clip as a `processor_output` dict. It is
  handed to `collect_mm_items_from_processor_output` instead of to the Hugging
  Face processor, and a request made entirely of preprocessed media no longer
  selects a GPU during preprocessing.
- Phi-4-multimodal accepts a `precomputed_embedding` for image or audio: the
  caller's rows are returned from `get_image_feature` / `get_audio_feature`
  without the encoder running.
- Inkling2 accepts bare base64 (no `data:` prefix) and percent-encoded `file://`
  URIs, and refuses a local path whenever the common path refuses it.

What callers may **not** rely on:

- Inkling2 no longer accepts a **relative** local path. The common path takes a
  local path only when it is absolute and exists, because a bare base64 JPEG also
  begins with `/`. Absolute paths are unaffected.
- Inkling2 no longer raises `ValueError("Unsupported image URL scheme")` for a
  string such as `ftp://host/chart.png`; it raises the shared loader's
  "not valid base64" error instead. Both are client errors.
- `format` spellings outside the six the shared detector accepts remain
  unrecognised; this branch did not add any.

Intentionally left unchanged:

- The set of formats the shared loader accepts. Widening the common path affects
  every model at once, and the audit found no gap there.
- `hy_v4_vl.py`, which deliberately rejects precomputed embeddings, and
  `cosmos3_edge.py`, which deliberately rejects mixing raw and preprocessed media.
- `moss_vl.py`'s video handling. Its Hugging Face video processor requires a
  filesystem path, so the processor writes the bytes the gated loaders returned
  to a temp file. The policy still runs; only the container differs.
- `whisper.py`, which rejects preprocessed audio with a clean `ValueError`.
- The 14 processors marked `own assembly` above and the four models missing an
  encoder bypass. They are listed as follow-up with file and line references
  rather than changed here, because each needs the model's own preprocessing
  re-validated and none is a shared-loader bypass.

## Testing and verification

### What was run

```bash
/workshop/tools/run-precommit.sh /workshop/work/6483 <each changed file>
```

Every hook passed: `isort`, `ruff`, `ruff-format`, `codespell`, `check-ast`,
`validate registered test CI registries`, `reject new constructor bypasses
(X.__new__) in tests`, `reject CI-registered tests inside the sglang package`,
`reject importing a name through a module that only re-imports it`, and the rest.

```bash
/usr/bin/python3.13 -m compileall -q <each changed .py>
```

The audit itself was run with `ast`-level scripts over all 68 files in
`python/sglang/srt/multimodal/processors/`, cross-checked by reading each
`process_mm_data_async` body. The classification table above is the result.

### What was not run, and why

The sandbox has no GPU, `sglang` is not installed, and the default interpreter is
Python 3.9 while the package needs 3.11 or newer. **No test in this branch has
been executed, and no server was launched.** The two new test files were
syntax-checked and statically reviewed against the code they drive, nothing more.

A reviewer with a CPU machine and the package installed should run:

```bash
pytest test/registered/unit/multimodal/test_inkling2_media_policy.py -v
pytest test/registered/unit/multimodal/processors/test_preprocessed_input_formats.py -v
```

Neither test touches the network: the only image is built in memory with PIL, and
the URL cases assert the *refusal* that the guarded downloader raises before it
opens a socket.

A reviewer with GPUs should additionally confirm the Phi-4-multimodal changes
end to end, since `models/phi4mm.py` cannot be exercised here:

```bash
python3 -m sglang.launch_server --model-path microsoft/Phi-4-multimodal-instruct \
    --trust-remote-code --port 30000
# then, for each of raw audio, processor_output audio and precomputed_embedding
# audio, and the same three for images, per the recipes in
# docs/docs/advanced_features/vlm_query.mdx
```

### What the new tests cover

`test/registered/unit/multimodal/test_inkling2_media_policy.py`:

- every accepted form of one in-memory PNG — `bytes`, `bytearray`, `memoryview`,
  `data:` URI, bare base64, absolute path, `file://` URI, `pathlib.Path` —
  resolves to the identical bytes, and `Inkling2ImageProcessor.preprocess`
  produces identical patches, grid and token counts for all of them plus a `PIL.Image`;
- a local file is refused under `--no-allow-local-media-files`, refused when
  outside `--allowed-local-media-paths`, and read when inside it;
- `http://169.254.169.254/...` and `http://127.0.0.1:9/...` are refused with
  `ValueError`, which the old `urlopen` call could not have produced (it would
  have attempted the connection and raised `URLError`, an `OSError`);
- a URL outside `--allowed-media-domains` is refused.

`test/registered/unit/multimodal/processors/test_preprocessed_input_formats.py`:

- the shared detector recognises all six spellings and none of five raw forms;
- InternVL and MiniCPM route all six spellings to their preprocessed branch and
  all five raw forms to their raw branch;
- Phi-4-multimodal turns a `precomputed_embedding` audio dict into one
  `MultimodalDataItem` with `modality=AUDIO`,
  `format=PRECOMPUTED_EMBEDDING`, the caller's offsets and the caller's tensor,
  running the real `load_mm_data` and the real
  `process_and_combine_mm_data`;
- Phi-4-multimodal pairs a raw waveform with its sample rate and leaves a
  preprocessed dict a dict.

The test doubles are subclasses with their own `__init__`, not
`Class.__new__(Class)`, because `scripts/lint/check_test_constructor_bypass.py`
rejects new constructor bypasses in tests.

## Risk, blast radius and rollback

Affected models: Inkling2 (image loading), InternVL, MiniCPM-V/O,
Phi-4-multimodal. No other model's code path is touched. No kernel, backend,
hardware path or server argument changes, so the change behaves identically on
NVIDIA, AMD, NPU and CPU.

Risks, honestly stated:

- **Inkling2 relative paths.** If a deployment feeds Inkling2 relative local
  paths, those now fail. The audit found no in-tree caller that does; the one
  in-tree test (`test/registered/unit/models/test_inkling2.py:533`) uses a
  `data:` URI. A deployment that needs relative paths should pass absolute ones
  or `file://` URIs.
- **Inkling2 image bytes are now charged to the media budget.** A request that
  previously squeaked past `MAX_REQUEST_BYTES` by sending Inkling2 images may now
  be refused. That is the intended behaviour of the budget.
- **`models/phi4mm.py` is unverified.** The new branch is unreachable for raw
  media (it is guarded on `items[0].format`), and the path it replaces fails
  today, so it cannot regress a working case. It has not been run on a GPU.
- **The new tests have never executed.** A typo in a stub would show up as a red
  CI job, not as a wrong result in production.

Rollback: revert the commit. The five source edits are independent of one
another — reverting `models/phi4mm.py` alone leaves the processor fix in place
(the request then reaches the encoder as it does on `main`), and reverting the
Inkling2 change restores the previous loader without touching the other
processors.

## References

- Upstream issue: https://github.com/sgl-project/sglang/issues/6483
- Parent issue: https://github.com/sgl-project/sglang/issues/5964
- Refactor the issue points at: https://github.com/sgl-project/sglang/pull/6659
- Reference implementations: https://github.com/sgl-project/sglang/pull/6136
  (Qwen-VL, Gemma3), https://github.com/sgl-project/sglang/pull/6599 (Kimi-VL)
- Already landed for two checklist entries: #19127 (InternVL), #19614 (MiniCPM)
- Shared loader: `python/sglang/srt/multimodal/media_io.py`
- Shared detector and item loading:
  `python/sglang/srt/multimodal/multimodal_processor_mixin.py`
- Shared format routing:
  `python/sglang/srt/multimodal/processors/base_processor.py`
- Byte budget: `python/sglang/srt/multimodal/media_budget.py`
- Media security flags: `python/sglang/srt/arg_groups/fields/mm.py`
- Format documentation: `docs/docs/advanced_features/vlm_query.mdx`
- Test conventions: `test/registered/unit/README.md`
- Repo skills consulted: `.agents/skills/write-sglang-test`,
  `.agents/skills/code-cleanup`
