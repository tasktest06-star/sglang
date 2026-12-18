"""Per-model processors detect preprocessed media with the shared detector.

A request may send media as raw content (URL, data URI, local path, bytes, PIL
image), as a Hugging Face processor output, or as a precomputed embedding. The
last two arrive as a dict carrying a ``format`` field, and
``MultimodalProcessorMixin._get_preprocessed_input_format`` is the one place that
reads it: it accepts the ``MultimodalInputFormat`` member, its name, and the
lower-case string the offline Engine examples use.

InternVL and MiniCPM used to re-implement that check and matched only the
lower-case strings, so the other spellings fell through to the raw-media branch
and the dict reached dynamic tiling. Phi-4-multimodal wrapped every loaded clip
in a ``(waveform, sample_rate)`` tuple, which hid a preprocessed audio dict from
``process_and_combine_mm_data``.

No server, no model weights, no network.
"""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

import asyncio
import unittest
from types import SimpleNamespace

import numpy as np
import torch
from PIL import Image

from sglang.srt.managers.req_types import MultimodalProcessorOutput
from sglang.srt.multimodal.modality import Modality, MultimodalInputFormat
from sglang.srt.multimodal.processors.base_processor import (
    BaseMultiModalProcessorOutput,
    MultimodalSpecialTokens,
)
from sglang.srt.multimodal.processors.internvl import InternVLProcessor
from sglang.srt.multimodal.processors.minicpm import MiniCPMMultimodalProcessor
from sglang.srt.multimodal.processors.phi4mm import Phi4MMMultimodalProcessor
from sglang.srt.multimodal.transport.feature_transport import (
    MultimodalFeatureTransport,
)
from sglang.test.test_utils import CustomTestCase

# Every spelling of the two preprocessed formats that the shared detector takes.
PREPROCESSED_FORMATS = (
    "processor_output",
    "PROCESSOR_OUTPUT",
    MultimodalInputFormat.PROCESSOR_OUTPUT,
    "precomputed_embedding",
    "PRECOMPUTED_EMBEDDING",
    MultimodalInputFormat.PRECOMPUTED_EMBEDDING,
)

# Raw content keeps going to the model's own preprocessing.
RAW_MEDIA = (
    "https://images.example.com/chart.png",
    "data:image/png;base64,aGVsbG8=",
    b"\x89PNG\r\n\x1a\n",
    Image.new("RGB", (8, 8), "red"),
    {"url": "https://images.example.com/chart.png"},
)

PREPROCESSED_BRANCH = MultimodalProcessorOutput(
    input_ids=[1], mm_items=[], im_token_id=11
)
RAW_BRANCH = MultimodalProcessorOutput(input_ids=[2], mm_items=[], im_token_id=22)


class TestSharedFormatDetector(CustomTestCase):
    """The contract the per-model processors below rely on."""

    def test_every_spelling_is_recognised(self):
        for value in PREPROCESSED_FORMATS:
            with self.subTest(format=value):
                self.assertTrue(
                    InternVLProcessor._is_preprocessed_input({"format": value})
                )

    def test_raw_media_is_not_recognised(self):
        for media in RAW_MEDIA:
            with self.subTest(media=type(media).__name__):
                self.assertFalse(InternVLProcessor._is_preprocessed_input(media))


class _StubInternVL(InternVLProcessor):
    """InternVL carrying only the state its entry point reads.

    The real constructor loads an HF processor and builds worker pools, none of
    which the branch decision touches, so this subclass sets the one attribute
    that decision reads and replaces both destinations with a distinguishable
    result. The raw branch runs dynamic tiling on the item, so a preprocessed
    dict sent there fails inside preprocessing rather than at the entry point --
    which branch runs is the behaviour under test.
    """

    def __init__(self):
        self.llm_arch = "Qwen2ForCausalLM"

    async def _process_special_format(self, **kwargs):
        return PREPROCESSED_BRANCH

    async def process_qwen_mm_data_async(self, **kwargs):
        return RAW_BRANCH


class TestInternVLFormatRouting(CustomTestCase):
    def _route(self, media):
        return asyncio.run(
            _StubInternVL().process_mm_data_async(
                image_data=[media],
                input_text="Describe <image>",
                request_obj=SimpleNamespace(video_data=None),
            )
        )

    def test_every_spelling_takes_the_preprocessed_branch(self):
        for value in PREPROCESSED_FORMATS:
            with self.subTest(format=value):
                output = self._route({"format": value})
                self.assertEqual(output.im_token_id, PREPROCESSED_BRANCH.im_token_id)

    def test_raw_media_takes_the_tiling_branch(self):
        for media in RAW_MEDIA:
            with self.subTest(media=type(media).__name__):
                output = self._route(media)
                self.assertEqual(output.im_token_id, RAW_BRANCH.im_token_id)


class _StubMiniCPM(MiniCPMMultimodalProcessor):
    """MiniCPM carrying only the state its entry point reads.

    Its raw branch continues inline instead of calling a second entry point, so
    it is pinned at the loader call that branch starts with: ``load_mm_data``
    returning None makes the branch return None, which tells it apart from the
    preprocessed branch's output.
    """

    def __init__(self):
        self.mm_tokens = MultimodalSpecialTokens(image_token="(<image>./</image>)")

    async def _process_special_format(self, **kwargs):
        return PREPROCESSED_BRANCH

    async def load_mm_data(self, **kwargs):
        return None


class TestMiniCPMFormatRouting(CustomTestCase):
    def _route(self, media):
        return asyncio.run(
            _StubMiniCPM().process_mm_data_async(
                image_data=[media],
                audio_data=None,
                input_text="Describe (<image>./</image>)",
                request_obj=SimpleNamespace(video_data=None),
            )
        )

    def test_every_spelling_takes_the_preprocessed_branch(self):
        for value in PREPROCESSED_FORMATS:
            with self.subTest(format=value):
                output = self._route({"format": value})
                self.assertEqual(output.im_token_id, PREPROCESSED_BRANCH.im_token_id)

    def test_raw_media_takes_the_hf_processor_branch(self):
        for media in RAW_MEDIA:
            with self.subTest(media=type(media).__name__):
                self.assertIsNone(self._route(media))


class _StubPhi4MM(Phi4MMMultimodalProcessor):
    """Phi-4-multimodal carrying only the state a preprocessed request reads.

    A fully preprocessed request never calls an HF processor and never selects a
    GPU, so this subclass sets the attributes the real path reads and resolves
    the processor to nothing, instead of loading a checkpoint's processor.
    """

    def __init__(self):
        self.AUDIO_SAMPLE_RATE = 16000
        self.mm_tokens = MultimodalSpecialTokens(
            image_token="<|endoftext10|>",
            image_token_id=200010,
            audio_token="<|endoftext11|>",
            audio_token_id=200011,
        )
        self.mm_processor_executor = None
        self.processor_fingerprint = "sha256:" + "12" * 32
        self._feature_transport = MultimodalFeatureTransport(
            "cpu", base_gpu_id=0, skip_mm_pool=True
        )

    def _resolve_processor(self, processor=None):
        return None, None


class _CapturingPhi4MM(_StubPhi4MM):
    """Records the audio list this processor hands to preprocessing.

    ``load_mm_data`` is the loader boundary and ``process_and_combine_mm_data``
    the consumer; the list built between them is what this processor contributes
    and what the fix changes.
    """

    def __init__(self, loaded):
        super().__init__()
        self.loaded = loaded
        self.seen = None

    async def load_mm_data(self, **kwargs):
        return BaseMultiModalProcessorOutput(
            input_text="", input_ids=[1], audios=list(self.loaded)
        )

    async def process_and_combine_mm_data_async(self, base_output, mm_tokens, **kwargs):
        self.seen = base_output.audios
        return [], torch.tensor([1]), {}


class TestPhi4MMPreprocessedAudio(CustomTestCase):
    """A preprocessed audio clip survives Phi-4's (waveform, rate) pairing."""

    def test_precomputed_embedding_reaches_the_scheduler_unchanged(self):
        feature = torch.arange(8, dtype=torch.float32).reshape(2, 4)
        payload = {
            "format": "precomputed_embedding",
            "feature": feature,
            "offsets": [(1, 2)],
        }
        output = asyncio.run(
            _StubPhi4MM().process_mm_data_async(
                image_data=None,
                audio_data=[payload],
                # A pre-tokenized prompt: the caller already expanded the two
                # audio placeholders that the two embedding rows fill.
                input_text=[7, 200011, 200011, 8],
                request_obj=None,
            )
        )

        self.assertEqual(output.input_ids, [7, 200011, 200011, 8])
        self.assertEqual(output.audio_token_id, 200011)
        self.assertEqual(len(output.mm_items), 1)
        item = output.mm_items[0]
        self.assertIs(item.modality, Modality.AUDIO)
        self.assertIs(item.format, MultimodalInputFormat.PRECOMPUTED_EMBEDDING)
        self.assertEqual(item.offsets, [(1, 2)])
        self.assertTrue(torch.equal(item.feature, feature))

    def _audios_handed_to_preprocessing(self, clip):
        processor = _CapturingPhi4MM([clip])
        asyncio.run(
            processor.process_mm_data_async(
                image_data=None, audio_data=[clip], input_text=[1], request_obj=None
            )
        )
        return processor.seen

    def test_a_raw_clip_is_paired_with_the_sample_rate(self):
        waveform = np.zeros(16, dtype=np.float32)
        (paired,) = self._audios_handed_to_preprocessing(waveform)
        self.assertIsInstance(paired, tuple)
        self.assertIs(paired[0], waveform)
        self.assertEqual(paired[1], 16000)

    def test_a_preprocessed_clip_is_passed_through_as_a_dict(self):
        for value in PREPROCESSED_FORMATS:
            with self.subTest(format=value):
                clip = {"format": value, "audio_features": torch.zeros(1, 2)}
                (seen,) = self._audios_handed_to_preprocessing(clip)
                self.assertIs(seen, clip)


if __name__ == "__main__":
    unittest.main()
