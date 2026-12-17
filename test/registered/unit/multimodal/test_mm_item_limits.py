"""Unit tests for the per-request multimodal item cap.

``validate_mm_item_limits`` is the gate every media-bearing request passes
through, before any media is fetched or decoded.
``TokenizerManager._validate_mm_limits`` is a one-line delegation to it, and
that call site is already covered by
``test/registered/unit/managers/test_tokenizer_manager_audio_rejection.py``.

The cap comes from ``--limit-mm-data-per-request``, else the processor's own
``IMAGE_NUM_LIMITATION``, else the unlimited base default.

Covers:
  - counts under the limit and exactly at the limit pass
  - a count over the limit raises ValueError naming the count and the limit
  - no server argument and no processor override means unlimited
  - a per-processor override beats the base default
  - the server argument beats the per-processor override, up and down
  - None media placeholders (batch normalization padding) do not count
  - a video counts once per clip, and only against the video limit
  - the configured modality order decides which limit is reported
"""

import contextlib
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.managers.io_struct import GenerateReqInput  # noqa: E402
from sglang.srt.multimodal.mm_utils import (  # noqa: E402
    count_valid_data,
    resolve_mm_item_limits,
    validate_mm_item_limits,
)
from sglang.srt.multimodal.processors.base_processor import (  # noqa: E402
    BaseMultimodalProcessor,
)

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class _UnlimitedProcessor(BaseMultimodalProcessor):
    """Keeps the base default: this model declares no image cap of its own."""

    async def process_mm_data_async(self, *args, **kwargs):
        raise AssertionError("the limit gate runs before any preprocessing")


class _CappedProcessor(_UnlimitedProcessor):
    """A model whose own preprocessing makes a large image batch expensive."""

    IMAGE_NUM_LIMITATION = 2


# The limit is a class attribute, so the gate reads the same value from the
# class as it would from a processor instance. Passing the class keeps the test
# off the real constructor, which wants a live server and an HF processor.
UNLIMITED = _UnlimitedProcessor
CAPPED = _CappedProcessor


def _request(**media) -> GenerateReqInput:
    return GenerateReqInput(input_ids=[1, 2, 3], **media)


@contextlib.contextmanager
def _server_limits(limits):
    """Stand in for --limit-mm-data-per-request as the config bag reports it."""
    with patch(
        "sglang.srt.multimodal.mm_utils.get_mm",
        return_value=SimpleNamespace(limit_mm_data_per_request=limits),
    ):
        yield


class TestValidateMmItemLimits(CustomTestCase):
    def test_counts_up_to_the_limit_pass(self):
        for count in (1, 4, 5):
            with self.subTest(count=count), _server_limits({"image": 5}):
                validate_mm_item_limits(
                    UNLIMITED, _request(image_data=["photo.png"] * count)
                )

    def test_over_the_limit_names_the_count_and_the_limit(self):
        with _server_limits({"image": 5}):
            with self.assertRaisesRegex(
                ValueError, r"Image count 6 exceeds limit 5 per request\."
            ):
                validate_mm_item_limits(
                    UNLIMITED, _request(image_data=["photo.png"] * 6)
                )

    def test_unset_limit_is_unlimited(self):
        """Neither the server argument nor the processor sets a cap, so a
        request that works today keeps working."""
        for limits in (None, {}):
            with self.subTest(limits=limits), _server_limits(limits):
                validate_mm_item_limits(
                    UNLIMITED, _request(image_data=["photo.png"] * 64)
                )

    def test_processor_override_beats_the_base_default(self):
        request = _request(image_data=["photo.png"] * 3)
        with _server_limits(None):
            validate_mm_item_limits(UNLIMITED, request)
            with self.assertRaisesRegex(ValueError, "Image count 3 exceeds limit 2"):
                validate_mm_item_limits(CAPPED, request)

    def test_server_argument_beats_the_processor_override(self):
        # Raised above the processor's own cap.
        with _server_limits({"image": 4}):
            validate_mm_item_limits(CAPPED, _request(image_data=["photo.png"] * 4))
        # And lowered below it.
        with _server_limits({"image": 1}):
            with self.assertRaisesRegex(ValueError, "Image count 2 exceeds limit 1"):
                validate_mm_item_limits(CAPPED, _request(image_data=["photo.png"] * 2))

    def test_none_placeholders_do_not_count(self):
        """Batch normalization fills a text-only entry's media list with None.
        Counting those would reject a request that carries no image at all."""
        for payload in (None, [], [None], [[None]]):
            with self.subTest(payload=payload), _server_limits({"image": 0}):
                validate_mm_item_limits(UNLIMITED, _request(image_data=payload))

    def test_video_counts_once_per_clip(self):
        """Frame expansion happens downstream and the caller never chose the
        frame count, so one clip is one item."""
        with _server_limits({"video": 1}):
            validate_mm_item_limits(UNLIMITED, _request(video_data=["lecture.mp4"]))
            with self.assertRaisesRegex(ValueError, "Video count 2 exceeds limit 1"):
                validate_mm_item_limits(
                    UNLIMITED, _request(video_data=["lecture.mp4", "demo.mp4"])
                )

    def test_image_cap_does_not_apply_to_other_modalities(self):
        with _server_limits(None):
            validate_mm_item_limits(
                CAPPED,
                _request(audio_data=["note.wav"] * 9, video_data=["lecture.mp4"] * 9),
            )

    def test_configured_order_decides_which_limit_is_reported(self):
        """The rust api_server reports the first over-limit modality in the
        configured order; the python gate must agree."""
        request = _request(image_data=["photo.png"] * 2, video_data=["lecture.mp4"] * 2)
        for limits, expected in (
            ({"video": 1, "image": 1}, "Video count 2"),
            ({"image": 1, "video": 1}, "Image count 2"),
        ):
            with self.subTest(limits=limits), _server_limits(limits):
                with self.assertRaisesRegex(ValueError, expected):
                    validate_mm_item_limits(CAPPED, request)


class TestResolveMmItemLimits(CustomTestCase):
    def test_base_default_is_unlimited(self):
        self.assertIsNone(BaseMultimodalProcessor.IMAGE_NUM_LIMITATION)
        with _server_limits(None):
            self.assertEqual(resolve_mm_item_limits(UNLIMITED), {})

    def test_processor_without_the_attribute_is_unlimited(self):
        """The token-space processors do not derive from BaseMultimodalProcessor,
        so the lookup must tolerate a processor that has no such attribute."""
        with _server_limits({"audio": 1}):
            self.assertEqual(resolve_mm_item_limits(object()), {"audio": 1})

    def test_configured_modalities_keep_their_order(self):
        with _server_limits({"video": 1, "audio": 2}):
            self.assertEqual(
                list(resolve_mm_item_limits(CAPPED)), ["video", "audio", "image"]
            )

    def test_a_zero_limit_survives_resolution(self):
        """`or`-style defaulting would read 0 as unset and uncap the modality."""
        with _server_limits({"image": 0}):
            self.assertEqual(resolve_mm_item_limits(CAPPED), {"image": 0})


class TestCountValidData(CustomTestCase):
    def test_counts_match_has_valid_data(self):
        for data, expected in (
            (None, 0),
            ([], 0),
            ([None], 0),
            ([[None]], 0),
            ("photo.png", 1),
            (["photo.png", "chart.png"], 2),
            ([["photo.png", "chart.png"], ["scan.png"]], 3),
            ([{"format": "precomputed_embedding"}], 1),
            ([b"\x89PNG", None, "photo.png"], 2),
        ):
            with self.subTest(data=data):
                self.assertEqual(count_valid_data(data), expected)


if __name__ == "__main__":
    unittest.main(verbosity=2)
