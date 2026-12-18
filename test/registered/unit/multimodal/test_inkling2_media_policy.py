"""Inkling2 resolves client media through the shared loader, not its own.

``Inkling2ImageProcessor`` used to fetch http(s) URLs with
``urllib.request.urlopen`` and read local paths with ``Path(...).read_bytes()``.
Neither call consults the media policy, so this one model ignored
``--allowed-media-domains``, ``--allow-private-media-hosts``,
``--allow-local-media-files``, ``--allowed-local-media-paths`` and the download
size cap, and it mistook a bare base64 payload for a filename. It now hands
every string form to ``media_io.get_image_bytes``.

No server, no model weights, no network -- the only image is built in memory.
"""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

import base64
import io
import os
import pathlib
import tempfile
import unittest

import torch
from PIL import Image

from sglang.srt.multimodal.inkling2.image_processing import (
    Inkling2ImageProcessor,
    _load_image_bytes,
)
from sglang.srt.multimodal.media_io import configure_media_url_security
from sglang.test.test_utils import CustomTestCase

# Not a multiple of the 40-pixel patch size, so the padding path runs too.
_IMAGE_SIZE = (41, 39)


def _png_bytes(size=_IMAGE_SIZE) -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", size, (30, 70, 110)).save(buffer, format="PNG")
    return buffer.getvalue()


class _MediaPolicyTestCase(CustomTestCase):
    """Restore the process-wide media policy that each test reconfigures."""

    def setUp(self):
        configure_media_url_security([])
        self.addCleanup(configure_media_url_security, [])


class TestInkling2ImageInputFormats(_MediaPolicyTestCase):
    """Every accepted form of one image normalizes to the same decoded result."""

    def setUp(self):
        super().setUp()
        self.png = _png_bytes()
        self.encoded = base64.b64encode(self.png).decode()
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = os.path.join(directory.name, "chart.png")
        with open(self.path, "wb") as f:
            f.write(self.png)

    def _forms(self):
        return {
            "bytes": self.png,
            "bytearray": bytearray(self.png),
            "memoryview": memoryview(self.png),
            "data_uri": f"data:image/png;base64,{self.encoded}",
            "bare_base64": self.encoded,
            "local_path": self.path,
            "file_uri": f"file://{self.path}",
            "path_object": pathlib.Path(self.path),
        }

    def test_every_form_resolves_to_the_original_bytes(self):
        for form, image in self._forms().items():
            with self.subTest(form=form):
                self.assertEqual(_load_image_bytes(image), self.png)

    def test_every_form_preprocesses_to_the_same_patches(self):
        processor = Inkling2ImageProcessor()
        reference = processor.preprocess([self.png])
        forms = self._forms()
        forms["pil_image"] = Image.open(io.BytesIO(self.png))
        for form, image in forms.items():
            with self.subTest(form=form):
                encoded = processor.preprocess([image])
                self.assertTrue(
                    torch.equal(
                        encoded["vision_patches_bthwc"],
                        reference["vision_patches_bthwc"],
                    )
                )
                self.assertTrue(
                    torch.equal(
                        encoded["vision_grid_thw"], reference["vision_grid_thw"]
                    )
                )
                self.assertEqual(encoded["num_tokens"], reference["num_tokens"])

    def test_a_non_image_input_is_rejected_by_type(self):
        with self.assertRaisesRegex(TypeError, "Expected image bytes"):
            _load_image_bytes(42)


class TestInkling2HonoursTheLocalMediaPolicy(_MediaPolicyTestCase):
    """A client-named local file follows the operator's local-media settings."""

    def test_local_file_is_refused_when_local_files_are_disabled(self):
        configure_media_url_security([], allow_local_files=False)
        with tempfile.NamedTemporaryFile(suffix=".png") as f:
            f.write(_png_bytes())
            f.flush()
            for form in (f.name, f"file://{f.name}"):
                with (
                    self.subTest(form=form),
                    self.assertRaisesRegex(ValueError, "not allowed"),
                ):
                    _load_image_bytes(form)

    def test_local_file_outside_the_allowlist_is_refused(self):
        with (
            tempfile.TemporaryDirectory() as allowed,
            tempfile.NamedTemporaryFile(suffix=".png") as outside,
        ):
            configure_media_url_security([], allowed_local_media_paths=[allowed])
            outside.write(_png_bytes())
            outside.flush()
            with self.assertRaisesRegex(ValueError, "not within allowed paths"):
                _load_image_bytes(outside.name)

    def test_local_file_inside_the_allowlist_is_read(self):
        with tempfile.TemporaryDirectory() as allowed:
            configure_media_url_security([], allowed_local_media_paths=[allowed])
            path = os.path.join(allowed, "chart.png")
            png = _png_bytes()
            with open(path, "wb") as f:
                f.write(png)
            self.assertEqual(_load_image_bytes(path), png)


class TestInkling2HonoursTheRemoteMediaPolicy(_MediaPolicyTestCase):
    """A client-supplied URL goes through the guarded downloader.

    The old ``urlopen`` call would have attempted the connection and raised
    ``URLError`` (an ``OSError``); the shared downloader refuses the address
    before any socket is opened, so no test here touches the network.
    """

    def test_cloud_metadata_url_is_refused(self):
        with self.assertRaisesRegex(ValueError, "non-public IP address"):
            _load_image_bytes("http://169.254.169.254/latest/meta-data/iam/chart.png")

    def test_loopback_url_is_refused(self):
        with self.assertRaisesRegex(ValueError, "non-public IP address"):
            _load_image_bytes("http://127.0.0.1:9/chart.png")

    def test_url_outside_the_domain_allowlist_is_refused(self):
        configure_media_url_security(["images.example.com"])
        with self.assertRaisesRegex(ValueError, "domain is not allowed"):
            _load_image_bytes("https://93.184.216.34/chart.png")


if __name__ == "__main__":
    unittest.main()
