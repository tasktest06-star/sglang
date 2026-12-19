"""Tensor-state registration of RMSNorm.weight -- no server, no model loading."""

import unittest

import torch
from torch import nn

from sglang.srt.layers.layernorm import RMSNorm
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

HEAD_DIM = 128


class TestWeightlessRMSNormWeight(CustomTestCase):
    """A has_weight=False RMSNorm's unit weight must follow nn.Module.to(). It used
    to be a plain attribute, so it stayed on CPU in its construction dtype and every
    forward on an accelerator input failed on the device/dtype mismatch."""

    def test_weight_follows_module_to(self):
        norm = RMSNorm(
            hidden_size=HEAD_DIM, has_weight=False, weight_dtype=torch.float32
        )

        norm.to(dtype=torch.bfloat16)
        self.assertEqual(norm.weight.dtype, torch.bfloat16)

        # "meta" stands in for an accelerator: same nn.Module._apply path, and the
        # only non-CPU device a CPU-only runner has.
        norm.to(device="meta")
        self.assertEqual(norm.weight.device.type, "meta")

    def test_weight_registration_matches_checkpoint_expectations(self):
        """A weightless norm has no checkpoint entry, a weighted one is loaded
        through named_parameters(); neither branch may drift into the other."""
        weightless = RMSNorm(hidden_size=HEAD_DIM, has_weight=False)
        self.assertNotIn("weight", weightless.state_dict())
        self.assertNotIn("weight", dict(weightless.named_parameters()))

        weighted = RMSNorm(hidden_size=HEAD_DIM)
        self.assertIsInstance(weighted.weight, nn.Parameter)
        self.assertIn("weight", weighted.state_dict())


if __name__ == "__main__":
    unittest.main()
