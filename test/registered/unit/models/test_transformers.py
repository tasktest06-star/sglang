"""Unit tests for the Transformers backend's config-level checks, no model loading."""

import unittest
from types import SimpleNamespace

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.model_loader.utils import (  # noqa: E402
    _get_transformers_backend_arch,
)
from sglang.srt.models.transformers import (  # noqa: E402
    EntryClass,
    TransformersForSequenceClassification,
    _sequence_classification_unsupported_message,
    can_enable_torch_compile,
)

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def _config(rope_parameters):
    return SimpleNamespace(rope_scaling=None, rope_parameters=rope_parameters)


def _model_config(*, is_generation: bool) -> SimpleNamespace:
    """Minimal duck-typed ModelConfig for the backend-architecture resolver."""
    hf_config = SimpleNamespace()
    return SimpleNamespace(
        is_generation=is_generation,
        is_multimodal=False,
        hf_config=hf_config,
        hf_text_config=hf_config,
    )


class TestCanEnableTorchCompile(CustomTestCase):
    def test_dynamic_rope_layer_after_rope_free_layer_disables_compile(self):
        """A dynamic RoPE layer disables torch.compile wherever it sits among the layer types."""
        config = _config(
            {"full_attention": None, "sliding_attention": {"rope_type": "dynamic"}}
        )
        self.assertFalse(can_enable_torch_compile(config))

    def test_rope_free_layer_types_keep_compile(self):
        """Layer types without RoPE (None) neither crash the check nor disable torch.compile."""
        config = _config(
            {"full_attention": None, "sliding_attention": {"rope_type": "default"}}
        )
        self.assertTrue(can_enable_torch_compile(config))

    def test_flat_dynamic_rope_disables_compile(self):
        config = _config({"rope_type": "dynamic", "rope_theta": 10000.0, "factor": 2.0})
        self.assertFalse(can_enable_torch_compile(config))


class TestSequenceClassificationGuard(CustomTestCase):
    """A classification checkpoint served through the Transformers backend must fail
    at construction. The backend drops the checkpoint's score./classifier. weights,
    so a served model answers with a hidden_size-dim pooled embedding where the
    caller asked for num_labels logits -- for a num_labels=1 reward model, a
    normalized 1-d vector that is always +-1."""

    def test_guard_covers_the_classification_entry_classes_only(self):
        config = SimpleNamespace(architectures=["MistralForSequenceClassification"])
        classification = [
            cls
            for cls in EntryClass
            if cls.__name__.endswith("ForSequenceClassification")
        ]
        self.assertTrue(classification)
        for cls in classification:
            with self.subTest(entry_class=cls.__name__):
                self.assertTrue(
                    issubclass(cls, TransformersForSequenceClassification),
                    "a new classification variant must inherit the guard",
                )
                with self.assertRaisesRegex(
                    ValueError, "no sequence-classification head"
                ):
                    cls(config=config)
        for cls in EntryClass:
            if cls.__name__.endswith("ForSequenceClassification"):
                continue
            with self.subTest(entry_class=cls.__name__):
                self.assertFalse(
                    issubclass(cls, TransformersForSequenceClassification),
                    "generation and embedding classes must stay loadable",
                )

    def test_message_names_the_architecture_and_a_way_out(self):
        message = _sequence_classification_unsupported_message(
            SimpleNamespace(architectures=["Gemma3TextForSequenceClassification"])
        )
        self.assertIn("Gemma3TextForSequenceClassification", message)
        self.assertIn("num_labels", message)
        self.assertIn("--model-impl sglang", message)

    def test_only_classification_checkpoints_resolve_to_the_guarded_class(self):
        """The guard only protects checkpoints the resolver sends to it, so pin the
        routing: a reward checkpoint re-routed to TransformersEmbeddingModel would
        restore the silent pooled-embedding answer without tripping the guard."""
        pooling = _model_config(is_generation=False)
        self.assertEqual(
            _get_transformers_backend_arch(
                model_config=pooling,
                architectures=["MistralForSequenceClassification"],
            ),
            "TransformersForSequenceClassification",
        )
        self.assertEqual(
            _get_transformers_backend_arch(
                model_config=pooling, architectures=["Qwen2ForRewardModel"]
            ),
            "TransformersForSequenceClassification",
        )
        self.assertEqual(
            _get_transformers_backend_arch(
                model_config=pooling, architectures=["MistralModel"]
            ),
            "TransformersEmbeddingModel",
        )
        self.assertEqual(
            _get_transformers_backend_arch(
                model_config=_model_config(is_generation=True),
                architectures=["MistralForCausalLM"],
            ),
            "TransformersForCausalLM",
        )


if __name__ == "__main__":
    unittest.main()
