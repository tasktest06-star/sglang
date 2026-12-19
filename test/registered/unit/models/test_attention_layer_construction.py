"""What small real models hand their attention and linear layers at construction."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from transformers import (
    Gemma2Config,
    GPT2Config,
    LlamaConfig,
    Phi3Config,
    Starcoder2Config,
)

from sglang.srt.layers.linear import LinearBase
from sglang.srt.layers.quantization.base_config import QuantizationConfig
from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod
from sglang.srt.models.gemma2 import Gemma2Model
from sglang.srt.models.gpt2 import GPT2Attention
from sglang.srt.models.llama import (
    LlamaAttention,
    LlamaForCausalLM,
    Phi3Attention,
    Phi3ForCausalLM,
)
from sglang.srt.models.starcoder2 import Starcoder2Attention, Starcoder2ForCausalLM
from sglang.srt.runtime_context import get_parallel, reset_context
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.model_window_utils import built_model
from sglang.test.parallel_groups import parallel_scope, publish
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

SLIDING_WINDOW = 4


class _PrefixRecorder(QuantizationConfig):
    """Builds every linear unquantized and records the name it was given."""

    def __init__(self):
        super().__init__()
        self.linear_prefixes = []

    def get_name(self):
        return "prefix_recorder"

    def get_supported_act_dtypes(self):
        return [torch.bfloat16]

    @classmethod
    def get_min_capability(cls):
        return 0

    @staticmethod
    def get_config_filenames():
        return []

    @classmethod
    def from_config(cls, config):
        return cls()

    def get_scaled_act_names(self):
        return []

    def get_quant_method(self, layer, prefix):
        if isinstance(layer, LinearBase):
            self.linear_prefixes.append(prefix)
            return UnquantizedLinearMethod()
        return None


class _ContextTestCase(CustomTestCase):
    def setUp(self):
        super().setUp()
        reset_context()
        self.addCleanup(reset_context)
        # CPU CI does not enable the CPU engine; keep RoPE on the native path.
        self.enterContext(
            patch("sglang.srt.layers.rotary_embedding.base._is_cpu", True)
        )
        publish(ServerArgs(model_path="dummy", device="cuda", tp_size=1), role="test")
        get_parallel().override_permanently(
            pp_group=SimpleNamespace(
                is_first_rank=True, is_last_rank=True, rank_in_group=0, world_size=1
            )
        )


class TestGemma2LayerPrefix(_ContextTestCase):
    def test_linears_are_named_under_their_layer(self):
        """Quantization configs match per-module targets and ignore lists
        against the checkpoint name, so each layer's linears carry
        `layers.<i>.`; without it every layer answers to the same name."""
        config = Gemma2Config(
            hidden_size=32,
            intermediate_size=48,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=8,
            vocab_size=64,
            max_position_embeddings=32,
            sliding_window=SLIDING_WINDOW,
            hidden_act="gelu_pytorch_tanh",
            hidden_activation="gelu_pytorch_tanh",
            architectures=["Gemma2ForCausalLM"],
            pad_token_id=0,
            bos_token_id=1,
            eos_token_id=2,
        )
        recorder = _PrefixRecorder()
        Gemma2Model(config, quant_config=recorder, prefix="model")
        self.assertEqual(
            sorted(recorder.linear_prefixes),
            sorted(
                f"model.layers.{i}.{name}"
                for i in range(2)
                for name in (
                    "self_attn.qkv_proj",
                    "self_attn.o_proj",
                    "mlp.gate_up_proj",
                    "mlp.down_proj",
                )
            ),
        )


class TestGpt2KvHeadsUnderTp(_ContextTestCase):
    def test_kv_heads_follow_the_rank_share_of_c_attn(self):
        """Each TP rank's c_attn emits its share of the K/V heads; the
        attention layer splits K and V by the same per-rank count."""
        config = GPT2Config(n_embd=32, n_head=4, n_layer=1, vocab_size=64)
        for tp_size in (1, 2):
            with (
                self.subTest(tp_size=tp_size),
                parallel_scope(
                    tp_size=tp_size, attn_tp_size=tp_size, moe_tp_size=tp_size
                ),
            ):
                attn = GPT2Attention(layer_id=0, config=config)
                self.assertEqual(attn.attn.tp_k_head_num, attn.c_attn.num_kv_heads)
                self.assertEqual(attn.attn.tp_v_head_num, attn.c_attn.num_kv_heads)


def _phi3_config(*, window, context=4096, num_layers=2):
    """A Phi-3 config at test size; the caller states the window and the context
    the config declares, as a real checkpoint's config.json does."""
    return Phi3Config(
        hidden_size=32,
        intermediate_size=48,
        num_hidden_layers=num_layers,
        num_attention_heads=4,
        num_key_value_heads=2,
        vocab_size=64,
        max_position_embeddings=context,
        sliding_window=window,
    )


def _llama_family_attention(cls, config, layer_id=0):
    return cls(
        config=config,
        hidden_size=config.hidden_size,
        num_heads=config.num_attention_heads,
        num_kv_heads=config.num_key_value_heads,
        layer_id=layer_id,
        max_position_embeddings=config.max_position_embeddings,
    )


class TestPhi3SlidingWindow(_ContextTestCase):
    """BUG REGRESSION (sgl-project/sglang#59463): Phi-3 attended over its whole
    context. Every windowed layer takes the window the config states, and the
    model answers the runner the same one."""

    def test_the_stated_window_reaches_every_layer_and_the_runner(self):
        config = _phi3_config(window=2047)
        for layer_id in range(config.num_hidden_layers):
            with self.subTest(layer_id=layer_id):
                attention = _llama_family_attention(Phi3Attention, config, layer_id)
                self.assertEqual(attention.attn.sliding_window_size, 2046)
        model = built_model(Phi3ForCausalLM, config=config)
        self.assertEqual(model.get_attention_sliding_window_size(), 2046)

    def test_a_window_reaching_the_declared_context_is_no_window(self):
        """Phi-3-mini-128k states a 262144-token window over a 131072-token
        context, and Phi-4 a 131072-token one over 16384. Such a window masks
        nothing, so those checkpoints keep the full-attention paths."""
        config = _phi3_config(window=262144, context=131072)
        attention = _llama_family_attention(Phi3Attention, config)
        self.assertEqual(attention.attn.sliding_window_size, -1)
        model = built_model(Phi3ForCausalLM, config=config)
        self.assertIsNone(model.get_attention_sliding_window_size())

    def test_layer_types_decide_which_layers_slide(self):
        """A config that lists its layers' kinds decides per layer; the window
        belongs to the layers it calls sliding, and to no others."""
        config = _phi3_config(window=2047)
        config.layer_types = ["sliding_attention", "full_attention"]
        attentions = [
            _llama_family_attention(Phi3Attention, config, layer_id).attn
            for layer_id in range(config.num_hidden_layers)
        ]
        self.assertEqual([attn.sliding_window_size for attn in attentions], [2046, -1])


class TestLlamaStaysUnwindowed(_ContextTestCase):
    """A Llama config states no window, or states one the architecture does not
    apply per layer; windowing it would change every Llama checkpoint's output,
    and claiming a window would take Llama 4 off its attention-chunk window."""

    def test_a_llama_layer_takes_no_window_from_its_config(self):
        for window in (None, 4096):
            with self.subTest(window=window):
                config = LlamaConfig(
                    hidden_size=32,
                    intermediate_size=48,
                    num_hidden_layers=2,
                    num_attention_heads=4,
                    num_key_value_heads=2,
                    vocab_size=64,
                    max_position_embeddings=32768,
                    sliding_window=window,
                )
                attention = _llama_family_attention(LlamaAttention, config)
                self.assertEqual(attention.attn.sliding_window_size, -1)

    def test_llama_states_no_window_to_the_runner(self):
        self.assertFalse(hasattr(LlamaForCausalLM, "get_attention_sliding_window_size"))


class TestStarcoder2SlidingWindow(_ContextTestCase):
    """BUG REGRESSION (sgl-project/sglang#59463): Starcoder2 attended over its
    whole context. bigcode/starcoder2-3b states a 4096-token window over a
    16384-token one, and every layer applies it."""

    def _config(self):
        return Starcoder2Config(
            hidden_size=32,
            intermediate_size=48,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            vocab_size=64,
            max_position_embeddings=16384,
            sliding_window=4096,
            rope_parameters={"rope_type": "default", "rope_theta": 10000.0},
        )

    def test_the_stated_window_reaches_every_layer_and_the_runner(self):
        config = self._config()
        for layer_id in range(config.num_hidden_layers):
            with self.subTest(layer_id=layer_id):
                attention = Starcoder2Attention(config=config, layer_id=layer_id)
                self.assertEqual(attention.attn.sliding_window_size, 4095)
        model = built_model(Starcoder2ForCausalLM, config=config)
        self.assertEqual(model.get_attention_sliding_window_size(), 4095)

    def test_a_config_without_a_window_keeps_full_attention(self):
        config = self._config()
        config.sliding_window = None
        attention = Starcoder2Attention(config=config, layer_id=0)
        self.assertEqual(attention.attn.sliding_window_size, -1)
        model = built_model(Starcoder2ForCausalLM, config=config)
        self.assertIsNone(model.get_attention_sliding_window_size())


if __name__ == "__main__":
    unittest.main()
