"""ModernBERT: default-flag boot, local-layer RoPE, and the gated MLP's sharding.

RoPE: a local layer attends inside its sliding window but is rotated by the
same position ids as a global layer, with the local theta — HF transformers
derives cos/sin from ``position_ids`` and the layer's ``rope_theta``, with no
bound. SGLang instead sized a local layer's RoPE table to ``local_attention``
and clamped every position into it, so from token ``local_attention`` on the
whole layer was rotated at one angle and its output was wrong for any prompt
longer than the window.

Gated MLP: the checkpoint's Wi is ``[input; gate]`` along its output rows. At
tp > 1 each rank must keep a shard of *both* halves, because the forward splits
the local output with ``chunk(2)``.

Boot: the model windows inside the attention module and gives every
RadixAttention the full KV pool, so a hybrid-SWA split read from ``layer_types``
(the transformers 5 config carries one) put its local layers in a pool they
never write and ``check_layer_types_hybrid_swa_split`` refused to start the
server with the default flags.
"""

import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from transformers.masking_utils import create_bidirectional_sliding_window_mask
from transformers.models.modernbert.configuration_modernbert import ModernBertConfig
from transformers.models.modernbert.modeling_modernbert import (
    ModernBertEncoderLayer as HFModernBertEncoderLayer,
)
from transformers.models.modernbert.modeling_modernbert import (
    ModernBertRotaryEmbedding,
)

from sglang.srt.arg_groups.model_override_base import resolving_view
from sglang.srt.configs.model_config import ModelConfig
from sglang.srt.layers.radix_attention import RadixAttention
from sglang.srt.layers.rotary_embedding import base as rope_base
from sglang.srt.layers.rotary_embedding import factory as rope_factory
from sglang.srt.model_executor.model_runner_components.layer_setup import (
    check_layer_types_hybrid_swa_split,
)
from sglang.srt.models.modernbert import (
    ModernBertEncoderLayer,
    ModernBertMLP,
    ModernBertModel,
)
from sglang.srt.runtime_context import get_memory, reset_context
from sglang.srt.server_args import ServerArgs, set_global_server_args_for_scheduler
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.parallel_groups import parallel_scope, publish
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

# Layer 1 is local: global_attn_every_n_layers=2 makes layer 0 global. A
# local_attention of 16 keeps the layer cheap while putting the table bound
# within reach of a 48-token input.
CONFIG = dict(
    hidden_size=64,
    intermediate_size=128,
    num_hidden_layers=2,
    num_attention_heads=4,
    global_attn_every_n_layers=2,
    local_attention=16,
    max_position_embeddings=64,
    vocab_size=99,
    attention_bias=True,
)
LOCAL_LAYER = 1

# HF layer parameter -> SGLang layer parameter, at tp=1.
WEIGHTS = {
    "attn_norm.weight": "attn_norm.weight",
    "attn.Wqkv.weight": "attention.qkv_proj.weight",
    "attn.Wqkv.bias": "attention.qkv_proj.bias",
    "attn.Wo.weight": "attention.out_proj.weight",
    "attn.Wo.bias": "attention.out_proj.bias",
    "mlp_norm.weight": "mlp_norm.weight",
    "mlp.Wi.weight": "mlp.gate_up_proj.weight",
    "mlp.Wo.weight": "mlp.down_proj.weight",
}


def _config(**overrides):
    config = ModernBertConfig(**{**CONFIG, **overrides})
    # from_pretrained sets the attention implementation; the mask builder
    # reads it to decide which mask to materialize.
    config._attn_implementation = "sdpa"
    return config


def _publish(tp_size):
    reset_context()
    publish(ServerArgs(model_path="dummy", device="cpu", tp_size=tp_size), role="test")


def _use_native_rope(test_case):
    # _is_cpu is False in the CPU suite (it needs SGLANG_USE_CPU_ENGINE), and
    # without CUDA either, RotaryEmbedding imports the vllm kernel.
    for patcher in (
        patch.object(rope_base, "_is_cpu", True),
        patch.object(rope_factory, "_ROPE_DICT", {}),
    ):
        patcher.start()
        test_case.addCleanup(patcher.stop)


class TestModernBertLocalLayerRope(CustomTestCase):
    def setUp(self):
        _publish(tp_size=1)
        self.addCleanup(reset_context)
        _use_native_rope(self)
        torch.manual_seed(0)
        self.config = _config()
        self.hf_layer = HFModernBertEncoderLayer(
            self.config, layer_idx=LOCAL_LAYER
        ).eval()
        self.sgl_layer = ModernBertEncoderLayer(
            self.config, layer_id=LOCAL_LAYER
        ).eval()
        self._load_weights()

    def _load_weights(self):
        params = dict(self.sgl_layer.named_parameters())
        with torch.no_grad():
            for hf_name, sgl_name in WEIGHTS.items():
                source = self.hf_layer.get_parameter(hf_name)
                self.assertEqual(params[sgl_name].shape, source.shape, sgl_name)
                params[sgl_name].copy_(source)
        # Every SGLang parameter must be covered, so a renamed or added
        # parameter cannot silently keep its random init.
        self.assertEqual(set(params), set(WEIGHTS.values()))

    def _hf_layer_output(self, hidden_states):
        position_ids = torch.arange(hidden_states.shape[1]).unsqueeze(0)
        position_embeddings = ModernBertRotaryEmbedding(self.config)(
            hidden_states, position_ids, "sliding_attention"
        )
        attention_mask = create_bidirectional_sliding_window_mask(
            config=self.config, inputs_embeds=hidden_states, attention_mask=None
        )
        return self.hf_layer(
            hidden_states,
            attention_mask=attention_mask,
            position_embeddings=position_embeddings,
        )

    def _sgl_layer_output(self, hidden_states):
        forward_batch = SimpleNamespace(
            positions=torch.arange(hidden_states.shape[0]),
            extend_seq_lens_cpu=[hidden_states.shape[0]],
        )
        return self.sgl_layer(hidden_states, forward_batch)

    def test_matches_hf_past_the_window(self):
        torch.manual_seed(1)
        hidden_size = self.config.hidden_size
        with torch.no_grad():
            # Inside the table bound both sides already agree: the clamp was a
            # no-op there, which is why a short-prompt test cannot see the bug.
            short = torch.randn(1, self.config.local_attention, hidden_size)
            torch.testing.assert_close(
                self._sgl_layer_output(short[0]),
                self._hf_layer_output(short)[0],
                atol=1e-3,
                rtol=1e-4,
            )

            long = torch.randn(1, 3 * self.config.local_attention, hidden_size)
            torch.testing.assert_close(
                self._sgl_layer_output(long[0]),
                self._hf_layer_output(long)[0],
                atol=1e-3,
                rtol=1e-4,
            )


class TestModernBertGatedMlpShard(CustomTestCase):
    """The fused Wi loads unchanged at tp=1 and shards both halves at tp=2."""

    def setUp(self):
        torch.manual_seed(0)
        self.config = _config()
        self.weight = torch.randn(
            2 * self.config.intermediate_size, self.config.hidden_size
        )

    def tearDown(self):
        reset_context()

    def _loaded_local_weight(self, tp_size, tp_rank):
        _publish(tp_size=tp_size)
        with parallel_scope(tp_rank=tp_rank, attn_tp_rank=tp_rank):
            mlp = ModernBertMLP(self.config)
            param = dict(mlp.named_parameters())["gate_up_proj.weight"]
            # Same call ModernBertModel.load_weights makes for `.mlp.Wi`.
            param.weight_loader(param, self.weight)
            return param.detach().clone()

    def test_single_rank_keeps_the_fused_layout(self):
        torch.testing.assert_close(
            self._loaded_local_weight(tp_size=1, tp_rank=0), self.weight
        )

    def test_each_rank_holds_both_halves(self):
        intermediate = self.config.intermediate_size
        shard = intermediate // 2
        for tp_rank in (0, 1):
            local = self._loaded_local_weight(tp_size=2, tp_rank=tp_rank)
            rows = slice(tp_rank * shard, (tp_rank + 1) * shard)
            input_half, gate_half = local.split(shard, dim=0)
            torch.testing.assert_close(input_half, self.weight[rows])
            torch.testing.assert_close(gate_half, self.weight[intermediate:][rows])


class TestModernBertBootsWithDefaultFlags(CustomTestCase):
    def setUp(self):
        _publish(tp_size=1)
        self.addCleanup(reset_context)
        _use_native_rope(self)

    def test_default_flags_pass_the_hybrid_swa_split_check(self):
        config = _config()
        config.architectures = ["ModernBertForMaskedLM"]
        with tempfile.TemporaryDirectory() as model_path:
            config.save_pretrained(model_path)
            server_args = ServerArgs(model_path=model_path, device="cpu")
            # The launcher's own resolution path, which is what applies the
            # per-model override declarations.
            server_args.resolve_once()
            model_config = ModelConfig.from_server_args(server_args)
            model = ModernBertModel(model_config.hf_config)
            # What model_runner._prepare_loaded_model runs before serving: the
            # transformers 5 config mixes full and sliding layers, so this
            # refuses to boot unless the model declares the one pool it uses.
            if model_config.is_layer_types_hybrid_swa:
                check_layer_types_hybrid_swa_split(
                    model=model, model_config=model_config
                )
            self.assertTrue(model_config.disable_hybrid_swa_memory)
            self.assertFalse(model_config.is_layer_types_hybrid_swa)
            # The override keeps every RadixAttention on the full pool; a real
            # window there would contradict the single-pool declaration.
            windows = [
                module.sliding_window_size
                for module in model.modules()
                if isinstance(module, RadixAttention)
            ]
            self.assertTrue(windows)
            self.assertEqual(set(windows), {-1})
            # A cached prefix and a prefill chunk both leave the in-model window
            # blind to the tokens outside the extend batch, so neither may
            # split the request: the embedding spec turns both off.
            resolved = resolving_view(server_args)
            self.assertTrue(resolved.disable_radix_cache)
            self.assertEqual(resolved.chunked_prefill_size, -1)
            # What the pool builder reads: a cache that holds nothing, so a
            # repeat request cannot hit a prefix (the pool itself needs a GPU).
            set_global_server_args_for_scheduler(server_args)
            self.assertTrue(get_memory().disable_radix_cache)


if __name__ == "__main__":
    unittest.main()
