"""ModernBERT local-layer RoPE and the sharding of its gated MLP.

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
"""

import unittest
from types import SimpleNamespace

import torch
from transformers.masking_utils import create_bidirectional_sliding_window_mask
from transformers.models.modernbert.configuration_modernbert import ModernBertConfig
from transformers.models.modernbert.modeling_modernbert import (
    ModernBertEncoderLayer as HFModernBertEncoderLayer,
)
from transformers.models.modernbert.modeling_modernbert import (
    ModernBertRotaryEmbedding,
)

from sglang.srt.models.modernbert import ModernBertEncoderLayer, ModernBertMLP
from sglang.srt.runtime_context import reset_context
from sglang.srt.server_args import ServerArgs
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


class TestModernBertLocalLayerRope(CustomTestCase):
    def setUp(self):
        _publish(tp_size=1)
        self.addCleanup(reset_context)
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


if __name__ == "__main__":
    unittest.main()
