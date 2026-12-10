"""Config-time override declarations for ModernBERT.

Architectures: ModernBertModel, ModernBertForMaskedLM.

The sliding window runs inside the attention module and every RadixAttention is
built on the full KV pool, so a hybrid-SWA split would put the local layers in a
window pool they never write.
"""

from typing import Any

from sglang.srt.arg_groups.model_override_base import _register_for


@_register_for("ModernBertModel", "ModernBertForMaskedLM")
def _modernbert_overrides(server_args: Any, hf_config: Any) -> dict[str, Any]:
    return {"disable_hybrid_swa_memory": True}
