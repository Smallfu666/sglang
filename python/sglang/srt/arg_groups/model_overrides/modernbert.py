"""Config-time override declarations for ModernBERT.

Architectures: ModernBertModel, ModernBertForMaskedLM.
"""

from sglang.srt.arg_groups.model_override_base import MODEL_OVERRIDES

# One KV pool and no prefix cache: the window runs inside the attention module, so
# the local layers never write a window pool and cannot see a cached prefix. Declared
# here because the --enable-hierarchical-cache check runs before the embedding spec.
MODEL_OVERRIDES.update(
    {
        "ModernBertModel": {
            "disable_hybrid_swa_memory": True,
            "disable_radix_cache": True,
        },
        "ModernBertForMaskedLM": {
            "disable_hybrid_swa_memory": True,
            "disable_radix_cache": True,
        },
    }
)
