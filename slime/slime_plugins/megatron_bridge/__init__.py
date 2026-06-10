# rope_theta_compat: monkey-patch Qwen3Config for transformers>=5.0
import os

try:
    from transformers.models.qwen3.configuration_qwen3 import Qwen3Config as _Qwen3Config

    _qwen3_orig_init = _Qwen3Config.__init__

    def _qwen3_patched_init(self, *args, **kwargs):
        _rope_theta = kwargs.pop("rope_theta", None)
        _qwen3_orig_init(self, *args, **kwargs)
        if not hasattr(self, "rope_theta") or self.rope_theta is None:
            self.rope_theta = _rope_theta if _rope_theta is not None else 1000000

    _Qwen3Config.__init__ = _qwen3_patched_init
except Exception:
    pass

_REGISTERED_QWEN35_BRIDGES: set[str] = set()


def _use_text_only_qwen35_bridge() -> bool:
    return os.getenv("SLIME_QWEN35_TEXT_ONLY_BRIDGE", "").lower() in {"1", "true", "yes", "on"}


def _use_official_qwen35_bridge() -> bool:
    return os.getenv("SLIME_QWEN35_OFFICIAL_BRIDGE", "").lower() in {"1", "true", "yes", "on"}


def ensure_bridge_plugins_registered(model_type: str | None = None) -> None:
    """Register only the bridge plugins needed for the current model type."""
    # When routing qwen3_5 through the official megatron.bridge AutoBridge, do NOT
    # import the slime_plugins qwen3_5 bridge: its @register_bridge would override
    # the official (matched) qwen35_vl bridge/provider in the registry, so AutoBridge
    # would silently dispatch back to the broken custom provider.
    if _use_official_qwen35_bridge() and model_type == "qwen3_5":
        return
    if _use_text_only_qwen35_bridge():
        bridge_kind = "qwen3_5_text"
    elif model_type == "qwen3_5":
        bridge_kind = "qwen3_5"
    else:
        bridge_kind = None

    if bridge_kind is None or bridge_kind in _REGISTERED_QWEN35_BRIDGES:
        return

    if bridge_kind == "qwen3_5_text":
        import slime_plugins.megatron_bridge.qwen3_5_text  # noqa: F401  # register text-only Qwen3.5 bridge
    else:
        import slime_plugins.megatron_bridge.qwen3_5  # noqa: F401  # register multimodal Qwen3.5 bridge

    _REGISTERED_QWEN35_BRIDGES.add(bridge_kind)
