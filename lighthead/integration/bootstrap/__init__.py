"""Opt-in vLLM plugin entry point."""
import os


def public_enabled():
    enabled = os.getenv("LIGHTHEAD_ENABLED")
    if enabled is not None:
        return enabled == "1"
    return "lighthead" in {name.strip() for name in os.getenv("VLLM_PLUGINS", "").split(",")}


def register():
    if public_enabled():
        from lighthead.integration.public_runtime import register as register_runtime

        register_runtime()
