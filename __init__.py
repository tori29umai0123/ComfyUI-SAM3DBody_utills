# Copyright (c) 2025 Andrea Pozzetti
# SPDX-License-Identifier: MIT
"""ComfyUI SAM 3D Body - Robust Full-Body Human Mesh Recovery."""

# comfy-env 0.2+ replaced wrap_nodes() with register_nodes(), which both discovers and
# returns the mappings (0.1.x is no longer on PyPI). Keep the old path for 0.1.x.
try:
    from comfy_env import register_nodes

    NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS = register_nodes()
except ImportError:
    from comfy_env import wrap_nodes
    from .nodes import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS

    wrap_nodes()

# Models ComfyUI offloaded and the nodes moved back are listed with ComfyUI again
# (comfy_env_vram.py).
try:
    from .comfy_env_vram import install as _install_vram_relist

    _install_vram_relist()
except Exception as _exc:
    print(f"[SAM3DBody] VRAM patch failed: {_exc}")

# Server routes for API endpoints
try:
    from .nodes import server  # /sam3d/autosave, /sam3d/preset/{name}
except Exception:
    pass

# Editor page + API routes (/sam3d/editor/*, /sam3d/api/*)
try:
    from .nodes.editor import editor_server  # noqa: F401
except Exception as _exc:
    print(f"[SAM3DBody] editor routes failed to load: {_exc}")

WEB_DIRECTORY = "./web"
__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS", "WEB_DIRECTORY"]
