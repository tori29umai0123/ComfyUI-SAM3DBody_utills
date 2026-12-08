"""List models that came back to the GPU with ComfyUI again (comfy-env 0.4).

comfy-env registers every model its worker puts on CUDA with ComfyUI's memory manager,
so "Unload models" / /free / a big model elsewhere moves them to the CPU inside the
worker. The pack's nodes keep their own model cache, so they move the model back
themselves on the next run (process.ensure_on_device).

comfy-env 0.4.46 then sees the model on the GPU again (the worker's residency report
fixes the byte count), but it does not put it back in ComfyUI's list of loaded models:
only a brand-new model, or one whose eviction failed, gets listed. So after the first
unload the model stays on the GPU and ComfyUI can no longer offload it.

This patch adds that step at the same place comfy-env applies the residency report
(the node boundary): a model with bytes on the GPU that is missing from the list is
listed again, with comfy-env's own helper. Nothing else changes.
"""

import logging

log = logging.getLogger("comfy_env_vram")


def install():
    try:
        import comfy.model_management as mm
        from comfy_env.isolation import pool
    except Exception as exc:  # another comfy-env layout: leave it alone
        print(f"[SAM3DBody] VRAM patch skipped: {exc}")
        return False
    original = getattr(pool, "_ingest_worker_frames", None)
    insert = getattr(pool, "_insert_loaded_model", None)
    registry = getattr(pool, "_WORKER_PATCHERS", None)
    if not callable(original) or not callable(insert) or not isinstance(registry, dict):
        print("[SAM3DBody] VRAM patch skipped: comfy-env internals differ from 0.4")
        return False
    if getattr(original, "_sam3d_relist", False):
        return True

    def _ingest_worker_frames(env_dir, worker, generation):
        original(env_dir, worker, generation)
        try:
            for p in list(registry.get(str(env_dir), {}).values()):
                if p.model.model_loaded_weight_memory <= 0:
                    continue
                if any(lm.model is p for lm in mm.current_loaded_models):
                    continue
                insert(p)
                print(f"[SAM3DBody] VRAM: {getattr(p, '_model_id', '?')} is back on the GPU; "
                      f"listed with ComfyUI again")
        except Exception as exc:
            log.warning("relisting models failed: %s", exc)

    _ingest_worker_frames._sam3d_relist = True
    pool._ingest_worker_frames = _ingest_worker_frames
    return True
