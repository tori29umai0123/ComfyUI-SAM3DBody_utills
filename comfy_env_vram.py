"""Keep ComfyUI's VRAM bookkeeping right around isolated models (comfy-env 0.3).

comfy-env 0.3 registers every model its worker puts on CUDA with ComfyUI's memory manager,
so "Unload models" / /free / a big Qwen load moves them to the CPU inside the worker. That
part works: the pack's ~3.5 GB really is released. Nothing moved them back, though: the
pack's nodes keep their own model cache, so the next run failed with "Input type
(torch.cuda.HalfTensor) and weight type (torch.HalfTensor) should be the same". And moving
them back through comfy-env's own command runs outside torch.inference_mode, which breaks
the next forward ("Inference tensors do not track version counter").

So the move back is done by the pack itself, inside the node call (process.ensure_on_device),
and this patch does the ComfyUI side of it, before and after each call:
  before  ask ComfyUI to free room for the offloaded models (it evicts Qwen etc. first);
  after   record them as loaded again, so ComfyUI counts them and can offload them again.
It patches the worker class, so it covers every comfy-env pack (DepthAnythingV3 too).
"""

import logging
import weakref

log = logging.getLogger("comfy_env_vram")


def _offloaded_patchers(worker):
    from comfy_env.isolation import wrap

    out = []
    for patchers in list(wrap._WORKER_PATCHERS.values()):
        for p in list(patchers.values()):
            if p._worker is worker and p.model.device != p.load_device:
                out.append(p)
    return out


def _mark_loaded(mm, patchers):
    """The pack moved them back itself; tell ComfyUI, without sending any command."""
    for p in patchers:
        p.model.device = p.load_device
        p.model.model_loaded_weight_memory = p.size
        if any(lm.model is p for lm in mm.current_loaded_models):
            continue
        lm = mm.LoadedModel(p)
        lm.currently_used = True
        lm.real_model = weakref.ref(p.model)
        lm.model_finalizer = weakref.finalize(p.model, mm.cleanup_models)
        lm.model_finalizer.atexit = False
        mm.current_loaded_models.insert(0, lm)


def install():
    try:
        import comfy.model_management as mm
        from comfy_env.isolation.workers.subprocess import SubprocessWorker
        from comfy_env.isolation import wrap  # noqa: F401  (the patcher registry lives here)
    except Exception as exc:  # another comfy-env layout: leave it alone
        print(f"[SAM3DBody] VRAM patch skipped: {exc}")
        return False
    if getattr(SubprocessWorker.call_method, "_reloads_models", False):
        return True
    original = SubprocessWorker.call_method

    def call_method(self, *args, **kwargs):
        back = []
        try:
            back = _offloaded_patchers(self)
            if back:
                size = sum(p.size for p in back)
                print(f"[SAM3DBody] VRAM: {len(back)} offloaded model(s) "
                      f"({size / 2**20:.0f} MB) of {getattr(self, 'name', '?')} may come "
                      f"back to the GPU; freeing room first")
                mm.free_memory(size * 1.1 + mm.minimum_inference_memory(),
                               mm.get_torch_device())
        except Exception as exc:
            log.warning("freeing room before call failed: %s", exc)
        result = original(self, *args, **kwargs)
        if back:
            # counted as loaded even if this node did not need them: over-counting only makes
            # ComfyUI free a little more, under-counting is what runs out of VRAM
            try:
                _mark_loaded(mm, back)
            except Exception as exc:
                log.warning("bookkeeping after call failed: %s", exc)
        return result

    call_method._reloads_models = True
    SubprocessWorker.call_method = call_method
    return True
