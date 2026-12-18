"""Code-level speed changes: the one file InfraRSI may edit. train_hf.py imports it before it builds the model.
The data, sequence length, batch, loss, optimizer and learning rate must not change.
"""
import torch
import torch.utils.checkpoint as _ckpt_mod

_orig_checkpoint = _ckpt_mod.checkpoint
_CKPT_KWARGS = {"use_reentrant", "preserve_rng_state", "context_fn", "determinism_check", "debug"}
_call_idx = 0
_logged_active = False


def _selective_checkpoint(function, *args, **kwargs):
    global _call_idx, _logged_active
    if not torch.is_grad_enabled():
        fn_kwargs = {k: v for k, v in kwargs.items() if k not in _CKPT_KWARGS}
        return function(*args, **fn_kwargs)
    idx = _call_idx
    _call_idx += 1
    if idx % 5 not in (1, 3):
        fn_kwargs = {k: v for k, v in kwargs.items() if k not in _CKPT_KWARGS}
        out = function(*args, **fn_kwargs)
        if not _logged_active:
            _logged_active = True
            print("[infrarsi-patch] torch.utils.checkpoint.checkpoint: active", flush=True)
        return out
    return _orig_checkpoint(function, *args, **kwargs)


_ckpt_mod.checkpoint = _selective_checkpoint
print(
    "[infrarsi-patch] torch.utils.checkpoint.checkpoint: found checkpoint -> set selective_40pct_checkpoint",
    flush=True,
)

import transformers.modeling_utils as _tmu

_orig_from_pretrained = _tmu.PreTrainedModel.from_pretrained
_rmsnorm_logged_active = False


@classmethod
def _patched_from_pretrained(cls, *args, **kwargs):
    model = _orig_from_pretrained.__func__(cls, *args, **kwargs)
    count = 0
    for mod in model.modules():
        if "rmsnorm" in type(mod).__name__.lower():
            orig_fwd = mod.forward
            compiled_fwd = torch.compile(orig_fwd)
            def _make_wrap(fn):
                def _wrap(*a, **kw):
                    global _rmsnorm_logged_active
                    out = fn(*a, **kw)
                    if not _rmsnorm_logged_active:
                        _rmsnorm_logged_active = True
                        print("[infrarsi-patch] PreTrainedModel.from_pretrained.rmsnorm_compile: active", flush=True)
                    return out
                return _wrap
            mod.forward = _make_wrap(compiled_fwd)
            count += 1
    print(
        f"[infrarsi-patch] PreTrainedModel.from_pretrained.rmsnorm_compile: found {count} RMSNorm -> set torch.compile",
        flush=True,
    )
    return model


_tmu.PreTrainedModel.from_pretrained = _patched_from_pretrained
