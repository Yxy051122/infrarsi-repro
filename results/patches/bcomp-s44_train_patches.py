"""Code-level speed changes: compile GatedDeltaNet, RMSNormGated, Attention, and non-Liger MLP submodules with dynamic=False."""
import torch
from transformers import PreTrainedModel

_SITE = "gdn_attn_mlp_max_autotune"
_orig_from_pretrained = PreTrainedModel.from_pretrained.__func__
_active_logged = False


@classmethod
def _patched_from_pretrained(cls, *args, **kwargs):
    model = _orig_from_pretrained(cls, *args, **kwargs)
    patched = 0
    patched_extra = 0
    for name, mod in model.named_modules():
        cls_name = type(mod).__name__
        is_gdn = "GatedDeltaNet" in cls_name or "RMSNormGated" in cls_name
        is_extra = ("Attention" in cls_name or "MLP" in cls_name) and "Liger" not in cls_name
        if is_gdn or is_extra:
            compiled_fwd = torch.compile(mod.forward, dynamic=False, mode="max-autotune-no-cudagraphs")
            if is_extra:
                def _make_wrapper(cf):
                    def _wrapped(*f_args, **f_kwargs):
                        global _active_logged
                        out = cf(*f_args, **f_kwargs)
                        if not _active_logged:
                            _active_logged = True
                            print(f"[infrarsi-patch] {_SITE}: active", flush=True)
                        return out
                    return _wrapped
                mod.forward = _make_wrapper(compiled_fwd)
                patched_extra += 1
            else:
                mod.forward = compiled_fwd
            patched += 1
    print(
        f"[infrarsi-patch] {_SITE}: found {patched_extra} Attention/MLP (+{patched - patched_extra} GDN/RMSNormGated) -> set torch.compile(dynamic=False, mode=max-autotune-no-cudagraphs)",
        flush=True,
    )
    return model


PreTrainedModel.from_pretrained = _patched_from_pretrained

_OPT_SITE = "adamw_fused_enable"
_orig_adamw_init = torch.optim.AdamW.__init__
_opt_active_logged = False


def _patched_adamw_init(self, params, *args, **kwargs):
    orig_fused = kwargs.get("fused", None)
    if not orig_fused and torch.cuda.is_available():
        kwargs["fused"] = True
        kwargs["foreach"] = False
    print(f"[infrarsi-patch] {_OPT_SITE}: found AdamW(fused={orig_fused}) -> set fused={kwargs.get('fused')}", flush=True)
    _orig_adamw_init(self, params, *args, **kwargs)
    orig_step = self.step

    def _wrapped_step(*s_args, **s_kwargs):
        global _opt_active_logged
        out = orig_step(*s_args, **s_kwargs)
        if not _opt_active_logged:
            _opt_active_logged = True
            print(f"[infrarsi-patch] {_OPT_SITE}: active", flush=True)
        return out

    self.step = _wrapped_step


torch.optim.AdamW.__init__ = _patched_adamw_init
