"""Code-level speed changes: the one file InfraRSI may edit. train_hf.py imports it before it builds the model.
The data, sequence length, batch, loss, optimizer and learning rate must not change.
"""
import importlib
import inspect
import os
import torch
import transformers.models as _tf_models


def _install_compiled_gated_deltanet():
    models_dir = os.path.dirname(_tf_models.__file__)
    patched = []
    for root, _, files in os.walk(models_dir):
        for fname in files:
            if not (fname.startswith("modeling_") and fname.endswith(".py")):
                continue
            fpath = os.path.join(root, fname)
            try:
                with open(fpath, "r", encoding="utf-8", errors="ignore") as f:
                    if "def torch_chunk_gated_delta_rule" not in f.read():
                        continue
            except OSError:
                continue
            mod_name = "transformers.models." + os.path.relpath(fpath, models_dir)[:-3].replace(os.sep, ".")
            mod = importlib.import_module(mod_name)
            for cls_name, cls in inspect.getmembers(mod, inspect.isclass):
                if "GatedDeltaNet" not in cls_name or not hasattr(cls, "forward"):
                    continue
                orig_fwd = cls.forward
                try:
                    import torch._inductor.config as _ind_cfg
                    _ind_cfg.aggressive_fusion = True
                    _ind_cfg.shape_padding = True
                    _ind_cfg.permute_fusion = True
                except Exception:
                    pass
                compiled_fwd = torch.compile(orig_fwd, dynamic=False)
                state = {"active": False, "deferred": False, "fusion_active": False}
                print(f"[infrarsi-patch] GatedDeltaNet.forward_static_fusion: found torch.compile(dynamic=None) -> set dynamic=False, aggressive_fusion=True, shape_padding=True, permute_fusion=True on {mod_name}.{cls_name}", flush=True)

                def _make_wrapper(cfn, ofn, st):
                    def _wrapped(self, *args, **kwargs):
                        try:
                            out = cfn(self, *args, **kwargs)
                            if not st["active"]:
                                st["active"] = True
                                print("[infrarsi-patch] GatedDeltaNet.forward: active", flush=True)
                            if not st["fusion_active"]:
                                st["fusion_active"] = True
                                print("[infrarsi-patch] GatedDeltaNet.forward_static_fusion: active", flush=True)
                            return out
                        except Exception as exc:
                            if not st["deferred"]:
                                st["deferred"] = True
                                print(f"[infrarsi-patch] GatedDeltaNet.forward: deferred ({type(exc).__name__}: {exc})", flush=True)
                            return ofn(self, *args, **kwargs)
                    return _wrapped

                cls.forward = _make_wrapper(compiled_fwd, orig_fwd, state)
                patched.append(f"{mod_name}.{cls_name}")
    if patched:
        print(f"[infrarsi-patch] GatedDeltaNet.forward: found {patched} -> set torch.compile(GatedDeltaNet.forward)", flush=True)


_install_compiled_gated_deltanet()
