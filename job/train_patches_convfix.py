"""Control arm: only fill in the missing `causal_conv1d` kernel, nothing else.

transformers logs that Qwen3.5's linear-attention layers fall back to a slow reference convolution when the
causal_conv1d package is absent. This uses flash-linear-attention's fused kernel for the same operation.
"""
import torch
from fla.modules.convolution import causal_conv1d
from transformers.models.qwen3_5 import modeling_qwen3_5 as m


def causal_conv1d_fn(x, weight, bias=None, activation=None, seq_idx=None):
    if seq_idx is not None:
        raise NotImplementedError('packed seq_idx is not supported here')
    # transformers: x [B, D, T]; fla: [B, T, D]
    out = causal_conv1d(x=x.transpose(1, 2).contiguous(), weight=weight, bias=bias, activation=activation)
    out = out[0] if isinstance(out, (tuple, list)) else out
    return out.transpose(1, 2)


def check(dim=64, t=128, width=4, tol=1e-4):
    """Run on the GPU once before timing: the fast kernel must match the reference output and gradient."""
    torch.manual_seed(0)
    conv = torch.nn.Conv1d(dim, dim, width, groups=dim, padding=width - 1, bias=False).cuda()
    x = torch.randn(2, dim, t, device='cuda', requires_grad=True)
    ref = torch.nn.functional.silu(conv(x)[:, :, :t])
    g_ref, = torch.autograd.grad(ref.square().sum(), x)
    new = causal_conv1d_fn(x, conv.weight.squeeze(1), None, 'silu')
    g_new, = torch.autograd.grad(new.square().sum(), x)
    err = max((ref - new).abs().max().item(), (g_ref - g_new).abs().max().item())
    assert err < tol, f'fused convolution differs from the reference: {err}'
    print(f'convfix check ok, max error {err:.2e}')


m.causal_conv1d_fn = causal_conv1d_fn
if __name__ == '__main__':
    check()
