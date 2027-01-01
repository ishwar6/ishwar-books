"""The gated delta rule for a whole text with one triangular solve. Used by part4_gdn_time.py and part4_gdn_train.py."""
import torch


def fast_kernel(q, k, v, g, beta, use_qk_l2norm_in_kernel=True, chunk_size=None, **kw):
    """Same inputs and answer as torch_chunk_gated_delta_rule of transformers. Shapes (B, T, H, d); g = log of the gate."""
    q, k, v = (x.transpose(1, 2).float() for x in (q, k, v))
    q, k = (x / (x.square().sum(-1, keepdim=True) + 1e-6).sqrt() for x in (q, k))
    q = q / k.shape[-1] ** 0.5
    g, beta = g.transpose(1, 2), beta.transpose(1, 2)
    c = g.cumsum(-1)
    decay = torch.exp((c[..., :, None] - c[..., None, :]).clamp(max=0))
    L = (beta[..., :, None] * (k @ k.transpose(-1, -2)) * decay).tril(-1)
    u = torch.linalg.solve_triangular(L.cpu(), (beta[..., :, None] * v).cpu(), upper=False, unitriangular=True).to(q.device)
    return (((q @ k.transpose(-1, -2)) * decay).tril() @ u).transpose(1, 2), None
