"""Part 12: is the way from FP4 to FP8 free of loss? First we list all numbers of both formats and find the limit. Then we look at the real weights
of Qwen2.5-0.5B (only its feed-forward matrices, published as BF16): a scale for each strip of 32 weights, and one scale for each FP8 block of 128 x 128.
Scales are powers of two, as in MXFP4. Our choice: the smallest one that keeps every size at 6 or below. First run: hf download Qwen/Qwen2.5-0.5B"""
import math
import torch
from safetensors.torch import load_file
from huggingface_hub import snapshot_download
from common import Log, save

FP4 = [0, .5, 1, 1.5, 2, 3, 4, 6]                                                                  # E2M1, the positive half
FP8 = sorted({m / 8 * 2.0 ** -6 for m in range(8)} | {(1 + m / 8) * 2.0 ** (e - 7) for e in range(1, 16) for m in range(8) if not (e == 15 and m == 7)})      # E4M3


def fits(steps):
    """Can one FP8 block hold strips whose scales differ by 2^steps?"""
    S = set(FP8); return any(all(v * 2.0 ** (k + s) in S for v in FP4 for s in range(steps + 1)) for k in range(-20, 10))


def quantize(w):
    """The nearest FP4 numbers of each strip of 32 weights, and the exponent of its scale."""
    x = w.view(-1, 32); k = torch.ceil(torch.log2(x.abs().amax(1).clamp(min=1e-30) / 6)); g = torch.tensor(FP4, dtype=torch.float64); mid = (g[1:] + g[:-1]) / 2
    y = x / 2.0 ** k[:, None]; return g[torch.bucketize(y.abs(), mid)] * y.sign(), k


if __name__ == '__main__':
    log = Log('v4_part12_fp4'); log('FP4, above zero:', FP4[1:]); log(f'FP8: {len(FP8) - 1} numbers above zero, from {FP8[1]:.5f} to {FP8[-1]:.0f}')
    top = max(s for s in range(40) if fits(s)); log(f'FP4 fits into FP8 without loss while the largest scale in a block is at most 2^{top} = {2 ** top:,} times the smallest')
    d = snapshot_download('Qwen/Qwen2.5-0.5B', local_files_only=True); W = load_file(f'{d}/model.safetensors'); n = ok = 0; worst, err, tot, exact = 0, 0.0, 0.0, True; F8 = torch.tensor(FP8, dtype=torch.float64)
    for name, w in W.items():
        if w.ndim != 2 or 'mlp' not in name: continue
        w = w.double()[:w.shape[0] // 128 * 128, :w.shape[1] // 128 * 128]; q, k = quantize(w); r = q * 2.0 ** k[:, None]; err += ((r.view_as(w) - w) ** 2).sum().item(); tot += (w ** 2).sum().item()
        K = k.view(w.shape[0] // 128, 128, w.shape[1] // 128, 4).permute(0, 2, 1, 3).flatten(2); gap = (K.amax(-1) - K.amin(-1)); n += gap.numel(); ok += (gap <= top).sum().item(); worst = max(worst, int(gap.max()))
        s = K.amax(-1).repeat_interleave(128, 0).repeat_interleave(128, 1) - 6; v = (r.view_as(w) / 2.0 ** s).abs(); exact &= bool((F8[torch.searchsorted(F8, v).clamp(max=len(F8) - 1)] == v).all())
    log(f'real weights: {n:,} blocks. Largest ratio of two scales: 2^{worst} = {2 ** worst}. Blocks inside the limit: {ok / n:.0%}'); log(f'every FP4 weight is found again in FP8: {exact}')
    log(f'but rounding the BF16 weights to FP4 costs: relative RMS error {math.sqrt(err / tot):.1%}'); save('v4_part12_fp4', {'top': top, 'blocks': n, 'worst': worst, 'ok': ok / n, 'exact': exact, 'err': math.sqrt(err / tot), 'min8': FP8[1], 'max8': FP8[-1], 'n8': len(FP8) - 1})
