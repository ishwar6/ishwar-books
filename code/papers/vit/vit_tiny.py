"""A very small ViT for the experiments that train (Parts 5.3 and 5.5), and the Imagenette pictures in memory."""
import glob, os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

ROOT = os.path.expanduser('~/.cache/papers/imagenette/imagenette2-160')
CACHE = os.path.expanduser('~/.cache/papers/imagenette/small96.pt')
DEV = 'mps' if torch.backends.mps.is_available() else 'cpu'


def pictures(size=96):
    """(train pictures, labels, validation pictures, labels), bytes, cut to a square"""
    if os.path.exists(CACHE): return torch.load(CACHE)
    out = []
    for part in ('train', 'val'):
        X, y = [], []
        for k, w in enumerate(sorted(d for d in os.listdir(f'{ROOT}/{part}') if d[0] == 'n')):
            for f in sorted(glob.glob(f'{ROOT}/{part}/{w}/*.JPEG')):
                im = Image.open(f).convert('RGB'); s = min(im.size); l, t = (im.width - s) // 2, (im.height - s) // 2
                X.append(torch.from_numpy(np.asarray(im.crop((l, t, l + s, t + s)).resize((size, size), Image.BICUBIC)).copy()).permute(2, 0, 1)); y.append(k)
        out += [torch.stack(X), torch.tensor(y)]
    torch.save(tuple(out), CACHE)
    return tuple(out)


def patches(x, P=12):
    """(B, 3, S, S) -> (B, N, 3 P P)"""
    B, _, S, _ = x.shape
    return x.reshape(B, 3, S // P, P, S // P, P).permute(0, 2, 4, 1, 3, 5).reshape(B, -1, 3 * P * P)


class Block(nn.Module):
    def __init__(s, D, heads):
        super().__init__(); s.a, s.b, s.h = nn.LayerNorm(D), nn.LayerNorm(D), heads
        s.qkv, s.out, s.mlp = nn.Linear(D, 3 * D), nn.Linear(D, D), nn.Sequential(nn.Linear(D, 4 * D), nn.GELU(), nn.Linear(4 * D, D))

    def forward(s, x):
        B, N, D = x.shape
        q, k, v = s.qkv(s.a(x)).reshape(B, N, 3, s.h, D // s.h).permute(2, 0, 3, 1, 4)
        x = x + s.out(F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(B, N, D))
        return x + s.mlp(s.b(x))


class Tiny(nn.Module):
    """Equations 1 to 4 of the paper, small: 64 patches of 12 x 12 pixels, D = 192, 6 layers, 3 heads"""
    def __init__(s, D=192, L=6, heads=3, P=12, N=64, classes=10):
        super().__init__(); s.P = P
        s.embed, s.cls, s.pos = nn.Linear(3 * P * P, D), nn.Parameter(torch.zeros(1, 1, D)), nn.Parameter(torch.randn(1, N + 1, D) * 0.02)
        s.blocks, s.norm, s.head = nn.Sequential(*[Block(D, heads) for _ in range(L)]), nn.LayerNorm(D), nn.Linear(D, classes)
        nn.init.zeros_(s.head.weight); nn.init.zeros_(s.head.bias)

    def body(s, e):
        """e: patch embeddings -> all tokens after the last layer"""
        return s.norm(s.blocks(torch.cat([s.cls.expand(len(e), -1, -1), e], 1) + s.pos))

    def forward(s, x): return s.head(s.body(s.embed(patches(x, s.P)))[:, 0])


def whole(t, P=12):
    """the way back: (B, N, 3 P P) -> (B, 3, S, S)"""
    B, N, _ = t.shape; n = int(N ** 0.5)
    return t.reshape(B, n, n, 3, P, P).permute(0, 3, 1, 4, 2, 5).reshape(B, 3, n * P, n * P)


def ready(b, train):
    """bytes -> numbers from -1 to 1 on the device; in training a random mirror and a random shift of up to 8 pixels"""
    x = b.to(DEV).float() / 127.5 - 1
    if train:
        if torch.rand(1) < 0.5: x = x.flip(-1)
        x = torch.roll(x, tuple(torch.randint(-8, 9, (2,)).tolist()), (2, 3))
    return x
