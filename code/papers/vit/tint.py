"""A small colour ramp (dark blue to yellow) for heatmap pictures, and a helper that saves them."""
import os
import numpy as np
from PIL import Image
IMG = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..', 'public', 'img', 'papers', 'vit')
RAMP = np.array([[68, 1, 84], [59, 82, 139], [33, 145, 140], [94, 201, 98], [253, 231, 37]], dtype=np.float32)


def colour(v):
    """v in 0..1, any shape -> RGB bytes"""
    v = np.clip(np.asarray(v, dtype=np.float32), 0, 1) * (len(RAMP) - 1)
    i = np.clip(np.floor(v).astype(int), 0, len(RAMP) - 2)
    f = (v - i)[..., None]
    return (RAMP[i] * (1 - f) + RAMP[i + 1] * f).astype(np.uint8)


def tiles(pics, cols, gap=4, bg=255):
    """Pictures of one size -> one sheet, row by row"""
    h, w, _ = pics[0].shape
    rows = (len(pics) + cols - 1) // cols
    out = np.full((rows * (h + gap) - gap, cols * (w + gap) - gap, 3), bg, np.uint8)
    for k, p in enumerate(pics):
        r, c = divmod(k, cols)
        out[r * (h + gap):r * (h + gap) + h, c * (w + gap):c * (w + gap) + w] = p
    return out


def put(a, name):
    im = Image.fromarray(a); im.save(os.path.join(IMG, name), optimize=True)
    return f'{name} ({im.width} x {im.height})'
