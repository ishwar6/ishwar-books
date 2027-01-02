"""SIGReg (Balestriero and LeCun, 2511.08544) written by us from its formula. Shown on the page jepa-sigreg."""
import math
import torch
import torch.nn.functional as F


def epps_pulley(x, t_max=3.0, points=17):
    """x: (n, slices), one column for each shadow. Returns one number for each shadow."""
    t = torch.linspace(0, t_max, points)
    bell = torch.exp(-t ** 2 / 2)                       # the average arrow of a Gaussian: it lies on the axis
    angle = x[:, :, None] * t                           # each point turns its arrow by t * x
    right, up = angle.cos().mean(0), angle.sin().mean(0)
    gap = (right - bell) ** 2 + up ** 2                 # squared distance between the two average arrows
    return 2 * len(x) * torch.trapezoid(gap * bell, t, dim=1)    # 2: negative t gives the same gap


def sigreg(z, slices=256):
    a = F.normalize(torch.randn(z.shape[1], slices), dim=0)      # random directions of length 1
    return epps_pulley(z @ a).mean()

def exact(s):      # closed form for a projected cloud N(0, s^2), divided by n
    return math.sqrt(2 * math.pi) * (1 / math.sqrt(1 + 2 * s * s) - 2 / math.sqrt(2 + s * s) + 1 / math.sqrt(3))
