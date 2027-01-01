"""State-space models and their relatives: every claim of the page, checked on small numbers.
Writes results/part4_ssm.json.   usage: python part4_ssm.py"""
import json, math
import torch
import torch.nn.functional as F

torch.manual_seed(0)
torch.set_default_dtype(torch.float64)
OUT = {}

# 1. x' = a x + b u with one number, and the three ways to make a step of it
a, b = -0.5, 1.0
u = [4.0, 0.0, 0.0, 2.0]
exact = lambda d: (math.exp(d * a), (math.exp(d * a) - 1) / a * b)                 # zero-order hold: u stands still during the step
bilinear = lambda d: ((1 + d * a / 2) / (1 - d * a / 2), d * b / (1 - d * a / 2))  # S4
euler = lambda d: (math.exp(d * a), d * b)                                         # the code of Mamba-1 and Mamba-2
def run(A, B, u):
    x, xs = 0.0, []
    for s in u: x = A * x + B * s; xs.append(x)
    return xs
OUT['steps'] = {}
for d in (1.0, 0.1):
    for name, f in (('exact', exact), ('bilinear', bilinear), ('exponential-Euler', euler)):
        A, B = f(d)
        OUT['steps'][f'{name}, step {d}'] = {'A': A, 'B': B, 'states': run(A, B, u)}
        print('1. step %.1f, %-17s: A = %.4f, B = %.4f, states' % (d, name, A, B), [round(x, 3) for x in run(A, B, u)])

# 2. a diagonal S4-style layer: the recurrence and the convolution give the same output
N, T = 16, 512
lam = -torch.rand(N) * 0.5 - 0.01; B = torch.randn(N); C = torch.randn(N)
Ad, Bd = torch.exp(0.1 * lam), (torch.exp(0.1 * lam) - 1) / lam * B
u = torch.randn(T)
x, y_rec = torch.zeros(N), []
for t in range(T): x = Ad * x + Bd * u[t]; y_rec.append(C @ x)
K = ((C * Bd)[None] * Ad[None] ** torch.arange(T)[:, None]).sum(-1)                # K = (CB, CAB, CA^2B, ...)
y_fft = torch.fft.irfft(torch.fft.rfft(K, 2 * T) * torch.fft.rfft(u, 2 * T), 2 * T)[:T]
OUT['s4_convolution'] = {'N': N, 'T': T, 'max_diff': (torch.stack(y_rec) - y_fft).abs().max().item()}
print('2. recurrence against one FFT convolution, %d steps: max |diff| = %.1e' % (T, OUT['s4_convolution']['max_diff']))

# 3. theorem 1 of the Mamba paper: N = 1, A = -1, B = 1, step = softplus(z) gives the gated average h = (1 - g) h + g x, g = sigmoid(z)
z, xs = torch.randn(64), torch.randn(64)
h1 = h2 = torch.tensor(0.0); worst = 0.0
for zt, xt in zip(z, xs):
    d = F.softplus(zt); h1 = torch.exp(-d) * h1 + (1 - torch.exp(-d)) * xt
    g = torch.sigmoid(zt); h2 = (1 - g) * h2 + g * xt
    worst = max(worst, (h1 - h2).abs().item())
OUT['mamba_theorem1'] = {'max_diff': worst}
print('3. a selective state of one number against a gated average: max |diff| = %.1e' % worst)

# 4. Mamba-2 is linear attention with a decay: a recurrence over S, and a masked grid of scores
T, N, P = 200, 16, 8
q, k, v = torch.randn(T, N), torch.randn(T, N), torch.randn(T, P)                  # C_t, B_t and the inputs of one head
alpha = torch.exp(-F.softplus(torch.randn(T) - 2)); gamma = torch.rand(T)
S, y1 = torch.zeros(P, N), []
for t in range(T): S = alpha[t] * S + gamma[t] * torch.outer(v[t], k[t]); y1.append(S @ q[t])
c = alpha.log().cumsum(0)
M = torch.exp(c[:, None] - c[None]).tril()
y2 = ((q @ k.T) * M) @ (gamma[:, None] * v)
OUT['mamba2_is_attention'] = {'T': T, 'max_diff': (torch.stack(y1) - y2).abs().max().item()}
print('4. Mamba-2 as a recurrence against a grid of scores times a decay: max |diff| = %.1e' % OUT['mamba2_is_attention']['max_diff'])
fixed = 0.9
S, y3 = torch.zeros(P, N), []
for t in range(T): S = fixed * S + torch.outer(v[t], k[t]); y3.append(S @ q[t])
D = torch.tril(fixed ** (torch.arange(T)[:, None] - torch.arange(T)[None]).clamp(min=0).double())
OUT['retnet'] = {'gamma': fixed, 'max_diff': (torch.stack(y3) - ((q @ k.T) * D) @ v).abs().max().item()}
print('   RetNet, the same with one fixed decay %.1f: max |diff| = %.1e' % (fixed, OUT['retnet']['max_diff']))

# 5. test-time training: batch gradient descent gives plain adding, online gradient descent gives the delta rule
W_batch, W_online = torch.zeros(P, N), torch.zeros(P, N)
S_add, S_delta, kn = torch.zeros(P, N), torch.zeros(P, N), F.normalize(k, dim=-1)
for t in range(T):
    grad = lambda W: 2 * torch.outer(W @ kn[t] - v[t], kn[t])                      # slope of |W k - v|^2
    W_batch = W_batch - 0.5 * grad(torch.zeros(P, N))                              # every slope is taken at W = 0
    W_online = W_online - 0.5 * grad(W_online)                                     # every slope is taken at the memory of now
    S_add = S_add + torch.outer(v[t], kn[t]); S_delta = S_delta + torch.outer(v[t] - S_delta @ kn[t], kn[t])
OUT['ttt'] = {'batch_vs_adding': (W_batch - S_add).abs().max().item(), 'online_vs_delta': (W_online - S_delta).abs().max().item()}
print('5. TTT with slopes at the start against adding: %.1e; with fresh slopes against the delta rule: %.1e' % (OUT['ttt']['batch_vs_adding'], OUT['ttt']['online_vs_delta']))

# 6. one fact, then silence, through every write rule (one key of length 1, one value channel): the numbers of the table on the page
def story(rule):
    """value 4 is written, then value 10 for the same key. Every gate 0.5, every writing strength 0.5."""
    s, m = 0.0, 0.0
    for val in (4.0, 10.0):
        if rule == 'add': s = s + val
        if rule == 'decay': s = 0.5 * s + val
        if rule == 'delta': s = s + 0.5 * (val - s)
        if rule == 'gated delta': s = 0.5 * s; s = s + 0.5 * (val - s)
        if rule == 'titans': m = 0.5 * m - 0.5 * (s - val); s = 0.5 * s + m        # slope of (s - val)^2 / 2, momentum 0.5
        if rule == 'rwkv7': s = s * (0.5 - 0.5) + val                               # decay w = 0.5, removal a = 0.5, then the full value
    return s
OUT['story'] = {r: story(r) for r in ('add', 'decay', 'delta', 'gated delta', 'rwkv7', 'titans')}
print('6. write 4, then 10, for the same key, every gate and strength 0.5:', OUT['story'])

# 7. Mamba-3: a rotation keeps a parity that no positive decay can keep
bits = torch.randint(0, 2, (200,)); h = torch.tensor([1.0, 0.0]); ok = 0; par = 0
for bt in bits:
    th = math.pi * bt.item(); R = torch.tensor([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]])
    h = R @ h; par ^= bt.item(); ok += int((h[0] < 0).item() == bool(par))
OUT['parity'] = {'bits': 200, 'right': ok}
print('7. parity of 200 random bits with a state that turns half a circle at every 1: %d of 200 right' % ok)

# 8. Performer: how close is the average over m random directions to exp(x . y)?  And what does Linformer need to store?
def performer(m, trials=400, d=16, scale=0.5):
    err = []
    for _ in range(trials):
        x, y = scale * F.normalize(torch.randn(2, d), dim=-1) * 2
        w = torch.randn(m, d)
        est = (torch.exp(w @ x - x @ x / 2) * torch.exp(w @ y - y @ y / 2)).mean()
        err.append((est / torch.exp(x @ y) - 1).square())
    return math.sqrt(torch.stack(err).mean())
OUT['performer'] = {m: performer(m) for m in (16, 64, 256, 1024, 4096)}
print('8. Performer, keys and queries of length 1 in 16 dimensions, typical relative error of exp(x.y):', {m: round(e, 3) for m, e in OUT['performer'].items()})
json.dump(OUT, open('results/part4_ssm.json', 'w'), indent=1)
