"""The only file that changes when we swap optimizers.

`classify_params` puts every parameter into exactly one of three buckets, and
`build_optimizer` decides which update rule each bucket gets. train.py only
ever calls `optimizer.zero_grad()` and `optimizer.step()`, and scales each
param group's lr by the shared schedule (lr = base_lr * schedule(step)).
"""
import torch


def classify_params(model):
    """name -> bucket. Buckets:
      embed  : token + position embedding tables (token table is also the output layer)
      hidden : 2-D weight matrices inside the Transformer blocks (attention + MLP)
      other  : LayerNorm gains and biases
    """
    buckets = {}
    for name, p in model.named_parameters():
        if name.startswith(("wte.", "wpe.")):
            buckets[name] = "embed"
        elif p.ndim == 2 and name.startswith("blocks."):
            buckets[name] = "hidden"
        else:
            buckets[name] = "other"
    return buckets


def build_adamw(model, lr, weight_decay, beta1=0.9, beta2=0.95, eps=1e-8):
    """torch.optim.AdamW on every parameter.

    Per scalar weight w with gradient g, at step t (lr already scheduled):
        m = beta1*m + (1-beta1)*g                 running mean of g
        v = beta2*v + (1-beta2)*g*g               running mean of g^2
        w = w - lr*weight_decay*w                 decoupled weight decay
        w = w - lr * (m/(1-beta1^t)) / (sqrt(v/(1-beta2^t)) + eps)
    Weight decay applies to embed + hidden matrices, not to LayerNorm params.
    """
    buckets = classify_params(model)
    params = dict(model.named_parameters())
    decay = [params[n] for n, b in buckets.items() if b in ("embed", "hidden")]
    no_decay = [params[n] for n, b in buckets.items() if b == "other"]
    groups = [
        {"params": decay, "weight_decay": weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]
    return torch.optim.AdamW(groups, lr=lr, betas=(beta1, beta2), eps=eps)


# Polar Express (arXiv 2505.16932, Appendix A): a different polynomial at each step,
# each chosen to be the best possible for the singular values left by the step
# before. All but the last listed are divided by a 1.01 safety margin.
_PE = [(8.28721201814563, -23.595886519098837, 17.300387312530933),
       (4.107059111542203, -2.9478499167379106, 0.5448431082926601),
       (3.9486908534822946, -2.908902115962949, 0.5518191394370137),
       (3.3184196573706015, -2.488488024314874, 0.51004894012372),
       (2.300652019954817, -1.6689039845747493, 0.4188073119525673),
       (1.891301407787398, -1.2679958271945868, 0.37680408948524835),
       (1.8750014808534479, -1.2500016453999487, 0.3750001645474248),
       (1.875, -1.25, 0.375)]
POLAR_EXPRESS = [(a / 1.01, b / 1.01**3, c / 1.01**5) for a, b, c in _PE[:-1]] + [_PE[-1]]


def orthogonalize(G, steps=5, polar=False):
    """Newton-Schulz iteration from the Muon reference (zeropower_via_newtonschulz5).

    Write G = U S V^T (its SVD). The goal is roughly U V^T: same singular
    directions, every singular value pushed to about 1. Each iteration applies
    the odd polynomial s -> a*s + b*s^3 + c*s^5 to every singular value at once,
    using only matrix products. With Muon's fixed coefficients the values land in
    about [0.7, 1.2] after 5 steps, not exactly 1; the reference states that
    this does not hurt. polar=True uses the Polar Express coefficients instead
    (first 5 of POLAR_EXPRESS) and its normalization, which divides by 1.01 more.
    Difference from the references: float32 here, bfloat16 there.
    """
    X = G.mT if G.size(-2) > G.size(-1) else G          # work on the wide orientation
    X = X / (X.norm() * (1.01 if polar else 1) + 1e-7)  # Frobenius norm 1 => spectral norm <= 1
    coeffs = POLAR_EXPRESS[:steps] if polar else [(3.4445, -4.7750, 2.0315)] * steps
    for a, b, c in coeffs:
        A = X @ X.mT
        B = b * A + c * A @ A
        X = a * X + B @ X
    return X.mT if G.size(-2) > G.size(-1) else X


class InputStats:
    """Round 10: what each hidden matrix's inputs look like, for a data-aware Muon step.

    For a layer y = W x, C = mean of x x^T over the batch's token positions says which input
    directions are actually used. Plain Muon bounds the stretch of dW; this bounds the stretch of
    dW C^(1/2), i.e. how much the layer's OUTPUT can change on real inputs. Two forms:
      whiten: dW = orthogonalize(U P) P,  P = (C/c + damp*I)^(-1/2)   (steepest step under that bound)
      newton: dW = orthogonalize(U P),    P = (C/c + damp*I)^(-1)     (Newton-Muon, arXiv 2604.01472)
    with c = mean eigenvalue of C, so a perfectly round C gives P = I/sqrt(1+damp): plain Muon, rescaled.
    rot: control. P is rotated by a fixed random rotation: same eigenvalues, wrong directions.
    C is read every `every` steps from one training batch and blended 0.7 old + 0.3 new.
    By hand (whiten, damp 0): inputs 4x stronger along direction 1 than 2 -> C/c = diag(1.6, 0.4),
    P = diag(0.79, 1.58): the step along the busy direction shrinks, along the quiet one grows.
    """

    def __init__(self, model, weights, mode, damp, every=20, sub=0, left_pow=0.0, left_damp=0.1, left_rot=False):
        self.mode, self.damp, self.every, self.t, self.sub = mode, damp, every, 0, sub
        self.C, self.P, self.rot = {}, {}, {}
        # Round 15: the output side. G = mean of g g^T, g = gradient at the layer's output.
        # L = (G/mean eigenvalue + left_damp*I)^(-left_pow) multiplies the step from the left.
        self.left_pow, self.left_damp, self.left_rot, self.G, self.L = left_pow, left_damp, left_rot, {}, {}
        ids = {id(w) for w in weights}
        for mod in model.modules():
            if isinstance(mod, torch.nn.Linear) and id(mod.weight) in ids:
                mod.register_forward_pre_hook(self._hook)
                if left_pow:
                    mod.register_full_backward_hook(self._bhook)

    def _bhook(self, mod, grad_in, grad_out):
        if mod.training and self.t % self.every == 0:
            g = grad_out[0].detach().reshape(-1, grad_out[0].size(-1))
            if self.sub:
                g = g[:: max(1, g.size(0) // self.sub)]
            G = g.T @ g / g.size(0)
            k = id(mod.weight)
            self.G[k] = G if k not in self.G else self.G[k].lerp_(G, 0.3)

    def _hook(self, mod, args):
        if self.mode in ("mean", "meanrot"):
            # Round 11 (our own shortcut): model C as  mu mu^T + s2 * I  (one strong direction, the
            # inputs' mean, plus a round remainder). Then (C/c + damp I)^-1 needs no matrix inverse:
            #     U P  is proportional to  U - (U mu) mu^T / (c*a + |mu|^2),   a = s2/c + damp
            # By hand: mu = (2, 0), s2 = 1, damp = 0 -> c = (4 + 2)/2 = 3, a = 1/3, c*a = 1, so the
            # first column of U is multiplied by 1 - 4/5 = 0.2 and the second is left alone.
            if mod.training:
                x = args[0].detach().reshape(-1, args[0].size(-1))
                mu, c = x.mean(0), x.square().mean()
                k = id(mod.weight)
                if k not in self.C:
                    self.C[k] = [mu, c]
                else:
                    self.C[k][0].lerp_(mu, 0.1); self.C[k][1] = self.C[k][1].lerp(c, 0.1)
                mu, c = self.C[k]
                if self.mode == "meanrot":  # control: same length, a fixed random direction
                    if k not in self.rot:
                        g = torch.Generator().manual_seed(len(self.rot))
                        self.rot[k] = torch.nn.functional.normalize(torch.randn(mu.numel(), generator=g), dim=0).to(mu.device)
                    mu = self.rot[k] * mu.norm()
                m2 = mu.square().sum()
                a = (c - m2 / mu.numel()).clamp(min=0) / c + self.damp
                self.P[k] = (mu, 1.0 / (c * a + m2))
            return
        if mod.training and self.t % self.every == 0:
            x = args[0].detach().reshape(-1, args[0].size(-1))
            if self.sub:  # cheaper: a fixed-stride sample of the token positions
                x = x[:: max(1, x.size(0) // self.sub)]
            c = x.T @ x / x.size(0)
            k = id(mod.weight)
            self.C[k] = c if k not in self.C else self.C[k].lerp_(c, 0.3)

    def refresh(self):
        """Called once per optimizer step, after the forward pass that may have updated C."""
        if self.left_pow and self.t % self.every == 0:
            for k, G in self.G.items():
                c = G.cpu().double()
                lam, V = torch.linalg.eigh(c / c.diagonal().mean())
                if self.left_rot:  # control: same eigenvalues, wrong directions
                    if ("L", k) not in self.rot:
                        g = torch.Generator().manual_seed(1000 + len(self.rot))
                        self.rot[("L", k)] = torch.linalg.qr(torch.randn(c.shape, generator=g, dtype=torch.float64))[0]
                    V = self.rot[("L", k)] @ V
                self.L[k] = ((V * (lam.clamp(min=0) + self.left_damp).pow(-self.left_pow)) @ V.T).float().to(G.device)
        if self.mode not in ("mean", "meanrot") and self.t % self.every == 0:
            for k, C in self.C.items():
                if self.mode == "newton" and self.sub:  # cheap path: one float32 inverse, no eigenvectors
                    c = C.cpu()
                    c = c / c.diagonal().mean()
                    self.P[k] = torch.linalg.inv(c + self.damp * torch.eye(c.size(0))).to(C.device)
                    continue
                c = C.cpu().double()
                lam, V = torch.linalg.eigh(c / c.diagonal().mean())
                d = (lam.clamp(min=0) + self.damp).pow(-1.0 if self.mode == "newton" else -0.5)
                if self.mode == "rot":
                    if k not in self.rot:
                        g = torch.Generator().manual_seed(len(self.rot))
                        self.rot[k] = torch.linalg.qr(torch.randn(c.shape, generator=g, dtype=torch.float64))[0]
                    V = self.rot[k] @ V
                self.P[k] = ((V * d) @ V.T).float().to(C.device)
        self.t += 1


class Muon(torch.optim.Optimizer):
    """Muon for the "hidden" matrices, AdamW for everything else, in one optimizer.

    Reference: Keller Jordan et al., "Muon: An optimizer for hidden layers in
    neural networks" (2024), https://kellerjordan.github.io/posts/muon/ and
    https://github.com/KellerJordan/Muon (muon.py, SingleDeviceMuonWithAuxAdam).

    Muon rule for one weight matrix W with gradient G (lr already scheduled):
        M = beta*M + (1-beta)*G                  momentum, beta = 0.95
        U = (1-beta)*G + beta*M                  Nesterov look-ahead
        O = orthogonalize(U)                     all singular values -> about 1
        O = O * sqrt(max(1, rows/cols))          shape correction
        W = W*(1 - lr*weight_decay) - lr*O
    There is no per-weight division as in Adam. The gradient's overall size is
    thrown away; only its singular directions are kept.

    Two optional, independent switches (both off = plain Muon):

    row_norm, the idea of NorMuon (arXiv 2510.05491, Algorithm 1). After
    orthogonalizing, divide each row (one output neuron) by its running RMS:
        v = 0.95*v + 0.05*mean(O*O over columns);   O = O / sqrt(v)
    then rescale so ||O|| is what it was before. The paper rescales to a fixed
    0.2*sqrt(rows*cols) instead; ours keeps lr in plain Muon's units.

    fixed_norm, the idea of Muon Hyperball (arXiv 2606.16899, eq. 1). Each
    matrix keeps a constant Frobenius norm R and lr is the step as a fraction of R:
        W = R * unit(W - lr * R * unit(O)),  unit(X) = X / ||X||
    with no weight decay. R = sqrt(rows), the expected norm under the paper's
    init (std 1/sqrt(cols)); our smaller initial matrices are scaled up to it.
    """

    def __init__(self, param_groups, pairs=(), pair_shuffle=False, stats=None):
        super().__init__(param_groups, {})
        self.stats = stats
        self.pairs, self.pair_v, self.pair_perm = list(pairs), {}, {}
        if pair_shuffle:  # negative control: pair each neuron's input row with a random other neuron's output column
            gen = torch.Generator().manual_seed(0)
            self.pair_perm = {i: torch.randperm(a.size(0), generator=gen).to(a.device) for i, (a, b) in enumerate(self.pairs)}
        for group in self.param_groups:
            if group.get("fixed_norm"):
                with torch.no_grad():
                    for p in group["params"]:
                        p.mul_(p.size(0) ** 0.5 / p.norm())

    def pair_scale(self, pending):
        """Paired-neuron scaling (our own idea, round 8; not from a paper).
        An MLP neuron i has an input row a = A[i] (fc) and an output column b = B[:, i] (proj).
        With Muon's steps p for a and q for b, the neuron's contribution b a^T changes, to first
        order, by  b p^T + q a^T, whose squared size is
            e_i = |b|^2 |p|^2 + |a|^2 |q|^2 + 2 (b.q)(a.p)
        v_i = 0.95 v_i + 0.05 e_i ;  s_i = clip((mean(v)/v_i)^(1/4), 0.5, 2)
        Both p and q are multiplied by s_i, then each matrix's step is rescaled to its old norm.
        By hand: |a|=|b|=1, |p|=|q|=0.1, both dots 0 -> e = 0.01 + 0.01 = 0.02."""
        for i, (A, B) in enumerate(self.pairs):
            if id(A) not in pending or id(B) not in pending:
                continue
            P, Q = pending[id(A)], pending[id(B)]
            Bc, Qc = B, Q
            if i in self.pair_perm:
                Bc, Qc = B[:, self.pair_perm[i]], Q[:, self.pair_perm[i]]
            e = (Bc.square().sum(0) * P.square().sum(1) + A.square().sum(1) * Qc.square().sum(0)
                 + 2 * (Bc * Qc).sum(0) * (A * P).sum(1))
            if i not in self.pair_v:
                self.pair_v[i] = e.clone()
            v = self.pair_v[i].lerp_(e, 0.05)
            sc = ((v.mean() + 1e-8) / (v + 1e-8)).pow(0.25).clamp(0.5, 2.0)
            sq = sc if i not in self.pair_perm else sc[torch.argsort(self.pair_perm[i])]
            nP, nQ = P.norm(), Q.norm()
            P.mul_(sc[:, None]); Q.mul_(sq[None, :])
            P.mul_(nP / P.norm()); Q.mul_(nQ / Q.norm())

    @torch.no_grad()
    def step(self):
        if self.stats:
            self.stats.refresh()
        pending = {}
        if self.pairs:  # two passes: compute every Muon step, rescale paired neurons, then apply
            self._collect = pending
            self._run()
            self.pair_scale(pending)
            self._collect = None
            for group in self.param_groups:
                if group["use_muon"]:
                    lr, wd = group["lr"], group["weight_decay"]
                    for p in group["params"]:
                        p.mul_(1 - lr * wd)
                        p.add_(pending[id(p)], alpha=-lr)
            return
        self._collect = None
        self._run()

    def _run(self):
        for group in self.param_groups:
            lr, wd = group["lr"], group["weight_decay"]
            for p in group["params"]:
                state = self.state[p]
                if group.get("vocab"):
                    # Frequency-weighted Muon for the token table (our own idea, round 9; not from a paper).
                    # Rows of E are tokens. Measure a step dE by the largest stretch of D^(1/2) dE, where
                    # D = diag(d_v) and d_v = max(p_v, 1/V) * V is token v's share of the text relative to
                    # uniform. The steepest step under that measure is
                    #     dE = D^(-1/2) orthogonalize(D^(-1/2) U),   U = Nesterov momentum of the gradient
                    # then rescaled so its entries have RMS 1, which puts lr in Adam's units.
                    # By hand: a token seen 4x as often as uniform has d = 4, so its gradient row is
                    # halved going in and its step row halved again coming out. vocab == "plain" sets D = I.
                    if not state:
                        state["momentum"] = torch.zeros_like(p)
                    m = state["momentum"].lerp_(p.grad, 1 - group["momentum"])
                    u = p.grad.lerp(m, group["momentum"])
                    s = group["freq_scale"]
                    update = orthogonalize(u if s is None else u * s)
                    if s is not None:
                        update = update * s
                    update = update * (p.numel() ** 0.5 / update.norm())
                elif group["use_muon"]:
                    if not state:
                        state["momentum"] = torch.zeros_like(p)
                    beta = group["momentum"]
                    m = state["momentum"].lerp_(p.grad, 1 - beta)
                    P = self.stats.P.get(id(p)) if self.stats else None
                    if P is None:
                        update = orthogonalize(p.grad.lerp(m, beta), polar=group["polar"])
                    elif isinstance(P, tuple):  # rank-one 'mean' rule
                        u = p.grad.lerp(m, beta)
                        update = orthogonalize(u - torch.outer(u @ P[0], P[0]) * P[1], polar=group["polar"])
                    else:
                        u = p.grad.lerp(m, beta) @ P
                        L = self.stats.L.get(id(p))
                        if L is not None:
                            u = L @ u
                        update = orthogonalize(u, polar=group["polar"])
                        if self.stats.mode in ("whiten", "rot"):
                            update = update @ P
                    update = update * max(1, p.size(-2) / p.size(-1)) ** 0.5
                    if group["row_norm"]:
                        size = update.norm()
                        if "row_v" not in state:
                            state["row_v"] = torch.zeros_like(p[:, :1])
                        v = state["row_v"].lerp_(update.square().mean(1, keepdim=True), 0.05)
                        update = update / (v.sqrt() + 1e-8)
                        update = update * (size / update.norm())
                    if self._collect is not None:
                        self._collect[id(p)] = update
                        continue
                    if group["fixed_norm"]:
                        R = p.size(0) ** 0.5
                        p.add_(update * (R / update.norm()), alpha=-lr)
                        p.mul_(R / p.norm())
                        continue
                else:  # plain AdamW, same formula as build_adamw's docstring
                    if not state:
                        state["m"], state["v"], state["t"] = torch.zeros_like(p), torch.zeros_like(p), 0
                    b1, b2 = group["betas"]
                    state["t"] += 1
                    state["m"].lerp_(p.grad, 1 - b1)
                    state["v"].lerp_(p.grad.square(), 1 - b2)
                    m_hat = state["m"] / (1 - b1 ** state["t"])
                    v_hat = state["v"] / (1 - b2 ** state["t"])
                    update = m_hat / (v_hat.sqrt() + group["eps"])
                if group.get("cautious_wd"):  # decay only where the step already shrinks |p|
                    p.sub_(p * (update * p > 0), alpha=lr * wd)
                else:
                    p.mul_(1 - lr * wd)
                p.add_(update, alpha=-lr)


def build_muon(model, lr, weight_decay, aux_lr, hidden_wd=0.01, momentum=0.95,
               beta1=0.9, beta2=0.95, eps=1e-8, row_norm=False, fixed_norm=False, polar=False, cautious_wd=False, other_lr=None,
               pair_norm=False, pair_shuffle=False, vocab_rule=None, token_freq=None, input_rule=None, input_damp=0.1, input_every=20, input_sub=0, left_pow=0.0, left_damp=0.1, left_rot=False):
    """hidden bucket -> Muon (lr, hidden_wd).  embed + other -> AdamW (aux_lr; other_lr overrides it for 'other'),
    with exactly the baseline's AdamW settings for those parameters."""
    buckets = classify_params(model)
    params = dict(model.named_parameters())
    pick = lambda b: [params[n] for n, bb in buckets.items() if bb == b]
    adam = dict(use_muon=False, lr=aux_lr, betas=(beta1, beta2), eps=eps)
    pairs = []
    if pair_norm:
        assert not fixed_norm and not cautious_wd, "pair_norm is only wired for the plain decay path"
        pairs = [(params[n], params[n[:-len("fc.weight")] + "proj.weight"]) for n in params if n.endswith("mlp.fc.weight")]
    embed, vocab_groups = pick("embed"), []
    if vocab_rule:  # wte leaves AdamW; wpe stays
        wte = params["wte.weight"]
        embed = [q for q in embed if q is not wte]
        scale = None
        if vocab_rule != "plain":
            V = wte.size(0)
            d = torch.as_tensor(token_freq, dtype=torch.float32).clamp(min=1.0 / V) * V
            if vocab_rule == "shuffle":  # negative control: frequencies handed to the wrong tokens
                d = d[torch.randperm(V, generator=torch.Generator().manual_seed(0))]
            scale = d.rsqrt()[:, None].to(wte.device)
        vocab_groups = [dict(params=[wte], use_muon=False, vocab=vocab_rule, freq_scale=scale, lr=aux_lr,
                             weight_decay=weight_decay, momentum=momentum)]
    return Muon(vocab_groups + [
        dict(params=pick("hidden"), use_muon=True, lr=lr, weight_decay=hidden_wd, momentum=momentum,
             row_norm=row_norm, fixed_norm=fixed_norm, polar=polar, cautious_wd=cautious_wd),
        dict(params=embed, weight_decay=weight_decay, **adam),
        dict(params=pick("other"), weight_decay=0.0, **{**adam, "lr": aux_lr if other_lr is None else other_lr}),
    ], pairs=pairs, pair_shuffle=pair_shuffle,
        stats=InputStats(model, pick("hidden"), input_rule, input_damp, input_every, input_sub, left_pow, left_damp, left_rot) if input_rule else None)


OPTIMIZERS = {"adamw": build_adamw, "muon": build_muon}


def build_optimizer(name, model, **kwargs):
    kwargs = {k: v for k, v in kwargs.items() if v is not None}
    opt = OPTIMIZERS[name](model, **kwargs)
    for g in opt.param_groups:
        g["base_lr"] = g["lr"]  # the schedule multiplies this
    return opt


class WeightAverage:
    """Exponential moving average of the weights. It only watches training:
    the average is evaluated, but never used to compute a gradient.

    After each optimizer step:   A = d*A + (1-d)*W
    with d = min(decay, (1+t)/(10+t)), so early poor weights are forgotten fast.

    By hand, decay 0.9: A = 2.0 and the new weight W = 3.0 give
    A = 0.9*2.0 + 0.1*3.0 = 2.1. If W then jumps back to 2.0,
    A = 0.9*2.1 + 0.1*2.0 = 2.09. W jittered by 1.0; A moved by about 0.1.
    """

    def __init__(self, model, decay):
        self.decay, self.t = decay, 0
        self.params = list(model.parameters())
        self.avg = [p.detach().clone() for p in self.params]

    @torch.no_grad()
    def update(self):
        self.t += 1
        d = min(self.decay, (1 + self.t) / (10 + self.t))
        torch._foreach_lerp_(self.avg, self.params, 1 - d)

    @torch.no_grad()
    def swap(self):
        """Exchange model weights and average. Call once before eval, once after."""
        for p, a in zip(self.params, self.avg):
            tmp = p.detach().clone()
            p.copy_(a)
            a.copy_(tmp)
