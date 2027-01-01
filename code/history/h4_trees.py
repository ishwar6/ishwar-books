"""One tree, a forest, AdaBoost and gradient boosting, from scratch (numpy), on the 4,601 e-mails of Spambase.
Same split as h4_spam.py: learn on 3,681, test on 920. One tree builder serves all four: it looks for the yes-no question that
lowers the squared error most. For 0/1 labels that is the same as lowering the Gini impurity (Gini = 2 x variance)."""
import numpy as np
from h4_common import Log, save, spambase, split
log = Log('h4_trees')
x, y, names = spambase(); tr, te = split(len(y))
B = 64                                                    # each column is cut at up to 63 places (quantiles)
cuts = [np.unique(np.quantile(x[tr, j], np.linspace(0, 1, B + 1)[1:-1])) for j in range(57)]
binned = np.stack([np.searchsorted(cuts[j], x[:, j], side='left') for j in range(57)], 1)   # x <= cuts[k]  <=>  bin <= k
Xtr, Xte, ytr, yte = binned[tr], binned[te], y[tr].astype(float), y[te]


def grow(X, t, w, depth, rng=None, mtry=57, min_leaf=1):
    """Returns a list of nodes: (column, cut, left, right) or a number for a leaf."""
    nodes = []

    def node(idx, d):
        me = len(nodes); nodes.append(None)
        W, S = w[idx].sum(), (w[idx] * t[idx]).sum()
        if d == 0 or len(idx) < 2 * min_leaf or np.ptp(t[idx]) == 0:
            nodes[me] = S / W; return me
        cols = np.arange(57) if mtry == 57 else rng.choice(57, mtry, replace=False)
        sub = X[np.ix_(idx, cols)] + np.arange(len(cols)) * B
        flat = sub.ravel(); m = len(cols) * B
        cw = np.bincount(flat, np.repeat(w[idx], len(cols)), m).reshape(-1, B).cumsum(1)
        cs = np.bincount(flat, np.repeat(w[idx] * t[idx], len(cols)), m).reshape(-1, B).cumsum(1)
        cn = np.bincount(flat, minlength=m).reshape(-1, B).cumsum(1)
        ok = (cn >= min_leaf) & (len(idx) - cn >= min_leaf)
        with np.errstate(divide='ignore', invalid='ignore'):
            gain = np.where(ok, cs ** 2 / cw + (S - cs) ** 2 / (W - cw) - S ** 2 / W, -1)
        j, k = np.unravel_index(np.nanargmax(gain), gain.shape)
        if gain[j, k] <= 1e-12:
            nodes[me] = S / W; return me
        go = X[idx, cols[j]] <= k
        l = node(idx[go], d - 1); r = node(idx[~go], d - 1)
        nodes[me] = (int(cols[j]), int(k), l, r); return me
    node(np.arange(len(t)) if rng is None or mtry == 57 else rng.integers(0, len(t), len(t)), depth)
    return nodes


def predict(nodes, X, leaf_ids=False):
    out, todo = np.zeros(len(X)), [(0, np.arange(len(X)))]
    while todo:
        n, idx = todo.pop(); v = nodes[n]
        if isinstance(v, tuple):
            go = X[idx, v[0]] <= v[1]; todo += [(v[2], idx[go]), (v[3], idx[~go])]
        else:
            out[idx] = n if leaf_ids else v
    return out


def depth_of(nodes, n=0):
    return 0 if not isinstance(nodes[n], tuple) else 1 + max(depth_of(nodes, nodes[n][2]), depth_of(nodes, nodes[n][3]))


err = lambda score, lab, cut=0.5: float(((score > cut) != lab).mean())
one = np.ones(len(ytr)); R = dict(train=len(tr), test=len(te))
if True:                                                  # light: one core, little memory
    log(f'{len(tr)} e-mails to learn from, {len(te)} to test. Errors in %.')
    log(''); log('== 1. One tree, grown deeper and deeper')
    log('depth   leaves   errors on its own examples   errors on new ones')
    R['depth'] = []
    for d in (1, 2, 4, 6, 8, 12, 60):
        t = grow(Xtr, ytr, one, d); leaves = sum(not isinstance(v, tuple) for v in t)
        a, b = err(predict(t, Xtr), ytr), err(predict(t, Xte), yte)
        R['depth'].append([depth_of(t), leaves, a, b])
        log(f'{depth_of(t):5d}   {leaves:6d}   {100 * a:26.1f}   {100 * b:18.1f}')
        if d == 1:
            c, k = t[0][:2]; R['root'] = [names[c], float(cuts[c][k])]
            say = f'its one question: is {names[c]} above {cuts[c][k]:.3g}?'
    log(say)
    part = np.arange(len(ytr)) % 5; cv = {}              # the honest way to choose the size: five turns inside the learning e-mails only
    for d in (1, 2, 4, 6, 8, 12, 60):
        cv[d] = float(np.mean([err(predict(grow(Xtr[part != f], ytr[part != f], one[part != f], d), Xtr[part == f]), ytr[part == f]) for f in range(5)]))
    R['cv'] = cv; log('chosen without the test e-mails: depth ' + str(min(cv, key=cv.get)) + '   ' + ', '.join(f'{d}: {100 * v:.1f}' for d, v in cv.items()))

    log(''); log('== 2. A random forest: 300 deep trees, each on a random sample, 7 random columns at each question')
    rng = np.random.default_rng(0); votes = np.zeros(len(te)); R['forest'] = []; single = []
    for m in range(1, 301):
        p = predict(grow(Xtr, ytr, one, 60, rng, 7), Xte); single.append(err(p, yte)); votes += p
        R['forest'].append(err(votes / m, yte))
    log(f'one tree of the forest alone: {100 * np.mean(single):.1f} on average')
    log('the forest with 1, 10, 100, 300 trees: ' + ', '.join(f'{100 * R["forest"][k - 1]:.1f}' for k in (1, 10, 100, 300)))
    R['forest_single'] = float(np.mean(single))

    log(''); log('== 3. AdaBoost: 300 trees of ONE question, each looks harder at the e-mails that were wrong')
    s, w, F, R['ada'] = 2 * ytr - 1, one / len(one), np.zeros(len(te)), []
    for m in range(300):
        t = grow(Xtr, ytr, w, 1); h = np.where(predict(t, Xtr) > 0.5, 1, -1); e = w[h != s].sum()
        a = 0.5 * np.log((1 - e) / e)
        if m == 0: R['ada_first'] = [float(e), float(a)]
        w = w * np.exp(-a * s * h); w /= w.sum()
        F += a * np.where(predict(t, Xte) > 0.5, 1, -1); R['ada'].append(err(F, yte, 0))
    log('with 1, 10, 100, 300 questions: ' + ', '.join(f'{100 * R["ada"][k - 1]:.1f}' for k in (1, 10, 100, 300)))

    log(''); log('== 4. Gradient boosting: 300 small trees (depth 4), each corrects what is left, steps of 0.1')
    f0 = np.log(ytr.mean() / (1 - ytr.mean())); f, F, R['gb'] = np.full(len(ytr), f0), np.full(len(te), f0), []
    for m in range(300):
        p = 1 / (1 + np.exp(-f)); res = ytr - p; t = grow(Xtr, res, one, 4, min_leaf=5); ids = predict(t, Xtr, True)
        for n in np.unique(ids).astype(int):             # the best constant of each leaf (one Newton step)
            k = ids == n; t[n] = float(res[k].sum() / (p[k] * (1 - p[k])).sum())
        f += 0.1 * predict(t, Xtr); F += 0.1 * predict(t, Xte); R['gb'].append(err(F, yte, 0))
    log('with 1, 10, 100, 300 trees: ' + ', '.join(f'{100 * R["gb"][k - 1]:.1f}' for k in (1, 10, 100, 300)))
    log(''); log(f'one e-mail more or less is {100 / len(te):.2f} points, so the last three are close to each other')
save('h4_trees', R)
