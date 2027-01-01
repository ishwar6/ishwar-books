"""Three old methods on the same 4,601 e-mails (Spambase, collected at Hewlett-Packard, 1999): logistic regression (1958),
nearest neighbours (1951, 1967) and naive Bayes (1961). Written from scratch with numpy. Learn on 3,681, test on 920."""
import numpy as np
from h4_common import Log, save, spambase, split, timer
log = Log('h4_spam')
x, y, names = spambase(); tr, te = split(len(y))
log(f'{len(y)} e-mails, {y.sum()} are spam ({100 * y.mean():.1f}%). Learn on {len(tr)}, test on {len(te)}.')
base = max(y[te].mean(), 1 - y[te].mean())
log(f'always say "not spam": {100 * base:.1f}% right on the test')
R = dict(n=len(y), spam=int(y.sum()), train=len(tr), test=len(te), base=float(base))

log(''); log('== 1. Logistic regression: weighted sum, then the sigmoid')
lx = np.log(x + 0.1); mu, sd = lx[tr].mean(0), lx[tr].std(0); z = (lx - mu) / sd
w, b, t = np.zeros(57), 0.0, timer()
for step in range(3000):
    p = 1 / (1 + np.exp(-(z[tr] @ w + b))); g = p - y[tr]
    w -= 0.5 * (z[tr].T @ g / len(tr) + 1e-4 * w); b -= 0.5 * g.mean()
acc = float((((z[te] @ w + b) > 0) == y[te]).mean()); R['logistic'] = acc
log(f'test: {100 * acc:.1f}% right')
order = np.argsort(w)
short = lambda i: names[i].replace('word_freq_', '').replace('char_freq_', '').replace('capital_run_length_', 'CAPITALS ')
log('strongest signs of spam:     ' + ', '.join(f'{short(i)} {w[i]:+.1f}' for i in order[::-1][:5]))
log('strongest signs of no spam:  ' + ', '.join(f'{short(i)} {w[i]:+.1f}' for i in order[:5]))

log(''); log('== 2. Nearest neighbours: copy the answer of the most similar e-mails')
D = ((z[te] ** 2).sum(1)[:, None] + (z[tr] ** 2).sum(1)[None] - 2 * z[te] @ z[tr].T)
near = np.argsort(D, axis=1)
R['knn'] = {}
for k in (1, 5, 25, 101, 501):
    a = float(((y[tr][near[:, :k]].mean(1) > 0.5) == y[te]).mean()); R['knn'][k] = a
    log(f'k = {k:3d}: {100 * a:.1f}% right')
D5 = ((z[tr] ** 2).sum(1)[:, None] + (z[tr] ** 2).sum(1)[None] - 2 * z[tr] @ z[tr].T); fold = np.arange(len(tr)) % 5; cv = {}
for k in (1, 5, 25, 101, 501):                          # the honest way to choose k: five turns inside the learning e-mails only
    ok = [((y[tr][fold != f][np.argsort(D5[np.ix_(fold == f, fold != f)], 1)[:, :k]].mean(1) > 0.5) == y[tr][fold == f]).mean() for f in range(5)]; cv[k] = float(np.mean(ok))
log('chosen without the test e-mails (five turns inside the other 3,681): k = ' + str(max(cv, key=cv.get)) + '   ' + ', '.join(f'{k}: {100 * v:.1f}%' for k, v in cv.items())); R['cv'] = cv
known = {r.tobytes() for r in x[tr]}; twin = np.array([r.tobytes() in known for r in x[te]]); a5 = (y[tr][near[:, :5]].mean(1) > 0.5) == y[te]
R['twins'] = [int(twin.sum()), float(a5[~twin].mean()), float((((z[te] @ w + b) > 0) == y[te])[~twin].mean())]
log(f'{twin.sum()} test e-mails have an identical twin among the learning e-mails. Without them: k = 5 {100 * R["twins"][1]:.1f}%, logistic {100 * R["twins"][2]:.1f}%')
log(f'distances computed for the {len(te)} test e-mails: {D.size:,}')
R['distances'] = int(D.size)

log(''); log('== 3. Naive Bayes: is the word there or not? multiply the evidence')
h = (x[:, :48] > 0).astype(float)          # the 48 words only
P = {c: (h[tr][y[tr] == c].sum(0) + 1) / ((y[tr] == c).sum() + 2) for c in (0, 1)}
prior = np.log([1 - y[tr].mean(), y[tr].mean()])
s = [prior[c] + h[te] @ np.log(P[c]) + (1 - h[te]) @ np.log(1 - P[c]) for c in (0, 1)]
odds = s[1] - s[0]; a = float(((odds > 0) == y[te]).mean()); R['bayes'] = a
for n in ('free', 'remove', 'meeting', 'george'):
    i = names.index('word_freq_' + n)
    log(f'"{n}" is in {100 * P[1][i]:.0f}% of the spam and {100 * P[0][i]:.0f}% of the rest')
    R['p_' + n] = [float(P[1][i]), float(P[0][i])]
log(f'test: {100 * a:.1f}% right')
p = 1 / (1 + np.exp(-odds)); sure = (p > 0.99) | (p < 0.01)
wrong = float(((p > 0.5) != y[te])[sure].mean()); R['sure'] = [float(sure.mean()), wrong]
log(f'it is more than 99% sure of {100 * sure.mean():.0f}% of the e-mails, and wrong on {100 * wrong:.1f}% of those')
save('h4_spam', R)
