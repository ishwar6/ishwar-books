"""Part 8: Pass@K and Maj@K by hand, for one question with two possible answers (right or wrong).

p is the chance that one sample is right. With an odd K there are no ties.
Pass@K = 1 - (1 - p)^K                      at least one of K samples is right
Maj@K  = sum over j > K/2 of C(K, j) p^j (1 - p)^(K - j)    more than half of the K samples are right
Exact arithmetic, no sampling."""
from itertools import product
from math import comb, prod
from common import Log, save

log = Log('part8_vote_by_hand')


def pass_k(p, k):
    return 1 - (1 - p) ** k


def maj_k(p, k):
    return sum(comb(k, j) * p ** j * (1 - p) ** (k - j) for j in range(k // 2 + 1, k + 1))


out = {'outcomes': [], 'table': []}
log('Three samples, p = 0.6: every count of right answers')
for j in (3, 2, 1, 0):
    pr = comb(3, j) * 0.6 ** j * 0.4 ** (3 - j)
    out['outcomes'].append({'right': j, 'ways': comb(3, j), 'prob': round(pr, 3)})
    log(f'{j} right: {comb(3, j)} way(s), probability {pr:.3f}   pass: {"yes" if j >= 1 else "no"}   vote: {"yes" if j >= 2 else "no"}')
log('')
log(f'{"p":>4} {"K":>3} {"Pass@K":>8} {"Maj@K":>8}')
for p in (0.6, 0.4):
    for k in (1, 3, 9, 33):
        out['table'].append({'p': p, 'K': k, 'pass': round(pass_k(p, k), 3), 'maj': round(maj_k(p, k), 3)})
        log(f'{p:4.1f} {k:3d} {pass_k(p, k):8.3f} {maj_k(p, k):8.3f}')


def right_wins(probs, k):
    """Exact chance that answer 0 (the right one) wins a vote of k samples, with random tie-breaks."""
    total = 0
    for draw in product(range(len(probs)), repeat=k):
        counts = [draw.count(i) for i in range(len(probs))]
        if counts[0] == max(counts):
            total += prod(probs[i] for i in draw) / counts.count(max(counts))
    return total


B = [0.25, 0.45, 0.15, 0.10, 0.05]                       # Question B of the sharpening figure, the right answer first
sharp = [p * p / sum(q * q for q in B) for p in B]
out['question_b_3_samples'] = {'before': round(right_wins(B, 3), 4), 'after': round(right_wins(sharp, 3), 4)}
log('')
log(f'Question B, 3 samples, random tie-breaks: the right answer wins {right_wins(B, 3):.2%} before sharpening, {right_wins(sharp, 3):.2%} after')
save('part8_vote_by_hand', out)
