"""Part 2a: Equation 1 on three words, by hand-written loops and by one line of PyTorch. Then the same without the ReLU."""
import torch
from common import Log

log = Log('v32_part2_hand')
WORDS = ['teapot', 'silver', 'and']
K = [[3, -1], [-2, 2], [-1, -1]]      # one small key for each earlier word: (can hold things, describes the key)
Q = [[1, 0], [0, 1]]                  # one small query for each head
W = [2, 1]                            # how much this query trusts each head


def index_score(q, w, k, relu=True):
    """Equation 1 for one earlier word: add up w_j * ReLU(q_j . k) over the heads."""
    total = 0
    for q_j, w_j in zip(q, w):
        dot = sum(a * b for a, b in zip(q_j, k))      # how well this word fits this head's question
        total += w_j * (max(dot, 0) if relu else dot)
    return total


log('word      head 1  head 2   score')
for word, k in zip(WORDS, K):
    dots = [sum(a * b for a, b in zip(q, k)) for q in Q]
    log(f'{word:<8} {dots[0]:>6} {dots[1]:>7} {index_score(Q, W, k):>7}')

q, w, k = (torch.tensor(x, dtype=torch.float) for x in (Q, W, K))
fast = torch.einsum('j,js->s', w, torch.relu(q @ k.T))        # all words at once
log('PyTorch gives', fast.tolist())
assert fast.tolist() == [index_score(Q, W, x) for x in K]

log()
log('Without the ReLU:', [index_score(Q, W, x, relu=False) for x in K])
one = w @ q                                                    # melt the two heads into one query
log('One single head', one.tolist(), 'gives', (k @ one).tolist())
