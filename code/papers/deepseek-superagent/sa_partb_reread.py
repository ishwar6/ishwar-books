"""Our simulation. A long chat is read again on every step: how many tokens does one session read, and how many do several short ones?
A session starts with a fixed text (instructions and tools). Each step adds some tokens, and each model call reads everything so far.
No model is called; we only count.   python sa_partb_reread.py"""
from common import Log, save
log = Log('sa_partb_reread')
START, STEP = 5_000, 1_000      # our choice: tokens of fixed text, and tokens that each step adds


def read(steps):
    """Walk through the loop and add up what each call reads."""
    history, total = START, 0
    for _ in range(steps):
        total += history            # the call reads the whole history
        history += STEP             # the answer and the tool result are added to it
    return total, history


log('Our simulation: no model is called, we only count tokens.')
log(f'fixed text {START:,} tokens, each step adds {STEP:,}')
log('')
log('== One session: what all its calls read together')
log(f'  {"steps":>6}{"length at the end":>18}{"read in total":>16}')
one = []
for n in (10, 20, 50, 100, 200):
    total, last = read(n); one.append([n, last, total]); log(f'  {n:6d}{last:18,}{total:16,}')
log('')
log('== 200 steps of work, cut into equal sessions')
log(f'  {"sessions":>9}{"steps each":>12}{"length at the end":>18}{"read in total":>16}')
cut = []
for k in (1, 2, 5, 10, 20):
    total, last = read(200 // k); cut.append([k, 200 // k, last, k * total]); log(f'  {k:9d}{200 // k:12d}{last:18,}{k * total:16,}')
log(f'one session reads {cut[0][3] / cut[2][3]:.1f} times as much as five')
save('sa_partb_reread', dict(start=START, step=STEP, one=one, cut=cut))
