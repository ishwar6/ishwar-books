"""Part 8: count the tokens of one question with n tool calls, under three rules for old reasoning. A simulation with assumed sizes.
Assumptions: the plan for the whole problem takes PLAN tokens, each step adds STEP tokens of new thought, a call with its result takes TOOL
tokens, and the tool list with the question takes BASE tokens. If the old thoughts are gone, the model writes all of them again."""
from common import Log, save

log = Log('v32_part8_rules')
BASE, PLAN, STEP, TOOL = 400, 600, 100, 150


def one_question(n, keep):
    """n tool calls and then the answer: n + 1 requests. Returns (thinking written, text read over all requests, longest text)."""
    written = read = longest = 0
    kept = 0                                           # thinking that is still in the text
    for i in range(1, n + 2):
        text = BASE + (i - 1) * TOOL + kept            # what the model reads at request i
        new = PLAN + i * STEP - kept                   # it needs the plan and i step thoughts: what is missing, it writes
        read, written, longest = read + text, written + new, max(longest, text + new)
        kept = kept + new if keep else 0
    return written, read, longest


log(f'assumed tokens: base {BASE}, plan {PLAN}, one step of thought {STEP}, one call with its result {TOOL}')
log()
log('== Thinking tokens that the model writes for one question')
log('tool calls    drop each time    keep to the answer    times more')
rows = []
for n in (1, 2, 3, 5, 10, 20):
    d, k = one_question(n, False), one_question(n, True)
    rows.append([n, *d, *k])
    log(f'{n:>10}{d[0]:>18,}{k[0]:>22,}{d[0] / k[0]:>14.1f}')
log()
log('== The other side: text read over all requests, and the longest text')
log('tool calls    read, drop    read, keep    longest, drop    longest, keep')
for n, dw, dr, dl, kw, kr, kl in rows:
    log(f'{n:>10}{dr:>14,}{kr:>14,}{dl:>17,}{kl:>17,}')
assert all(kr - dr == dw - kw for n, dw, dr, dl, kw, kr, kl in rows)
log()
log('In every row, each thinking token that is not written again is read one more time instead.')
save('v32_part8_rules', dict(base=BASE, plan=PLAN, step=STEP, tool=TOOL, rows=rows))
