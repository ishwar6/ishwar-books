"""Part 11: the 80% rule on a pretend search agent. No language model runs here: it is dice and a token counter.

Assumptions, all ours:  the window holds 131,072 tokens; the question takes 1,000; each step adds 400 to 2,000 tokens.
An answer needs 3 clues. Each step finds a missing clue with chance 1 in 30. After 400 steps the agent gives up.
  world A, "honest leads": every clue that is in the context counts.
  world B, "false leads": a fresh start follows a false lead with chance 0.5, and then finds nothing until the lead is forgotten.
What the rules do when the context passes 80%:
  stop        no rule: the run ends at the first step that does not fit in the window
  summary     8,000 tokens remain. Each clue survives with chance 0.8. The lead stays.
  discard-75  the oldest 75% of the steps go, with their clues. The lead stays, because the newest steps still follow it.
  discard-all every step goes: clues and lead. The agent starts fresh from the question."""
import random
from common import Log, save

WINDOW, QUESTION, NEED, FIND, LIMIT, FALSE = 131_072, 1_000, 3, 1 / 30, 400, 0.5


def run(rule, false_leads, rng):
    """One question. Returns (solved, steps, resets)."""
    steps, resets = [], 0                                            # steps: [tokens, number of clues found there]
    summary, kept = 0, 0                                             # a summary's tokens, and the clues inside it
    bad = false_leads and rng.random() < FALSE
    for n in range(1, LIMIT + 1):
        have = kept + sum(c for _, c in steps)
        found = int(not bad and rng.random() < FIND)
        steps.append((rng.randint(400, 2000), found))
        used = QUESTION + summary + sum(t for t, _ in steps)
        if used > WINDOW:                                            # the step does not fit, so its clue does not count
            return False, n, resets
        if have + found >= NEED:
            return True, n, resets
        if rule != 'stop' and used > 0.8 * WINDOW:                                    # the 80% rule
            resets += 1
            if rule == 'summary':
                kept = sum(rng.random() < 0.8 for _ in range(have + found))
                steps, summary = [], 8_000
            elif rule == 'discard-75':
                steps = steps[int(0.75 * len(steps)):]
            elif rule == 'discard-all':
                steps, bad = [], false_leads and rng.random() < FALSE
    return False, LIMIT, resets


def table(false_leads, n=20_000):
    out = {}
    for rule in ('stop', 'summary', 'discard-75', 'discard-all'):
        rng = random.Random(0)
        r = [run(rule, false_leads, rng) for _ in range(n)]
        out[rule] = [sum(x[i] for x in r) / n for i in range(3)]
    return out


if __name__ == '__main__':
    log, res = Log('v32_part11_context'), {}
    for name, flag in (('A: honest leads', False), ('B: false leads', True)):
        res[name[0]] = table(flag)
        log(f'== world {name} (20,000 questions)')
        log('rule          solved   average steps   average resets')
        for rule, (s, n, k) in res[name[0]].items():
            log(f'{rule:12s} {s:7.1%} {n:12.0f} {k:15.1f}')
    save('v32_part11_context', res)
