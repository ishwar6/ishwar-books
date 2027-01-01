"""A very small ELIZA: our own few rules, in the way of Weizenbaum's 1966 paper (find a keyword, cut the sentence, build an answer from a template)."""
import re
from h1_common import Log, save
log = Log('h1_eliza')
SWAP = {'i': 'you', 'my': 'your', 'me': 'you', 'am': 'are', 'you': 'I', 'your': 'my', 'mine': 'yours'}
RULES = [(r'.*\bi am (.*)', 'HOW LONG HAVE YOU BEEN {}?'),
         (r'.*\bmy (mother|father|sister|brother)\b.*', 'TELL ME MORE ABOUT YOUR FAMILY.'),
         (r'.*\bi need (.*)', 'WHY DO YOU NEED {}?'),
         (r'.*\b(?:always|never)\b.*', 'CAN YOU THINK OF A SPECIFIC EXAMPLE?'),
         (r'.*', 'PLEASE GO ON.')]


def answer(s):
    for i, (pat, out) in enumerate(RULES, 1):
        m = re.fullmatch(pat, s.lower().strip(' .!?'))
        if m:
            part = ' '.join(SWAP.get(w, w) for w in m[1].split()) if m.groups() else ''
            return i, out.format(part).upper()


talk = []
for s in ['I am unhappy.', 'My computer never listens to me.', 'I need some help with my work.', 'It is about my mother.', 'The sky is green.', 'I am a teapot made of Tuesday.']:
    i, a = answer(s); talk.append([s, i, a])
    log(f'you   > {s}'); log(f'eliza > {a}      [rule {i}]')
save('h1_eliza', dict(talk=talk, rules=len(RULES)))
