"""Part 11: how many tokens of an agent's input could come from a prefix cache, for four ways to order the same prompt.

The agent is a script, not a model: fixed rules, five tool descriptions, one task, then 12 turns. Each turn adds one tool
call and a piece of a real source file of this folder. Every request sends everything again. We encode each request with
DeepSeek's own tokenizer and count the tokens it shares, from the first one, with the earlier request that matches longest.
It is the best case: an exact match token by token, and nothing is ever dropped. Run: python part11_prefix.py
"""
import os, random
from tokenizers import Tokenizer
from common import HERE, Log, save

MODEL = 'deepseek-ai/DeepSeek-V4.1-Flash-1214'
TURNS = 12
log = Log('part11_prefix')
tok = Tokenizer.from_pretrained(MODEL)

RULES = '\n'.join(['You are a coding agent. You work inside one repository.',
                   'Read a file before you change it. Make the smallest change that solves the task.',
                   'Run the tests after each change. If a test fails, read its message before the next change.',
                   'Never delete a file that you did not create. Ask before any step that cannot be undone.',
                   'When the task is done, say what you changed and which tests you ran.']) + '\n'
TOOLS = [f'Tool {n}: {d}\n' for n, d in [
    ('read_file', 'return the text of one file. Arguments: path (string), first_line (number), last_line (number).'),
    ('search', 'return every line that contains a text. Arguments: text (string), folder (string).'),
    ('edit_file', 'replace one piece of text in a file. Arguments: path (string), old (string), new (string).'),
    ('run', 'run one command in the terminal and return its output. Arguments: command (string), seconds (number).'),
    ('list_files', 'return the names of the files in a folder. Arguments: folder (string).')]]
TASK = 'Task: the function small_topk returns a wrong answer when two scores are equal. Find the cause and repair it.\n'
SOURCE = open(os.path.join(HERE, 'part11_topk.py')).read() + open(os.path.join(HERE, 'part8_majk_passk.py')).read() \
    + open(os.path.join(HERE, 'part4_grpo.py')).read()
PIECE = 900   # characters of source code in each tool result
assert len(SOURCE) >= TURNS * PIECE, 'every tool result must hold text'
HISTORY = [f'Call {i + 1}: read_file, part {i + 1}\nResult {i + 1}:\n{SOURCE[i * PIECE:(i + 1) * PIECE]}\n' for i in range(TURNS)]
clock = lambda i: f'Time now: 10:{i:02d}:07\n'


def request(layout, i):
    """The full text of request i (0, 1, ...). It carries the results of the i calls before it."""
    rules, tools, past = RULES, ''.join(TOOLS), ''.join(HISTORY[:i])
    if layout == 'clock on line 1': return clock(i) + rules + tools + TASK + past
    if layout == 'clock at the end': return rules + tools + TASK + past + clock(i)
    if layout == 'tools in a new order':
        t = TOOLS[:]; random.Random(i).shuffle(t)
        return rules + ''.join(t) + TASK + past
    return rules + tools + TASK + past


def shared(a, b):
    n = 0
    while n < min(len(a), len(b)) and a[n] == b[n]: n += 1
    return n


log(f'{TURNS + 1} requests of one agent, tokenizer of {MODEL.split("/")[1]}')
log('hit = longest match with any earlier request, from the first token on')
log('')
log(f'{"order of the prompt":<22}{"input":>9}{"hit":>9}{"computed":>10}{"hit rate":>10}')
out = {}
for layout in ('only add at the end', 'clock at the end', 'tools in a new order', 'clock on line 1'):
    ids = [tok.encode(request(layout, i)).ids for i in range(TURNS + 1)]
    hits = [0] + [max(shared(ids[j], ids[i]) for j in range(i)) for i in range(1, len(ids))]
    sizes = [len(x) for x in ids]
    out[layout] = dict(sizes=sizes, hits=hits)
    log(f'{layout:<22}{sum(sizes):>9,}{sum(hits):>9,}{sum(sizes) - sum(hits):>10,}{sum(hits) / sum(sizes):>10.1%}')
s, h = out['only add at the end']['sizes'], out['only add at the end']['hits']
again = [i for i, h in enumerate(out['tools in a new order']['hits']) if h > 500]
log('')
log(f'tools in a new order: requests that met an old order again: {again}')
log(f'only add at the end: the first request has {s[0]:,} tokens, the last {s[-1]:,}')
log(f'clock on line 1: at most {max(out["clock on line 1"]["hits"])} tokens match before the clock changes')
save('part11_prefix', out)
