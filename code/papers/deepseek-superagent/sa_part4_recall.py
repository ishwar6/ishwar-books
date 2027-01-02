"""Inline and Spill, and a Chain of Recall, on the blank-screen story of the essay's Figures 6 and 8.
We built a small store of objects with IDs and filled the long parts (a stack trace, old chat, a log) with made-up text.
The view follows the limits of the larger view in the open prototype's source code: 4,000 / 1,200 / 400 / 50 characters.
Our test. No model is called: we choose the hops by hand. Tokens: the tokenizer of Qwen2.5.   python sa_part4_recall.py"""
import json, random
from transformers import AutoTokenizer
from common import Log, save
log = Log('sa_part4_recall')
TRIGGER, NEAR, WINDOW, STUB = 4000, 1200, 400, 50      # characters, from src/app/assessment.ts of the prototype
tok = AutoTokenizer.from_pretrained('Qwen/Qwen2.5-1.5B-Instruct', local_files_only=True)
count = lambda text: len(tok.encode(text))
rng = random.Random(0)
WORDS = 'session window render state click pane store index null value event list row cache panel view update hook handler error'.split()
filler = lambda n: (' '.join(rng.choice(WORDS) for _ in range(n // 5)))[:n]


def cut(text, limit):
    """Inline the first part. Spill the rest, and say how long the text really is."""
    return text if len(text) <= limit else f'{text[:limit]}... [{len(text)} characters in all]'


def card(thread, at):
    """The larger view: the Trigger, its window, and a short stub for each other message."""
    n = len(thread)
    window = set(range(min(5, n))) | set(range(max(0, at - 5), min(n, at + 6)))
    lines = []
    for i, (mid, who, text) in enumerate(thread):
        if i == at: lines.append(f'{mid} {who}: {cut(text, TRIGGER)}')
        elif i in window: lines.append(f'{mid} {who}: {cut(text, NEAR if abs(i - at) <= 2 else WINDOW)}')
        else: lines.append(f'{mid} {who}: {text[:STUB]}')
    return '\n'.join(lines)


# ---- Part A: one thread that grows. How large is the view, and how large is the whole thread?
log('== A. A thread grows. Each message has 600 characters; the Trigger is the last one')
log(f'  {"messages":>9}{"whole thread":>14}{"view":>9}   (characters)')
grow = []
for n in (5, 10, 20, 50, 100, 200):
    th = [(f'#{i}', 'user', filler(600)) for i in range(n)]
    whole, c = '\n'.join(f'{m} {w}: {t}' for m, w, t in th), card(th, n - 1)
    grow.append([n, len(whole), len(c)]); log(f'  {n:9d}{len(whole):14,}{len(c):9,}')

# ---- Part B: the store of the story. Every object names the IDs of its neighbours.
trace = 'Reproduced. Console shows null pointer. ' + filler(9000)
chat = [('#39', 'Alice', 'Sometimes blank on session switch'), ('#40', 'Bob', trace), ('#42', 'Alice', '@Agent please locate and fix this. ' + filler(1500))]
STORE = {
    'trigger/42': dict(text=chat[2][2], thread_id='#08', worker_id='#03'),
    'trigger/40': dict(text=trace, thread_id='#08'),
    'thread/08': dict(text='IM topic, 3 messages. Last: Alice asks the agent to fix the blank page. ' + filler(4000), trigger_ids=['#39', '#40'], worker_ids=['#02', '#03']),
    'worker/03': dict(text='Found the null value, fix pushed, waits for CI. ' + filler(30000), thread_id='#15'),
    'thread/15': dict(text='Pull Request #128. CI: unit-test failed. Review: add a null-check test case. ' + filler(12000), trigger_ids=['#51', '#54', '#58'], worker_ids=['#03']),
}


def read(path, limit=WINDOW):
    """One read tool: a short text, and the IDs of the next hop. (The limit here is our choice.)"""
    o = STORE[path]
    return json.dumps({'id': path, 'text': cut(o['text'], limit), **{k: v for k, v in o.items() if k != 'text'}})


log('')
log('== B. "What happened with the blank page?" Walk from Trigger 42, hop by hop')
log(f'  {"read":<14}{"tokens":>8}{"so far":>8}   next IDs in the answer')
WAY = ('trigger/42', 'thread/08', 'worker/03', 'thread/15')


def ids(answer):
    """The paths that an answer shows: thread_id '#08' gives thread/08, and so on."""
    return {f'{k.split("_")[0]}/{i[1:]}' for k, v in json.loads(answer).items() if k.endswith(('_id', '_ids')) for i in ([v] if isinstance(v, str) else v)}


def walk(way):
    """Open the first path, and then only paths that an earlier answer has shown. Stops at a missing link."""
    known, got = {way[0]}, []
    for path in way:
        if path not in known: break
        got.append((path, read(path))); known |= ids(got[-1][1])
    return got


total, hops = 0, []
for path, answer in walk(WAY):
    n = count(answer); total += n; hops.append([path, n])
    log(f'  {path:<14}{n:8d}{total:8d}   {", ".join(f"{k} {v}" for k, v in STORE[path].items() if k != "text")}')
link = STORE['worker/03'].pop('thread_id'); broken = [p for p, _ in walk(WAY)]; STORE['worker/03']['thread_id'] = link
everything = sum(count(json.dumps({'id': p, **o})) for p, o in STORE.items())
log(f'  everything in the store, loaded at once: {everything:,} tokens, {everything / total:.0f} times as much')
log(f'  without the link from Worker 03 to Thread 15, the walk stops at {broken[-1]}')
save('sa_part4_recall', dict(broken=broken, grow=grow, hops=hops, total=total, everything=everything, limits=[TRIGGER, NEAR, WINDOW, STUB]))
