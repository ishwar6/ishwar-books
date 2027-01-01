"""Part 8: DeepSeek's own encoding code on one small conversation. Which reasoning does the model still see at each request?
The files come from huggingface.co/deepseek-ai/DeepSeek-V3.2 and DeepSeek-V4-Pro (folder encoding/), fixed by their hash.
Nothing here runs a language model: the code only turns a list of messages into the text that a model would read."""
import hashlib, importlib.util, json, os, urllib.request
from tokenizers import Tokenizer
from common import Log, save

log = Log('v32_part8_encode')
CACHE = os.path.expanduser('~/.cache/papers/dsv32_encoding')
HF = 'https://huggingface.co/deepseek-ai/'
FILES = {'encoding_dsv32.py': 'DeepSeek-V3.2/resolve/main/encoding/encoding_dsv32.py', 'test_input.json': 'DeepSeek-V3.2/resolve/main/encoding/test_input.json',
         'test_output.txt': 'DeepSeek-V3.2/resolve/main/encoding/test_output.txt', 'tokenizer.json': 'DeepSeek-V3.2/resolve/main/tokenizer.json',
         'encoding_dsv4.py': 'DeepSeek-V4-Pro/resolve/main/encoding/encoding_dsv4.py'}
SHA = {'encoding_dsv32.py': '5e068c2ba2a6e5ebe37a49bb005650c507e7935d77a32f3f7c11ee071498b370', 'encoding_dsv4.py': 'bdbd57c132a1b3725042323d02b98b9d1df28e5f388f134399555d041f5055e0'}   # we read these two versions before we ran them


def get(name):
    path = os.path.join(CACHE, name)
    if not os.path.exists(path):
        os.makedirs(CACHE, exist_ok=True)
        urllib.request.urlretrieve(HF + FILES[name], path)
    if name in SHA:
        assert hashlib.sha256(open(path, 'rb').read()).hexdigest() == SHA[name], f'{name} changed: read it before you run it'
    return path


def load(name):
    spec = importlib.util.spec_from_file_location(name[:-3], get(name))
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    return mod


v32, v4 = load('encoding_dsv32.py'), load('encoding_dsv4.py')
tok = Tokenizer.from_file(get('tokenizer.json'))
count = lambda text: len(tok.encode(text, add_special_tokens=False).ids)

# 1. DeepSeek's own test must pass first
d = json.load(open(get('test_input.json'))); d['messages'][0]['tools'] = d['tools']
assert v32.encode_messages(d['messages'], thinking_mode='thinking') == open(get('test_output.txt')).read().strip()
log("DeepSeek's own test of its encoder: passed")

# 2. Mira's conversation. The words in capitals mark the three thoughts.
def tool(name, arg, what):
    return {'type': 'function', 'function': {'name': name, 'description': what, 'parameters': {
        'type': 'object', 'properties': {arg: {'type': 'string'}}, 'required': [arg]}}}

def call(name, **args):
    return [{'type': 'function', 'function': {'name': name, 'arguments': json.dumps(args)}}]

tools = [tool('read_diary', 'day', "Read Mira's diary for one day."), tool('look_in', 'place', 'Open one place in the house and list what is inside.')]
talk = [
    {'role': 'system', 'content': 'You help Mira at home.', 'tools': tools},
    {'role': 'user', 'content': 'I hid my silver key on Monday. Where did I put it, and is it still there?'},
    {'role': 'assistant', 'content': '', 'reasoning_content': 'THOUGHT-1: She wrote a diary on Monday. I read it first, then I check the place myself.', 'tool_calls': call('read_diary', day='Monday')},
    {'role': 'tool', 'content': 'Hid the key in the blue teapot. Fed the cat.'},
    {'role': 'assistant', 'content': '', 'reasoning_content': 'THOUGHT-2: The diary says the blue teapot. The plan says: check it before I answer.', 'tool_calls': call('look_in', place='blue teapot')},
    {'role': 'tool', 'content': 'one silver key'},
    {'role': 'assistant', 'content': 'Your key is in the blue teapot.', 'reasoning_content': 'THOUGHT-3: Both tools agree. I can answer now.'},
    {'role': 'user', 'content': 'Thanks! Did I feed the cat that day?'},
]


def report(name, messages, encoder):
    text = encoder.encode_messages(messages, thinking_mode='thinking')
    kept = [n for n in '123' if f'THOUGHT-{n}' in text]
    calls = [c for c in ('read_diary', 'look_in') if f'invoke name="{c}"' in text]
    gone = [n for n in '123' if any(f'THOUGHT-{n}' in (m.get('reasoning_content') or '') for m in messages) and n not in kept]
    log(f'{name:<14}{count(text):>7}   {" ".join(kept) or "-":<9}{" ".join(gone) or "-":<9}{len(calls)}')
    return dict(name=name, tokens=count(text), kept=kept, dropped=gone, calls=calls), text


log()
log('== V3.2 encoder, real function calls')
head = 'request        tokens   thoughts  dropped  tool calls seen'
log(head)
rows, texts = [], {}
for name, n in [('1.1', 2), ('1.2', 4), ('1.3', 6), ('2.1', 8)]:
    r, texts[name] = report(name, talk[:n], v32); rows.append(r)

log()
log('== V3.2 encoder, a framework that returns each tool result as a USER message')
log(head)
fake = []
for m in talk:
    if m['role'] == 'tool':
        m = {'role': 'user', 'content': 'Result of the tool: ' + m['content']}
    elif m.get('tool_calls'):                              # the call is typed as plain text
        c = m['tool_calls'][0]['function']
        m = {'role': 'assistant', 'reasoning_content': m['reasoning_content'], 'content': f'invoke name="{c["name"]}" {c["arguments"]}'}
    fake.append(m)
fake_rows = [report(name, fake[:n], v32)[0] for name, n in [('1.1', 2), ('1.2', 4), ('1.3', 6), ('2.1', 8)]]

log()
log('== V4 encoder, real function calls, the same messages')
log(head)
v4_rows = [report(name, talk[:n], v4)[0] for name, n in [('1.3', 6), ('2.1', 8)]]

log()
log('== What the model reads at request 2.1 under V3.2, after the tool list (wide bars printed as |)')
shown = texts['2.1'][texts['2.1'].index('<｜User｜>'):]
for l in shown.split('\n'):
    log(l.replace('｜', '|').replace('▁', '_'))
save('v32_part8_encode', dict(v32=rows, user_messages=fake_rows, v4=v4_rows, text21=shown))
