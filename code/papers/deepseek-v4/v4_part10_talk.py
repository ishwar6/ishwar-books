"""Part 10: what the model really reads. DeepSeek publishes the code that turns a conversation into text (encoding/encoding_dsv4.py in the
V4 repositories on Hugging Face). We feed it one conversation with five questions, once without tools and once with tools, and count tokens
with the V4 tokenizer. No cache runs here: "after the shared start" is only a comparison of two lists of tokens. Both files are expected in ~/.cache/deepseek-v4-tables/."""
import json, os, sys
from tokenizers import Tokenizer
from common import Log, save

CACHE = os.path.expanduser('~/.cache/deepseek-v4-tables'); sys.path.insert(0, CACHE)
import encoding_dsv4 as enc

tok = Tokenizer.from_file(os.path.join(CACHE, 'tokenizer.json')); ids = lambda s: tok.encode(s, add_special_tokens=False).ids
THINK = 'The user asks about the trip. First I look at the dates, then at the trains, and then I compare the prices before I answer. ' * 12
ASK = ['Find me a train from Rome to Milan on Friday.', 'And back on Sunday evening?', 'Is there a cheaper one?', 'Which seat is quiet?', 'Write it all down for me.']
TOOL = [{'type': 'function', 'function': {'name': 'find_train', 'description': 'Find trains', 'parameters': {'type': 'object', 'properties': {'day': {'type': 'string'}}}}}]


def talk(n, tools):
    """The conversation up to question n (the model is about to answer it)."""
    m = [{'role': 'system', 'content': 'You help with travel.', **({'tools': TOOL} if tools else {})}]
    for i in range(n):
        m.append({'role': 'user', 'content': ASK[i]})
        if i < n - 1: m.append({'role': 'assistant', 'reasoning_content': THINK, 'content': f'Here is the answer to question {i + 1}.'})
    return m


def same_start(a, b):
    k = 0
    while k < min(len(a), len(b)) and a[k] == b[k]: k += 1
    return k


if __name__ == '__main__':
    log, res = Log('v4_part10_talk'), {}
    log(f'one chain of thought: {len(ids(THINK))} tokens'); res['think'] = len(ids(THINK))
    for tools in (False, True):
        sizes, news = [], []
        for n in range(1, 6):
            now = ids(enc.encode_messages(talk(n, tools), 'thinking')); sizes.append(len(now))
            if n > 1:                                              # the text so far: the last prompt and the answer that followed it
                seen = ids(enc.encode_messages(talk(n - 1, tools), 'thinking') + f'{THINK}</think>Here is the answer to question {n - 1}.' + enc.eos_token); news.append(len(now) - same_start(seen, now))
        res['with' if tools else 'without'] = {'sizes': sizes, 'new': news}
        log(f'{"with" if tools else "without"} tools: prompt for question 1 to 5: {sizes}   after the shared start: {news}')
    code = 'print("Hello, \\"Mira\\"")\nprint(\'C:\\\\new\')\n'
    call = {'name': 'save_file', 'arguments': json.dumps({'text': code, 'lines': 2})}
    a, b = call['arguments'], enc.encode_arguments_to_dsml(call); log('\nthe arguments of a tool call, in JSON:'); log(a); log('the same arguments in the V4 format (its wide bars are drawn as | here, but counted as they are):'); log(b.replace('\uff5c', '|'))
    res['slashes'] = [code.count('\\'), a.count('\\'), b.count('\\')]; log('backslashes in the code, in JSON, in the V4 format:', *res['slashes'])
    res['call_tokens'] = [len(ids(a)), len(ids(b))]; log('tokens in JSON and in the V4 format:', *res['call_tokens'])
    d = enc.dsml_token; t = json.dumps({'text': f'a </{d}parameter> b'})                                                      # a text that contains the closing mark itself
    bad = f'\n\n<{d}tool_calls>\n' + enc.tool_call_template.format(dsml_token=d, name='f', arguments=enc.encode_arguments_to_dsml({'name': 'f', 'arguments': t})) + f'\n</{d}tool_calls>' + enc.eos_token
    try: enc.parse_message_from_completion_text(bad, 'chat'); res['closing_mark'] = 'read'
    except ValueError: res['closing_mark'] = 'ValueError'
    log('a text that contains the closing mark:', res['closing_mark'])
    keeps = {}                                                                                                                # who declares the tools?
    for who in ('system', 'user', 'nobody'):
        m = [{'role': 'system', 'content': 's'}, {'role': 'user', 'content': 'q'}, {'role': 'assistant', 'reasoning_content': 'OLD', 'content': 'a'}, {'role': 'user', 'content': 'tool result: 5'}]
        for x in m[:2]: x.update({'tools': TOOL} if x['role'] == who else {})
        keeps[who] = 'OLD' in enc.encode_messages(m, 'thinking')
    res['keeps'] = keeps; log('old thought kept, if the tools are declared by:', ', '.join(f'{k} {"yes" if v else "no"}' for k, v in keeps.items()))
    res['ids'] = {k: ids(k) for k in ('<\uff5ctitle\uff5c>', '<|title|>', d)}
    save('v4_part10_talk', res)
