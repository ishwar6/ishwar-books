"""Background: one session of a coding agent, counted in tokens. The session is scripted by us: 12 steps, and in each step the model writes one short
tool call and gets a real file of Python's own library back. The counting is real (DeepSeek's tokenizer). No model runs.
First: hf download deepseek-ai/DeepSeek-V4.1-Flash-1214 tokenizer.json. We used Python 3.12; the files of another version give other counts."""
import glob, json, os, sysconfig
from tokenizers import Tokenizer
from common import Log, save

TOK = Tokenizer.from_file(glob.glob(os.path.expanduser('~/.cache/huggingface/hub/models--deepseek-ai--DeepSeek-V4.1-Flash-1214/snapshots/*/tokenizer.json'))[0])
n = lambda s: len(TOK.encode(s).ids)
LIB = sysconfig.get_paths()['stdlib']
FILES = ['json/__init__.py', 'json/decoder.py', 'json/scanner.py', 'json/encoder.py', 'json/tool.py', 'textwrap.py', 'shlex.py', 'csv.py', 'configparser.py', 'string.py', 'glob.py', 'fnmatch.py']
ASK = 'The JSON reader in this library reports a wrong column when a line contains a tab. Find the cause and propose a fix.'

if __name__ == '__main__':
    log, rows = Log('v41_partb_session'), []
    context = n(ASK); wrote = 0
    log(f'{"step":>4}  {"what is new":20}{"new tokens to read":>20}{"old tokens before them":>24}{"tokens written":>16}')
    fresh = context; old = 0; name = '(the question)'
    for i, f in enumerate(FILES, 1):
        call = json.dumps({'tool': 'read_file', 'arguments': {'path': f}})
        out = n(f'I want to see how this part works.\n{call}')
        rows.append({'file': name, 'new': fresh, 'old': old, 'out': out})
        log(f'{i:>4}  {name:20}{fresh:>20,}{old:>24,}{out:>16}')
        old += fresh + out; wrote += out
        fresh = n(open(os.path.join(LIB, f)).read()); name = f
    answer = n('The column is counted in characters, and a tab is one character. Editors show a tab as up to eight columns. The fix is to expand tabs before the count, or to say in the message that the number is a character position.')
    rows.append({'file': name, 'new': fresh, 'old': old, 'out': answer}); wrote += answer
    log(f'{13:>4}  {name:20}{fresh:>20,}{old:>24,}{answer:>16}')
    new, prefix = sum(r['new'] for r in rows), sum(r['old'] for r in rows)
    log(f'read for the first time: {new:,}   written: {wrote:,}   old text in front of them, all steps together: {prefix:,}')
    log(f'for each token written, {new / wrote:.0f} new ones were read. Without a saved memory it would be {(new + prefix) / wrote:.0f}')
    save('v41_partb_session', {'rows': rows, 'new': new, 'prefix': prefix, 'wrote': wrote})
