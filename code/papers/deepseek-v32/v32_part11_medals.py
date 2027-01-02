"""Part 11: check the IMO and CMO marks of Table 4 against the files that DeepSeek released, and add up the IOI and ICPC numbers of the table.
Files: huggingface.co/deepseek-ai/DeepSeek-V3.2, folder assets/olympiad_cases (downloaded once to ~/.cache/papers/v32_olympiad).
Medal lines: IMO imo-official.org/editions/2025, IOI stats.ioinformatics.org/olympiads/2025, ICPC final scoreboard of 7 Sep 2025."""
import json, os, urllib.request
from common import Log, save

CACHE = os.path.expanduser('~/.cache/papers/v32_olympiad')
URL = 'https://huggingface.co/deepseek-ai/DeepSeek-V3.2/resolve/main/assets/olympiad_cases/'


def load(name):
    path = os.path.join(CACHE, name)
    if not os.path.exists(path):
        os.makedirs(CACHE, exist_ok=True)
        urllib.request.urlretrieve(URL + name, path)
    return open(path).read()


IOI = [100, 82, 72, 100, 55, 83]                                                   # Table 4, problems 1 to 6
ICPC = dict(A=3, C=1, D=1, E=2, F=2, H=1, I=1, J=1, K=1, L=1)                       # Table 4: tries for each solved problem

if __name__ == '__main__':
    log, out = Log('v32_part11_medals'), {}
    log('== proofs: the model\'s own mark (1 = perfect) and the human mark, from the released files')
    for name, full, line in (('IMO2025', 7, 'gold line 35'), ('CMO2025', 21, 'gold line 78, from a news report')):
        rows = [json.loads(l)['model_prediction'] for l in load(name + '.jsonl').splitlines()]
        own, human = [r['average_automatic_rating'] for r in rows], [r['human_rating'] for r in rows]
        log(f'{name}  own   ' + ' '.join(f'{x:5.2f}' for x in own))
        log(f'{name}  human ' + ' '.join(f'{x:5d}' for x in human) + f'   sum {sum(human)} of {full * 6}   ({line})')
        out[name] = dict(own=own, human=human)
    log('== programs: the numbers of Table 4, added up')
    log(f'IOI 2025   {" + ".join(map(str, IOI))} = {sum(IOI)} of 600   (gold line 438.30)')
    log(f'ICPC 2025  {len(ICPC)} of 12 solved, {sum(ICPC.values())} tries on these {len(ICPC)}; tries on the other 2 not reported   (fourth gold team: 9 solved)')
    files = {k[-1] for k in json.loads(load('wf_submissions.json'))}
    log(f'           released programs for {" ".join(sorted(files))}: same letters as Table 4: {files == set(ICPC)}')
    save('v32_part11_medals', out | dict(ioi=sum(IOI), icpc=[len(ICPC), sum(ICPC.values())]))
