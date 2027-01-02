"""A small two-stage filter, run for real on this Mac. Stage 1 is plain code (group and sender). Stage 2 is a small open model that
answers one question: does this message ask for work, or report a problem?
Our test on 40 messages that we wrote ourselves. It is not DeepSeek's filter.   python sa_part3_filter.py"""
import statistics, time, torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from common import Log, heavy, save
log = Log('sa_part3_filter')
NAME = 'Qwen/Qwen2.5-1.5B-Instruct'
WATCHED, TEAM = {'product', 'github'}, {'alice', 'bob', 'chen', 'dana', 'eli'}
# (group, sender, text, does it need the agent?)   1 = yes, by our own judgment
MESSAGES = [
    ('lunch', 'alice', 'Where shall we eat lunch?', 0), ('lunch', 'bob', 'Noodles again?', 0), ('lunch', 'chen', 'I am in, 12:30.', 0),
    ('lunch', 'dana', 'The new place has no vegetarian menu.', 0), ('lunch', 'eli', 'Save me a seat please.', 0), ('lunch', 'alice', 'Who has the office key?', 0),
    ('lunch', 'bob', 'My printer is broken again.', 0), ('lunch', 'chen', 'Football tonight?', 0), ('lunch', 'dana', 'Happy birthday Eli!', 0), ('lunch', 'eli', 'Thanks everyone!', 0),
    ('random', 'chen', 'This cat video is great.', 0), ('random', 'alice', 'The train is late today.', 0), ('random', 'bob', 'Anyone selling a bike?', 0),
    ('random', 'eli', 'Good morning all.', 0), ('random', 'dana', 'It is raining again.', 0), ('random', 'alice', 'Can someone water my plants?', 0),
    ('product', 'spambot', 'Win a free phone, click here!', 0), ('product', 'newsbot', 'Daily news: 12 new articles.', 0), ('product', 'spambot', 'Please fix your SEO with our tool.', 0),
    ('github', 'statsbot', 'Weekly report: 14 stars.', 0), ('github', 'statsbot', 'Weekly report: 3 forks.', 0), ('product', 'newsbot', 'Daily news: 9 new articles.', 0),
    ('product', 'alice', 'The new UI looks clean.', 0), ('product', 'bob', 'Nice work on the release, everyone.', 0), ('product', 'chen', 'I use it every day now.', 0),
    ('product', 'dana', 'See you all at the demo on Friday.', 0), ('product', 'eli', 'Thanks, that answers my question.', 0), ('product', 'bob', 'The meeting moved to 3 pm.', 0),
    ('product', 'chen', 'I agree with Alice.', 0), ('product', 'alice', 'Version 2 was released last week.', 0),
    ('product', 'alice', 'The page sometimes goes blank when I switch sessions.', 1), ('product', 'bob', 'Clicking a session in an unfocused window starts a rename.', 1),
    ('product', 'chen', 'Please add separate font settings for code and for the terminal.', 1), ('product', 'dana', 'A single tilde in the output shows up as strikethrough.', 1),
    ('product', 'eli', 'The app crashes when I paste a large image.', 1), ('github', 'alice', 'Please add a null-check test case here.', 1),
    ('github', 'bob', 'The unit test fails on the main branch.', 1), ('github', 'chen', 'Can you put the extra settings into a collapsible section?', 1),
    ('product', 'dana', 'Dark mode does not work in the settings window.', 1), ('github', 'eli', 'The install guide has a typo in step 3.', 1)]


def fast(group, sender, text):
    """Stage 1, the Fast Path: exact questions that code can answer. No meaning is read."""
    if group not in WATCHED: return False          # a group that the agent does not watch
    if sender not in TEAM: return False            # a sender who is not on the list
    return True


PROMPT = ('You watch a team chat for a software agent. Answer Yes if the message reports a problem with the software or asks for a change '
          'to the software. Answer No if it is small talk, praise, news or planning.\n\nMessage: {}\n\nAnswer Yes or No.')

with heavy('sa_part3'):
    tok = AutoTokenizer.from_pretrained(NAME, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(NAME, dtype=torch.float16, local_files_only=True).to('mps').eval()
    YES, NO = (tok.encode(w)[0] for w in ('Yes', 'No'))

    def slow(text):
        """Stage 2, the Slow Path: one model call. Yes if the model prefers the word Yes to the word No."""
        ids = tok.apply_chat_template([dict(role='user', content=PROMPT.format(text))], add_generation_prompt=True, return_tensors='pt', return_dict=True).to('mps')
        with torch.no_grad(): out = model(**ids, logits_to_keep=1).logits[0, -1]
        return bool((out[YES] > out[NO]).item()), ids['input_ids'].shape[1]

    for _ in range(3): slow('warm up')
    judged, times, size = [], [], []
    for g, s, text, want in MESSAGES:                 # the model judges every message, so that we can compare
        t = time.perf_counter(); yes, n = slow(text); times.append(time.perf_counter() - t); judged.append(yes); size.append(n)
t = time.perf_counter()
for _ in range(1000):
    passed = [fast(g, s, x) for g, s, x, _ in MESSAGES]
code = (time.perf_counter() - t) / 1000 / len(MESSAGES)
each = statistics.median(times)
want = [m[3] for m in MESSAGES]
both = [p and j for p, j in zip(passed, judged)]
score = lambda said: (sum(a and b for a, b in zip(said, want)), sum(a and not b for a, b in zip(said, want)), sum(b and not a for a, b in zip(said, want)))
log(f'Our test: 40 messages that we wrote, {sum(want)} of them need work. Slow Path: {NAME} on this Mac.')
log('')
log('== Time for one message (code: mean of 40,000 checks; model: median of 40 calls)')
log(f'  Fast Path, code     {code * 1e6:10.2f} microseconds')
log(f'  Slow Path, model    {each * 1e6:10,.0f} microseconds   ({min(size)} to {max(size)} tokens to read)')
log('')
log(f'  {"who judges":<26}{"model calls":>12}{"found":>8}{"false alarms":>14}{"missed":>8}')
rows = {}
for name, said, calls in (('model alone', judged, 40), ('code alone', passed, 0), ('code, then model', both, sum(passed))):
    rows[name] = [calls, *score(said)]; log(f'  {name:<26}{calls:12d}{rows[name][1]:5d}/{sum(want)}{rows[name][2]:14d}{rows[name][3]:8d}')
log('')
for name, said in (('model alone', judged), ('code, then model', both)):
    for m, a in zip(MESSAGES, said):
        if a != bool(m[3]): log(f'  {name}: {"false alarm" if a else "missed"}: [{m[0]}, {m[1]}] {m[2]}')
save('sa_part3_filter', dict(model=NAME, code_s=code, model_s=each, rows=rows, judged=judged, passed=sum(passed), n=len(MESSAGES), tokens=[min(size), max(size)]))
