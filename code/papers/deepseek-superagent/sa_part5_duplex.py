"""Two agent loops, really run with Python's asyncio. A slow tool takes 6 seconds. Two seconds after the start, a second message comes in.
The blocking loop waits for the tool. The asynchronous loop starts the tool and goes on reading its inbox.
Our test. The model is a timer of 0.3 seconds, no model is called.   python sa_part5_duplex.py"""
import asyncio, time
from common import Log, save
log = Log('sa_part5_duplex')
MODEL, TOOL, SECOND = 0.3, 6.0, 2.0
result = {}


async def think(): await asyncio.sleep(MODEL)            # stands for one model call


async def npm_test():
    await asyncio.sleep(TOOL); return 'tests passed'


async def people(inbox):
    await inbox.put('message 1: run the tests'); await asyncio.sleep(SECOND); await inbox.put('message 2: is the font task done?')


async def blocking(inbox, say):
    for _ in range(2):
        m = await inbox.get(); say(f'reads {m}'); await think()
        if 'tests' in m:
            say('calls run() and waits'); done = await npm_test(); await think(); say(f'answers 1: {done}')
        else: say('answers 2'); result[mode] = time.perf_counter() - t0 - SECOND


async def full_duplex(inbox, say):
    async def background(): await inbox.put('event: ' + await npm_test())     # the result comes back as one more message
    for _ in range(3):
        m = await inbox.get(); say(f'reads {m}'); await think()
        if 'run the tests' in m: task = asyncio.create_task(background()); say('calls start(), gets "Started"')
        elif m.startswith('event'): say(f'answers 1: {m[7:]}')
        else: say('answers 2'); result[mode] = time.perf_counter() - t0 - SECOND


log(f'Our test: the tool takes {TOOL:.0f} s, one model call {MODEL} s (a timer), message 2 comes after {SECOND:.0f} s.')
for mode, loop in (('run(), blocking', blocking), ('start(), full duplex', full_duplex)):
    log(''); log(f'== {mode}')
    async def main():
        global t0
        inbox = asyncio.Queue(); t0 = time.perf_counter()
        say = lambda s: log(f'  {time.perf_counter() - t0:4.1f} s  {s}')
        asyncio.create_task(people(inbox)); await loop(inbox, say)
    asyncio.run(main()); log(f'  message 2 waited {result[mode]:.1f} s for its answer')
save('sa_part5_duplex', dict(model=MODEL, tool=TOOL, second=SECOND, wait=list(result.values())))
