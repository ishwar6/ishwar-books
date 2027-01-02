"""Pull the plug on a worker, for real. A child process does ten steps and writes each finished step to a small SQLite file.
We kill it with SIGKILL after about six steps and start a new one. We do the same with a worker that keeps its notes only in memory.
Our test, on one Mac, with our own child processes.   python sa_part6_crash.py"""
import os, signal, sqlite3, subprocess, sys, tempfile, time
STEPS, EACH = 10, 0.15


def child(mode, path, stop):
    db = sqlite3.connect(path); done = 0
    if mode == 'database': done = db.execute('select count(*) from session').fetchone()[0]        # wake up and read the log
    print(f'starts at step {done + 1}', flush=True)
    for k in range(done + 1, STEPS + 1):
        time.sleep(EACH)                                  # the work of one step
        if mode == 'database': db.execute('insert into session values (?)', (k,)); db.commit()
        print(f'step {k}', flush=True)
        if k == 6 and done == 0 and stop == 'stop': sys.stdin.read()              # worker 1 waits here until it is killed


if len(sys.argv) > 1: child(*sys.argv[1:]); sys.exit()
from common import Log, save
log = Log('sa_part6_crash'); out = {}
log(f'Our test: {STEPS} steps of {EACH} s. We kill the process after its step 6, then start a new one.')
with tempfile.TemporaryDirectory() as d:
    for mode in ('memory', 'database'):
        path = os.path.join(d, mode + '.db'); db = sqlite3.connect(path); db.execute('create table session (step integer)'); db.commit(); db.close()
        start = lambda stop: subprocess.Popen([sys.executable, os.path.abspath(__file__), mode, path, stop], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
        log(''); log(f'== notes kept in: {mode}')
        p = start('stop'); seen = []
        for line in p.stdout:
            seen.append(line.strip())
            if line.strip() == 'step 6': p.send_signal(signal.SIGKILL); break
        p.wait(); p.stdout.close(); log(f'  worker 1: {seen[0]}, finished {len(seen) - 1} steps, killed (exit code {p.returncode})')
        q = start('go on'); again = q.communicate()[0].split('\n')[:-1]
        log(f'  worker 2: {again[0]}, finished {len(again) - 1} steps'); out[mode] = [len(seen) - 1, len(again) - 1]
        log(f'  steps done in total: {sum(out[mode])} for a task of {STEPS}')
save('sa_part6_crash', out)
