"""Draw saved logs as terminal pictures. Usage: python h7_term.py h7_letters [...]  ->  public/img/writings/history/<name>-run.png"""
import importlib.util, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location('termshot', os.path.join(HERE, '../papers/deepseek-v32/termshot.py'))
t = importlib.util.module_from_spec(spec); spec.loader.exec_module(t)
t.HERE, t.OUT = HERE, os.path.join(HERE, '../../public/img/writings/history')
for n in sys.argv[1:]:
    t.render(n)
