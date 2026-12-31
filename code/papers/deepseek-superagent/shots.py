"""Render results/superagent_sim_stdout.txt as a terminal screenshot with the site's shared termshot tool.

    python shots.py   ->  public/img/papers/deepseek-superagent/superagent_sim-run.png
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..', 'agents'))
import termshot  # noqa: E402  (code/agents/termshot.py, used as is)

termshot.HERE = HERE
termshot.OUT = os.path.join(HERE, '..', '..', '..', 'public', 'img', 'papers', 'deepseek-superagent')
termshot.render('superagent_sim', title='python superagent_sim.py', max_lines=70)
