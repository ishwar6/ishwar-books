"""Print the score summary of one PLE dev-task grader report (verifier/ folder of a run).
Usage: python3 grader_summary.py <verifier dir>"""
import json, os, sys

d = sys.argv[1]
m = json.load(open(os.path.join(d, 'metrics.json')))
p = json.load(open(os.path.join(d, 'paper_score.json')))
print('scenarios graded       ', len(m['scenarios']))
print('share of checks passed  ', round(m['mean_p'], 3))
print('every hard check passed ', m['feasible_all_scenarios'])
print('cost efficiency (O)     ', round(m['objective_raw'], 3))
print('cost credit paid        ', m['objective_paid'])
print('register precision      ', round(m['register']['precision'], 3))
print("item score  0.4p + 0.6*G*O'  =", round(p['reward'], 3))
