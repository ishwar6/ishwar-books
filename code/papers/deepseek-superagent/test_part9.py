"""Checks Part 9: runs the key toy again and compares the code on the page with the script. Usage: python test_part9.py"""
import ast, re, textwrap
from checks import page, res
import sa_part9_key as toy
s, says = page(9); src = open(toy.__file__).read()
send = next(n for c in ast.parse(src).body if isinstance(c, ast.ClassDef) for n in c.body if isinstance(n, ast.FunctionDef) and n.name == 'send')
assert ast.dump(send) == ast.dump(ast.parse(re.search(r'```python\n(.*?)```', s, re.S)[1]).body[0]), 'the page shows other code than the script'
servers, seen, key = toy.scenario(); leak = '\n'.join(seen)                          # play the whole scene again
assert servers == {'git.example': [f'key={toy.REAL}'], 'other.example': []} and toy.REAL not in leak and key in leak and toy.REAL not in key
d = res('sa_part9_key'); assert d == dict(git=[f'key={toy.REAL}'], other=[], real_leaked=False, standin_leaked=True)
assert len(re.findall(r'^### \d\. ', s, re.M)) == 4; says('Three places for work', 'At most 100 words', '8c32a9d', '2 January 2027')
print('part 9: all checks passed')
