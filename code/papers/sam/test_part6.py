"""Checks the pages of Part 6. Usage: python test_part6.py"""
import re
from testlib import OUT, Page
p = Page('part6', ('2408.00714', '2306.14289', '2306.01567', '2304.12306', '2511.16719')); says = p.says
assert 2048 / 256 == 8 and 1024 / 256 == 4; says('2048 / 256 = 8$$')
assert round(130.1 / 21.7) == 6; says('130.1 against 21.7', '6 times faster')
says('0.706 to 0.745', '5.78M', '8 ms', '452 ms', '52.8', '70.4', '1,570,263', '44,000', '0.835', '0.915', '0.753')
log = re.sub(r'\s+', ' ', ' '.join(OUT.values())); mine = []
for l in re.findall(r'^(?:bike|cats) ViT-[HB]: only masks.*$', p.s, re.M):   # the page puts the photo and the model in front of an indented line
    assert l.split(': ', 1)[1] in log, l; mine.append(l)
assert 9996 / 10000 == .9996 and round(1 - .9996, 4) == .0004 and round(70.4 - 52.8, 1) == 17.6 and 1000 / 30 > 33; says('only 0.0004', '= 0.9996$$', 'it is 66.0', '52.8', '70.4', '54.5 to 56.4', 'both models get 60.8', '12 ms', '33 ms', '2048 × 1536')
says('A logit of 0 is a probability of 0.5')
says('37 of 224 survive', 'between 0.1 and 0.9')
p.done(1536, 9996, .9996, .0004, .706, 44000, 320, 2026, lines=mine)
