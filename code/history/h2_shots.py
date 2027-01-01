"""Paper excerpt and terminal pictures of source part 2, in public/img/writings/history/."""
import os, sys
H = os.path.dirname(os.path.abspath(__file__)); IMG = os.path.join(H, '..', '..', 'public', 'img', 'writings', 'history')
sys.path[:0] = [os.path.join(H, '..', 'papers', 'bert'), os.path.join(H, '..', 'papers', 'deepseek-v32')]
import termshot
termshot.HERE, termshot.OUT = H, IMG
for n in ('h2_return', 'h2_eye', 'h2_depth', 'h2_words', 'h2_attention', 'h2_four', 'h2_fold'):
    if os.path.exists(os.path.join(H, 'results', n + '_stdout.txt')) and (len(sys.argv) < 2 or n in sys.argv): termshot.render(n)
if len(sys.argv) < 2 or 'paper' in sys.argv:
    import paper_shots
    paper_shots.OUT, paper_shots.CACHE = IMG, __import__('os').path.join(__import__('tempfile').gettempdir(), 'history_dl/h2')
    paper_shots.run([dict(name='h2-fukushima', arxiv_id='fukushima1980', page=0, column='full', anchor='A neural network model for a mechanism of visual pattern recognition is proposed', above=4,
        highlight=['"learning without a teacher"', 'based on the geometrical similarity (Gestalt) of their shapes without affected by their positions', 'similar to the hierarchy model of the visual nervous system proposed by Hubel and Wiesel'], end='visual nervous system proposed by Hubel and Wiesel.')])
