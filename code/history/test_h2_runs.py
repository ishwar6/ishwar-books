# part of test_h2.py: the four longer runs
D = res('h2_depth'); z = lambda k: f"{D[k]['curve'][-1]:.1f}%"; has(f"still makes {z('plain-56')} errors", f"with 20 layers only {z('plain-20')}", f"{z('residual-56')} for 56 layers and {z('residual-20')} for 20")
A = res('h2_attention'); o, q = A['one vector']['mean'], A['soft search']['mean']; has(f'gets {o[2]:.0f}% of the rows right', f'almost none, {o[4]:.1f}%', f'still gets {q[4]:.0f}%')
W = res('h2_words'); k = W['sums']['king-man+woman']; has(f"on {W['tokens'] / 1e6:.0f} million words"); ok([a for a, _ in k['without']].index('queen') == 2 and k['all'][0][0] == 'king', 'queen third'); ok('rome' not in str(W['sums']['paris-france+italy']), 'rome'); ok('river' not in str(W['near']['bank']), 'bank')
has(f'| {10 * w[0]:.2f} |', f'| {20 * w[1]:.2f} |', f'| {30 * w[2]:.2f} |')
F4 = res('h2_four'); q = F4['duels']; has(f"only {F4['acc']:.0f}% of the time", f"scores {q['search v network']:.0f}% against the network", f"scores {q['both v network']:.0f}% against the network alone and {q['both v search']:.0f}% against the search alone", f"search with {F4['sims']} looks", f"results of {F4['n']} games each")
