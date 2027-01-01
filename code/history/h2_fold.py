"""Score an AlphaFold prediction the way CASP does. GDT: lay the predicted chain on the measured one, then count how many
amino acids are within 1, 2, 4 and 8 angstroms. Predictions: AlphaFold database. Measured shapes: Protein Data Bank."""
import json
import numpy as np
from h2_common import Log, save, get
log = Log('h2_fold')
CUTS = (1, 2, 4, 8)
AA = dict(ALA='A', ARG='R', ASN='N', ASP='D', CYS='C', GLN='Q', GLU='E', GLY='G', HIS='H', ILE='I', LEU='L', LYS='K', MET='M', PHE='F', PRO='P', SER='S', THR='T', TRP='W', TYR='Y', VAL='V')


def chain(path, ch='A'):
    s, xyz, b, seen = '', [], [], set()
    for l in open(path):
        if l.startswith('ENDMDL'): break
        if l.startswith('ATOM') and l[12:16].strip() == 'CA' and l[21] == ch and l[16] in ' A' and l[22:27] not in seen and l[17:20] in AA:
            seen.add(l[22:27]); s += AA[l[17:20]]; xyz.append([float(l[30:38]), float(l[38:46]), float(l[46:54])]); b.append(float(l[60:66]))
    return s, np.array(xyz), np.array(b)


def align(a, b):
    """Needleman and Wunsch: match 2, mismatch -1, gap -2. Returns pairs of positions with the same amino acid."""
    n, m = len(a), len(b); D = np.zeros((n + 1, m + 1)); D[:, 0] = -2 * np.arange(n + 1); D[0] = -2 * np.arange(m + 1)
    for i in range(1, n + 1):
        for j in range(1, m + 1): D[i, j] = max(D[i - 1, j - 1] + (2 if a[i - 1] == b[j - 1] else -1), D[i - 1, j] - 2, D[i, j - 1] - 2)
    i, j, out = n, m, []
    while i and j:
        if D[i, j] == D[i - 1, j - 1] + (2 if a[i - 1] == b[j - 1] else -1):
            i, j = i - 1, j - 1
            if a[i] == b[j]: out.append((i, j))
        elif D[i, j] == D[i - 1, j] - 2: i -= 1
        else: j -= 1
    return np.array(out[::-1])


def lay(P, Q):
    """Kabsch: the rotation and shift that lay P on Q with the smallest mean square distance."""
    p, q = P.mean(0), Q.mean(0); U, _, Vt = np.linalg.svd((P - p).T @ (Q - q)); d = np.sign(np.linalg.det(U @ Vt)); R = U @ np.diag([1, 1, d]) @ Vt
    return lambda X: (X - p) @ R + q


def gdt(P, Q):
    """For each cutoff, try many starts and keep the placement with the most close pairs (a search: it can miss the very best one)."""
    n, best = len(P), {c: 0 for c in CUTS}
    for w in (4, 8, 16, 32, n):
        for s in range(0, n - w + 1, max(1, w // 4)):
            for c in CUTS:
                i = np.arange(s, s + w)
                for _ in range(12):
                    d = np.linalg.norm(lay(P[i], Q[i])(P) - Q, axis=1); k = np.flatnonzero(d <= c); best[c] = max(best[c], len(k))
                    if len(k) < 3 or np.array_equal(k, i): break
                    i = k
    return {c: 100 * v / n for c, v in best.items()}


toy = [0.5, 1.5, 3.0, 9.0]; s = [100 * sum(d <= c for d in toy) / 4 for c in CUTS]
log('by hand: four amino acids, 0.5, 1.5, 3.0 and 9.0 angstroms away'); log('share within 1, 2, 4, 8:', *s, ' GDT =', sum(s) / 4); log('')
log('protein                       measured   pairs    <=1    <=2    <=4    <=8     GDT    RMSD'); out = {}
for name, up, pdb, ch in (('carbonic anhydrase 2', 'P00918', '2CBA', 'A'), ('calmodulin, open', 'P0DP23', '1CLL', 'A'), ('calmodulin, holding a peptide', 'P0DP23', '1CDL', 'A')):
    info = json.load(open(get(f'https://alphafold.ebi.ac.uk/api/prediction/{up}', f'{up}.json')))
    info = next(x for x in info if x['modelEntityId'] == f'AF-{up}-F1'); a, P, plddt = chain(get(info['pdbUrl'], f'AF-{up}.pdb')); b, Q, _ = chain(get(f'https://files.rcsb.org/download/{pdb}.pdb', f'{pdb}.pdb'), ch)
    k = align(a, b); P, Q = P[k[:, 0]], Q[k[:, 1]]; g = gdt(P, Q); M = lay(P, Q)(P); r = float(np.sqrt(((M - Q) ** 2).sum(1).mean())); t = sum(g.values()) / 4
    out[pdb] = dict(name=name, uniprot=up, tool=info['toolUsed'], version=info['latestVersion'], n=len(k), within=g, gdt=t, rmsd=r, plddt=float(plddt[k[:, 0]].mean()), pred=M.round(2).tolist(), real=Q.round(2).tolist())
    log(f'{name:30s} {pdb}     {len(k):4d}  ' + '  '.join(f'{g[c]:5.1f}' for c in CUTS) + f'   {t:5.1f}   {r:5.2f}')
log(''); log('GDT from 0 to 100. RMSD in angstroms after one placement of the whole chain.'); save('h2_fold', out)
