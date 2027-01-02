"""Highlighted excerpts for Part 9: §2.5, Equation 7 and Algorithm 1. Pages are 0-based."""
from paper_shots import run

JOBS = [
    dict(name='p9-memory', page=14, anchor='Second, applying Adam to the newly introduced', highlight=['substantially increases', 'optimizer-state memory footprint', 'based update followed by Sinkhorn balancing', 'requires only a momentum buffer'], above=6, end='empirically outperforming Adam.'),
    dict(name='p9-eq7', page=14, anchor='Given the Nesterov momentum update', highlight=['diagonal scaling matri'], above=6, below=92),
    dict(name='p9-equal', page=14, anchor='Thus, the procedure approximately equalizes', highlight=['approximately equalizes the row-wise and column-wise RMS', 'one row corresponds to one token index', 'encodes one hidden feature', 'rows satisfying'], above=6, end='match the update magnitude of Adam.'),
    dict(name='p9-algorithm', page=15, anchor='Algorithm 1 Momentum update', highlight=['an odd number', 'Mask near-zero rows', 'Match the update magnitude of Adam'], above=8, below=322),
    dict(name='p9-heads', page=14, anchor='Muon update. Here, we briefly discuss', highlight=['one preconditioner for all heads', 'different preconditioners for different heads', 'heterogeneity across attention heads', 'outperforms vanilla Muon'], above=6, end='outperforms vanilla Muon.'),
    dict(name='p9-who', page=14, anchor='Basic Configurations.', highlight=['AdamW', 'Muon', 'head-wise Muon for Query and Key weights', 'update also uses Nesterov momentum but does not apply weight decay'], above=6, end='does not apply weight decay.'),
]

if __name__ == '__main__':
    run(JOBS)
