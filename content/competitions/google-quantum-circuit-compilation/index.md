---
title: "Verifiable Quantum Circuit Compilation"
description: "Google Quantum AI's Kaggle contest: rewrite three quantum programs so they need less hardware and still give the exact answer. My entry and build log."
platform: Kaggle
host: Google Quantum AI
type: Research competition
url: https://www.kaggle.com/competitions/google-verifiable-quantum-circuit-compilation
deadline: 2027-01-20
prize: "$150,000"
status: active
my_status: "On the board with the best public circuits. My own generator passes the checker on one task, but costs 2.7 times more than the best public circuit."
best_score: "33.64372 on the public leaderboard (best public circuits, checked locally first)"
reference_score: "1.0 for Google's reference circuits; 36.65 for the leading team on 19 December 2026"
topics: [Quantum computing, Circuit optimisation, Reversible arithmetic]
accent: "#5cc4cf"
order: 2
---

Google Quantum AI published three quantum circuits and one question: can you build circuits that do the same job with less hardware? The jobs are a phase that depends on an inverse square root, a decoder for an error-correcting code, and a chemistry calculation for a molecule called FeMoCo.

Every entry is tested by a checker that Google released with the data. A circuit that gives one wrong answer scores nothing. A correct circuit is scored by its cost: how many qubits it holds at once, and how many expensive gates it runs. The final score is a geometric mean over the three tasks: how many times cheaper your circuits are than Google's reference circuits.

Cash prizes have one more condition. You must also release the program that writes your circuit, under an open licence. Uploading a public gate file is enough for a rank, but not for a prize.

This page collects my build log until the final deadline on 20 January 2027.
