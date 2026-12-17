# Projected deterministic ML after SOBI (Section IV; Tables S1–S4)

Python 3 with NumPy and SciPy. Run every script from inside `code/` (`cd python/pdml/code`). Summaries are printed
to the terminal; result files (`.json`, `.npy`) are written to `../logs/`. Theorem, proposition and lemma numbers
refer to the paper.

| script | content | paper item |
|---|---|---|
| `core.py` | model (ULA, N = 16), Whittle Fisher information (full, and rotated into signal/noise blocks), PDML covariance C_k (Theorem 7), iid-SML sandwich covariance, κ; simulation (data, AMUSE/SOBI, joint diagonalization, matching, DML Gauss–Newton with backtracking) | — |
| `final.py` | closed-form leakage information, the matrix B_s, the certificates c*, c, c̄ and the scalar bound | Theorems 8–9 |
| `run_theory.py` | decomposition of J_X vs the full Whittle matrix; identity of Theorem 7; PDML, SML and CRB_X vs SNR | Table S1 |
| `run_prop1.py` | Proposition 3 (SML ≡ DML for one group) by brute-force SML | Table S1 |
| `check_cross.py` | closed-form cross blocks of B_s; correlation between the separated groups | Table S1 |
| `run_final_A.py` | SNR sweep, certificate chain, O(σ⁴) remainder, exactness for K = 1 (Corollary 1) | Table S1 |
| `run_final_B.py` | the 36 configurations (group spacing, ρ₂, Doppler, K = 3, 16 random geometries) | Table S1 |
| `run_final_D.py` | SNR required for a worst-angle loss ≤ δ | Table S3 |
| `complexity_final.py` | operation counts | Table S4 |
| `run_mc_sweep.py`, `run_mc_final.py`, `run_mc3.py` (uses `run_mc.py`) | Monte Carlo/theory ratios of SOBI+PDML | Table S2; noise-subspace variance of Lemma 4 in Table S1 |
| `diag30.py` | high-SNR Monte Carlo, also with the true Y₋ₖ in place of Ŷ₋ₖ | Table S1 (Lemma 3) |
| `run_mc2.py` | further Monte Carlo runs (0 dB; 2000 trials at 20 dB; T = 5000) | — |

Each script runs in seconds; `run_mc_sweep.py` takes about 2 minutes and `run_mc3.py` about 1 minute on one core.

Re-check (December 2026, outputs in `reference/`): Tables S2–S4 are reproduced exactly. In Table S1 the substantive
rows are reproduced exactly (O(σ⁴) remainder 6.6e-3 / 6.7e-4 / 6.7e-5; certificate chain in 36/36 configurations with
minimum ratio 0.61; K = 1 within 7e-11; noise-subspace variance ratio 0.99–1.03; MSE 1.024 vs 1.025 with the true
Y₋ₖ). The rows that report round-off errors (between 1e-15 and 1e-12) agree in order of magnitude; their leading
digits depend on the numerical library.
