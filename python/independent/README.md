# Independent implementation (Python)

A second implementation, written separately from `python/paper`, used for Fig. 2 and supplementary Tables S6–S10.
It shares no code with `python/paper`; the nominal and random geometries are defined identically.

| file | content |
|---|---|
| `doalib.py` | array and scenarios (a(θ)_n = exp(jπ n sin θ), n = 0..N−1), structured model with the same parametrization as `python/paper/w07_core.py`, Fisher scoring, structured and unstructured SML sandwich theory, CRB_X (Whittle), data generation (AR(1) Gaussian or AR(1)-filtered QPSK), AMUSE, forward-backward pencil, PDML Gauss–Newton, Algorithm-1 start, MODE (two-step root-WSF, conjugate-symmetric polynomial), MODE start (rank-reduction association, least-squares gains and powers), evaluation helpers |
| `mclib.py` | unstructured sandwich with equilibrated inversion; Monte Carlo driver (Algorithm 1, MODE, MODE start + one SML step, SML iteration from the truth); summaries |
| `chainlib.py` | steps (ii)–(iii) of the chain as stated in the paper: pencil and split starts (±0.3/N and ±0.6/N in sin θ, close pairs re-split), 8 PDML Gauss–Newton steps each, the L = 3 best by the PDML residual, projected least-squares gains and two SML steps per combination, SML check with margin κ = 10. Steps (iv)–(v) are not implemented here. |
| `run_12B.py` | Fig. 2 (`fig_struct.pdf`) and Tables S6–S8 (structured vs unstructured bounds, MODE, white and non-Gaussian sources, close spectra): `python3 run_12B.py [outdir]`, about 3 minutes on one core |
| `run_extra.py` | Tables S9–S10 (N = 32; K = 3 with and without the safeguards; array gain and phase errors at 20 dB with the fit test): `python3 run_extra.py [outdir]`, about 2–3 minutes on one core |

Both scripts write their numbers and figures to `outdir` (default: a `results_*` folder next to the script).

Checks done with this code: the theory values equal `python/paper/reference/res_chk_id.txt` to two decimals;
the score agrees with finite differences to 7.9e-10 (relative); the unstructured CRB computed from the full Fisher
matrix equals the Stoica–Nehorai expression (relative difference ≤ 7e-4 up to 20 dB); the high-SNR limits of both
bounds agree to 3e-5 at 50 dB. Both scripts were re-run from scratch and reproduced every number of Fig. 2 and
Tables S6–S10.
