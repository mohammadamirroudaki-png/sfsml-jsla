# Far-path removal by windows and beams (Section S-VI; Tables S14–S17)

Python 3 with NumPy and SciPy. Run every script from inside this folder (`cd python/window`). `opt_windows.json`
(oracle-optimal windows, written by `opt_windows.py`) and `tables.json` (written by `tables.py`) are inputs of other
scripts and are included.

| script | content | paper item |
|---|---|---|
| `core05.py` | far-path removal blocks (direct injection, SINR window, optimal window) and their first-order theory in the SOBI-domain model of Section IV | — |
| `verify05.py` | numerical checks of the identities of Section S-VI (machine-precision checks) | Section S-VI |
| `tables.py`, `tables32.py` | information loss and error ratio for N = 16 (200 geometries) and N = 32 | Table S14 |
| `eta.py` | information loss η with the far angles known | Table S14 |
| `opt_windows.py` | oracle-optimal windows at the nominal geometry (writes `opt_windows.json`, about 1 minute) | Table S14, column "Opt." |
| `opt_robust.py` | optimal windows frozen and used on the 200 geometries | Table S14, column "Frozen" |
| `sinr_loading.py` | loading of the SINR window and the bias with the element noise as loading | Table S15 |
| `mc_pipe05.py`, `mc_report.py` | Monte Carlo of the full chain: `python3 mc_pipe05.py 1500 44 0.01` (20 dB) and `python3 mc_pipe05.py 1500 33 0.1` (10 dB), about 3 minutes each; then `python3 mc_report.py mc_pipe05_1500_44_0.01.json 0.01` and `python3 mc_report.py mc_pipe05_1500_33_0.1.json 0.1` | Table S16 |
| `cost05.py` | per-group operation counts and speed-ups | Table S17 |
| `coupling.py`, `t_mono.py`, `t_mono2.py` | coupling between near and far estimates; monotonicity checks of the same-data covariance | Section S-VI |

`reference/` holds the outputs of the run used for the paper (`*.txt`), the two Monte Carlo result files of
Table S16 and their reports.

Re-check (December 2026): `tables.py`, `tables32.py`, `eta.py`, `opt_robust.py`, `sinr_loading.py`, `coupling.py`
and `cost05.py` reproduce their reference outputs character for character; `opt_windows.py` does so except one
optimum (0.002 instead of 0.004 dB, optimizer tolerance); the Monte Carlo results of Table S16 are reproduced to a
relative difference of 2e-8. `verify05.py`, `t_mono.py` and `t_mono2.py` differ only in machine-precision residuals
and in borderline counts (e.g. 46 instead of 47 of 300).
