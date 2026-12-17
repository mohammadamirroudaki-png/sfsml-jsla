# sfsml-jsla

Code for the paper *Search-Free Stochastic ML Joint Localization and Association of Independent Sources With
Coherent Multipath* by Mohammadamir Roudaki (Department of Electrical and Computer Engineering, Shiraz University).

A uniform linear array receives several independent sources, each over several coherent paths. The paper
estimates the direction of every path and the source it belongs to without a grid search: (i) SOBI separates the
sources; (ii) a matrix pencil with split starts, refined by projected deterministic ML (PDML) Gauss–Newton steps,
captures the paths of each source; (iii) Fisher-scoring ("SML-monopulse") steps on the structured stochastic ML
likelihood finish the estimate, protected by a likelihood check, a goodness-of-fit test with a wider capture, and
(v) a nested test for the number of paths. Algorithm 1 is the explicit form: AMUSE, pencil, three Gauss–Newton
steps, one SML step.

## Contents
| folder | content |
|---|---|
| [`matlab/doa_sml/`](matlab/doa_sml) | MATLAB / GNU Octave implementation of Algorithm 1 and of the full chain, with scripts for the main simulations (no toolboxes) |
| [`python/paper/`](python/paper) | the Python code that produced the paper's numbers |
| [`python/independent/`](python/independent) | a second, independent Python implementation (Fig. 2, Tables S6–S10) |
| [`python/sobi_info/`](python/sobi_info) | Fisher-information analysis of SOBI (Section III, Figs. S1–S5) |
| [`python/pdml/`](python/pdml) | theory and Monte Carlo of projected deterministic ML after SOBI (Section IV, Tables S1–S4) |
| [`python/window/`](python/window) | far-path removal by windows and beams (Section S-VI, Tables S14–S17) |

Each folder has a README with the commands and run times.

## Requirements
- Python 3 with NumPy, SciPy and Matplotlib: `pip install -r requirements.txt`. The results were produced and
  re-checked with Python 3.13, NumPy 2.5.3, SciPy 1.18.1 and Matplotlib 3.11.2.
- MATLAB R2019b or later, or GNU Octave 8.4 (tested). No toolboxes.

## Quick check (about a minute)
```bash
cd python/paper && python3 chk_id.py     # theory values of the paper; compare with reference/res_chk_id.txt
```
```matlab
cd matlab/doa_sml; test_all
```

## Paper items
"Re-checked" means re-run from scratch with this repository (December 2026) and compared with the paper.

**Main paper**

| item | code | re-checked |
|---|---|---|
| theory values (SML theory, PDML and CRB_X; Fig. 1 curves) | `python/paper/chk_id.py`; MATLAB `test_all` | identical |
| Fig. 1 | `python/paper/mc_fig.py` (`nom`), `make_fig.py`; MATLAB `run_fig1` | identical values: the numbers quoted with Fig. 1 in Section V are reproduced exactly |
| Table II | `python/paper/mc_T.py`, `an_T.py`; MATLAB `run_Tsweep` | statistically: the seeds of the original runs were not recorded (`reference/res_T.txt` is their output); a re-run with seeds 11–18 (`reference/an_T_seeds11-18.txt`) shows the same pattern, with differences of at most 0.2 dB, within the Monte Carlo error |
| Table III | `python/paper/mc_rescue.py` + `an_rescue.py` (rows 1–5), `mc_order.py` (order row), `mc_fig.py` (`rand`) + `make_fig.py` (other rows); MATLAB `run_random` (rows 1–5) | identical |
| Table IV | compiled from Tables III and S5 and the operation counts of Proposition 7 | — |
| Table V | `python/paper/test_cf2.py`; MATLAB `run_alg1_table` | identical |
| Fig. 2 | `python/independent/run_12B.py` | identical numbers |
| Theorem 10, Corollary 2 (uniform one-step check) | `python/paper/chk_onestep.py`; MATLAB `run_onestep_check` | — |

**Supplement**

| item | code | re-checked |
|---|---|---|
| Section III theorems | `python/sobi_info/code/val*.py`, `thm*.py`, `kappa_check.py` | — |
| Figs. S1–S5 | `python/sobi_info` | identical when drawn from the original result files (`results_original/`). Re-computing the results reproduces Figs. S2 and S5 pixel for pixel and Figs. S1, S3 and S4 except points at the level of floating-point round-off (relative values of 1e-10 and below, e.g. the 30 and 35 dB points of the lag-truncation curve in Fig. S1) |
| Fig. S6 | `python/paper/make_fig_loss.py` | identical |
| Table S1 | `python/pdml` (`run_theory.py`, `run_prop1.py`, `check_cross.py`, `run_final_A.py`, `run_final_B.py`, `diag30.py`, `run_mc3.py`) | identical in its substantive rows; the rows that report round-off errors (1e-15 to 1e-12) agree in order of magnitude |
| Table S2 | `python/pdml` (`run_mc_sweep.py`, `run_mc_final.py`, `run_mc3.py`) | identical |
| Table S3 | `python/pdml/code/run_final_D.py` | identical |
| Table S4 | `python/pdml/code/complexity_final.py` | identical |
| Table S5 | `python/paper/mp_card.py`; MATLAB `run_mp_card` | identical |
| Tables S6–S8 | `python/independent/run_12B.py` | identical |
| Tables S9–S10 | `python/independent/run_extra.py` | identical |
| Table S11 | `python/paper/e1_checks.py`, `e1b.py`, `e1b_fix.py`, `gen_check.py` | same orders of magnitude: these are round-off and finite-difference errors, whose leading digits depend on the numerical library |
| Table S12 | `python/paper/e2_rates.py` | identical |
| Table S13 | `python/paper/e3_gen.py` + `an_gen.py`, `e3_gn.py` + `an_gn.py` | identical |
| Lemma S3 (bounds used in the proof of Theorem 10) | `python/paper/chk_thm.py` | — |
| Table S14 | `python/window` (`tables.py`, `eta.py`, `opt_windows.py`, `opt_robust.py`) | identical |
| Table S15 | `python/window/sinr_loading.py` | identical |
| Table S16 | `python/window/mc_pipe05.py`, `mc_report.py` | identical (Monte Carlo results agree to a relative 2e-8) |
| Table S17 | `python/window/cost05.py` | identical |

The outputs of the re-checks are in the `reference/` folders and in `python/sobi_info/logs/`.

## Notes on reproducibility
- Random seeds are fixed inside the scripts, except `mc_T.py`, which takes the seed on the command line.
- MATLAB/Octave uses a different random-number generator, so its scripts reproduce the Monte Carlo numbers
  statistically, not digit for digit.
- Numbers at the level of floating-point round-off (residuals near 1e-12, finite-difference errors, curves that
  reach relative values of 1e-10 and below) change in their leading digits between numerical libraries.

## License
MIT; see [LICENSE](LICENSE).

## Citation
See [CITATION.cff](CITATION.cff). Publication details will be added when available.
