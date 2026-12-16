# Python code used for the paper's numbers

Run every script from inside this folder (`cd python/paper`). Scripts write their results (`.pkl`, `.npz`,
`.pdf`) into the current folder; the `an_*.py` / `make_*.py` scripts read them. Random seeds are fixed inside the
scripts, except `mc_T.py`, which takes the seed on the command line. Reference outputs are in `reference/`.

## Modules
| file | content |
|---|---|
| `lb_core.py` | ULA model, nominal and random geometries, AR(1) data, SOBI with noise-corrected whitening (Cardoso–Souloumiac joint diagonalization), window operators, phase-monopulse lobe iteration and its closed forms (Jacobian, error functionals, asymptotic covariance), PDML covariance `pdml_C` |
| `lb_final.py` | lower branch, fast and complete variants, residual test with rerun |
| `lb_gen.py` | multi-subarray phase monopulse (BLUE weights), PDML Gauss–Newton `pdml_gn` |
| `nuis.py` | variant of the lobe map in which the other separated signatures enter as nuisance columns |
| `w07_core.py` | structured SML model, likelihood, score (Fisher and beam forms), Fisher scoring ("SML monopulse"), sandwich covariance, CRB_X |
| `w07_theory.py` | vectorised sandwich covariance and CRB_X |
| `mp07.py` | single-snapshot forward-backward matrix pencil |
| `capture.py` | capture stage: pencil + split / re-split starts refined by PDML-GN, best candidates by the PDML residual; wider set for the second capture |
| `sml_select.py` | SML check over candidate combinations (margin κ) |
| `final_chain.py` | full chain: capture, SML check, goodness-of-fit test and wider capture |
| `order_sel.py` | nested residual test for the number of paths |
| `closed_form.py` | AMUSE, joint pencil over all signatures, path-to-source assignment |

## Scripts and paper items
Times are for one core (Python 3.13).

| script(s) | paper item | command | time |
|---|---|---|---|
| `chk_id.py` | theory values (SML theory and PDML vs CRB_X), monopulse form of the SML score | `python3 chk_id.py` | 20 s |
| `chk_thm.py` | numerical check of the Fisher and Hessian bounds used in the proof of Theorem 10 | `python3 chk_thm.py` | < 1 s |
| `chk_onestep.py` | uniformity of the one-step estimator (Theorem 10, Corollary 2) | `python3 chk_onestep.py` | 10 s |
| `mc_fig.py`, `make_fig.py` | Fig. 1 (`fig_mse_snr.pdf`) and the numbers quoted with it; Table III, rows "estimated order: fail." and baselines | `python3 mc_fig.py nom SNR 120` for SNR = −5, 0, …, 30; `python3 mc_fig.py rand SNR 240` for SNR = 0, 10, 20, 30; then `python3 make_fig.py` | 35 s per `nom` SNR, 70 s per `rand` SNR |
| `mc_T.py`, `an_T.py` | Table II | `python3 mc_T.py SNR T 400 SEED` for the eight (SNR, T) pairs, then `python3 an_T.py` (the seeds of the paper's runs were not recorded; `reference/an_T_seeds11-18.txt` used seeds 11–18) | 15–25 s per pair |
| `mc_rescue.py`, `an_rescue.py` | Table III, rows 1–5 | `python3 mc_rescue.py SNR 0 60 8` for SNR = 0, 10, 20, 30, then `python3 an_rescue.py` | 1.5–3 min per SNR |
| `mc_order.py` | Table III, row "order (v), per group" | `python3 mc_order.py SNR rand 240` for SNR = 0, 10, 20, 30 | 0.5–1.5 min per SNR |
| `test_cf2.py` | Table V (Algorithm 1) | `python3 test_cf2.py` | 25 s |
| `mp_card.py` | Table S5 and the pencil row of Table IV | `python3 mp_card.py` | 10 s |
| `make_fig_loss.py` | Fig. S6 (`fig_loss.pdf`) | `python3 make_fig_loss.py` | 25 s |
| `e1_checks.py`, `e1b.py`, `e1b_fix.py`, `gen_check.py` | Table S11 | `python3 e1_checks.py` etc. | < 10 s each |
| `e2_rates.py` | Table S12 | `python3 e2_rates.py` | 5 s |
| `e3_gen.py`, `an_gen.py` | Table S13, rows 1–3 | `python3 e3_gen.py SNR 200` for SNR = 10, 20, 30, then `python3 an_gen.py` | 30 s per SNR |
| `e3_gn.py`, `an_gn.py` | Table S13, rows 4–5 (complete variant, coverage) | `python3 e3_gn.py SNR 200 8` for SNR = 10, 20, 30, then `python3 an_gn.py` | 40 s per SNR |

Auxiliary checks used while developing the method, not tied to a table: `theory_nom.py`, `theory_std.py`
(closed-form accuracy of the lower branch), `nuis.py` (nuisance-column variant), `test_cf.py` (Algorithm 1 with one
joint pencil over all separated signatures instead of one pencil per source).
