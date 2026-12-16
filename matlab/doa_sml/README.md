# doa_sml — MATLAB / GNU Octave implementation

MATLAB code for *Search-Free Stochastic ML Joint Localization and Association of Independent Sources With
Coherent Multipath*. Written for MATLAB R2019b or later; `test_all` and a short run of every script below were
checked with GNU Octave 8.4. **No toolboxes are needed** (chi-square quantiles via `gammaincinv`, percentiles via
`prctile_`).

## Quick start
```matlab
cd matlab/doa_sml
test_all            % deterministic checks + smoke tests, about 1 minute
```
`test_all` prints the theory values of the paper (iid-SML/CRB_X, worst angle: 2.17/0.51/0.06/0.01 dB, and
PDML/CRB_X: 4.19/1.49/0.21/0.02 dB at 0/10/20/30 dB), noise-free errors of order 1e-14, and the identity
"SML score = beam form" to about 1e-15.

## Scripts for the paper
Set `nrun` (and `ngeo`, `snrs` where used) before calling a script to change the run counts, e.g.
`nrun = 20; run_alg1_table`.

| script | paper item | default runs |
|---|---|---|
| `run_fig1`          | Fig. 1 (MSE vs SNR, estimated path counts, baselines, bounds) | 120 per SNR |
| `run_alg1_table`    | Table V (Algorithm 1, n_GN = 0..3) | 150 per SNR |
| `run_Tsweep`        | Table II (PDML start, one step, converged, SML) | 400 per configuration |
| `run_random`        | Table III, rows 1–5 (failure, better, MSE median, well-posed subset) | 60 geometries × 8 runs |
| `run_onestep_check` | uniform one-step check (Theorem 10, Corollary 2) | 60 per SNR |
| `run_mp_card`       | Table S5 (pencil error: leakage part and noise part) | 200 per SNR |

The random-number generators of MATLAB/Octave and of the Python code used for the paper differ, so these scripts
reproduce the paper's numbers statistically (within the Monte Carlo precision), not digit for digit. The paper's
numbers were produced with the Python scripts in `python/paper`; the top-level README says which of them were
re-run and matched digit for digit.

## Main functions
| file | content |
|---|---|
| `algorithm1.m` | Algorithm 1: AMUSE → forward-backward pencil per source → n_GN PDML Gauss–Newton steps → projected-LS gains → one SML-monopulse step |
| `final_chain.m` | full chain: capture (pencil and split starts refined by PDML-GN), SML check over candidate combinations, wider capture triggered by the fit test |
| `select_order.m` | nested residual test for the number of paths of one source |
| `amuse.m`, `sobi_jd.m`, `joint_diag.m` | separation with noise-corrected whitening |
| `pencil_fb.m`, `pdml_gn.m`, `pdml_res.m`, `capture_cands.m`, `joint_select.m`, `start_from_angles.m` | blocks of the chain |
| `lr_stat.m`, `chi2q.m` | goodness-of-fit statistic and chi-square quantile |
| `sml_model.m`, `sml_pack.m`, `sml_unpack.m`, `sml_V.m`, `sml_dR.m`, `sml_loglik.m`, `sml_score_fisher.m`, `sml_score_beams.m`, `sml_scoring.m` | structured SML model, likelihood, score (Fisher and beam forms) and scoring iterations |
| `crb_x.m`, `sandwich_theta.m`, `pdml_C.m` | CRB_X (Whittle), asymptotic covariance of iid-SML and of PDML |
| `scenario.m`, `random_geometry.m`, `gen_data.m`, `ar1.m`, `steer.m`, `dsteer.m` | geometries, data and array model |
| `fbss_esprit.m` | baseline: forward-backward spatial smoothing + LS-ESPRIT |
| `err_sorted.m`, `err_assign.m`, `sd_sorted.m`, `match_cols.m`, `median_.m`, `prctile_.m`, `pperp.m` | evaluation helpers |
