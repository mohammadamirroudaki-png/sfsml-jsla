# Information content of SOBI (Section III; Figs. S1–S5)

Python 3 with NumPy, SciPy and Matplotlib, one CPU core. Run every script from inside `code/`
(`cd python/sobi_info/code`). Each script finishes in seconds to a few minutes; the whole set takes roughly
30 minutes. All Fisher matrices are per sample (CRB = J⁻¹/T). Theorem, proposition and figure numbers refer to the
paper and its supplement.

## Core modules
| file | content |
|---|---|
| `core.py` | model (ULA; K groups × M coherent paths; AR(1) sources with real or complex coefficients, i.e. Doppler); analytic dR/dφ; Whittle J_X (computed in memory-safe frequency chunks) and Bartlett Ω (covariance and pseudo-covariance); noise-corrected SOBI (AMUSE for any K, closed-form 2×2 joint diagonalization for L > 1, optional anti-Hermitian part); finite-difference Jacobian of the SOBI map; signal/noise block decomposition; closed-form J^SN(Ξ), Ξ_W and Ξ_∞; ε_SN, ε̄ and the certificate of Theorem 6 (`amuse_bound_terms2`) |
| `estimators.py` | data generation (complex AR(1)), sample covariances, downstream estimators (joint WLS, per-group WLS, per-group projected / plain NLS), sandwich covariances |

## Scripts
| script | checks | paper item |
|---|---|---|
| `val1_derivatives_lag_convergence.py` | analytic vs finite-difference derivatives; J_r(L) → J_X | Theorem 2 |
| `val2_block_decomposition.py` | block independence, additivity, closed-form J^SN (real ρ) | Theorem 3 |
| `val3_amuse_exact_loss.py` | information of the implemented SOBI vs J_r(1) − J^SN(Ξ₁ − Ξ₀) | Theorem 4(d) |
| `val4_antihermitian_independence.py` | the anti-Hermitian part is independent of the rest (real ρ) | Theorem 4(d) |
| `val5_complex_rho.py` | complex ρ: derivatives, J_r(L) → J_X, block decomposition, J^SN, Ξ_∞ | Theorem 3 |
| `regress.py` | regression check of the real case | — |
| `thm2_check.py`, `thm2_decay.py` | spectral-projection formula vs Bartlett; geometric decay in the number of lags | Theorem 2, Fig. S4 |
| `kappa_check.py` | high-SNR coefficient κ_i vs the exact loss (needs `sweep_snr.pkl`) | Theorem 5(b) |
| `thm4_general_checks.py` | Doppler (general part of Theorem 4, O(SNR⁻¹)); K = 3 exact identity and SNR⁻² | Theorems 4–5, Fig. S3 |
| `complex_variants.py` | Doppler: Hermitian-only vs Hermitian + anti-Hermitian joint diagonalization | Theorem 5(a), Fig. S3(b) |
| `thm6_rates.py`, `thm6_bound_check.py` | certificate of Theorem 6 on 36 configurations; O(σ⁴) of η_S | Theorem 6, Fig. S3(a) |
| `sweep_snr.py`, `sweep2.py`, `sweep3.py` | SNR, separation, spectral-similarity, number-of-lags and correlation sweeps | Figs. S1, S2, S4 |
| `mc.py`, `mc_omega.py`, `mc_onestep.py`, `mc_onestep0.py` | Monte Carlo | Fig. S5, Proposition 2(c) |
| `make_figs.py`, `make_fig5.py` | figures from the result files, written to `../figures/` | Figs. S1, S2, S4, S5 and S3 |

## Reproducing Figs. S1–S5
```bash
cd python/sobi_info/code
python3 sweep_snr.py; python3 sweep2.py; python3 sweep3.py; python3 mc.py; python3 thm2_decay.py
python3 thm6_bound_check.py; python3 complex_variants.py; python3 thm4_general_checks.py
python3 make_figs.py          # fig1_snr_rates, fig2_geometry_spectra, fig3_lags, fig4_montecarlo (Figs. S1, S2, S4, S5)
python3 make_fig5.py          # fig5_certificate_doppler (Fig. S3)
```
The generators write their results as `.pkl` files next to the scripts; the two `make_*` scripts read them.

`results_original/` holds the result files of the run used for the paper. Drawn from them, the figures are identical to
those in the supplement:
```bash
cd python/sobi_info/code && cp ../results_original/*.pkl . && python3 make_figs.py && python3 make_fig5.py
```
Re-computing the results (as above, about 25 minutes on one core) reproduces Figs. S2 and S5 pixel for pixel and
Figs. S1, S3 and S4 except points at the level of floating-point round-off: relative CRB increases of 1e-10 and
below, such as the 30 and 35 dB points of the curve "SOBI input J_r(1) vs J_X" in Fig. S1, which then fall on a
round-off floor near 1e-10. Apart from run times and such round-off-level values, the regenerated results agree with
the original ones to better than 0.1%, most of them to six digits or better (`logs/` holds the output of that run). The result files are Python pickles; load only copies you trust.

## Notes
- ρ is unknown by default. In the information of the SOBI output its rows are identically zero and are dropped
  (`drop=m.idx_rho`). For J_X and J_r it is kept as a nuisance (Schur complement); deleting nuisance rows from
  J_X or J_r would treat them as known.
- The unweighted 2×2 joint diagonalization is implemented for K = 2; AMUSE (L = 1) works for any K.
