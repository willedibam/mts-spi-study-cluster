# Prereg addendum to `bench-prereg.md`: two multivariate second-order metrics (29 November 2026, frozen before any output)

**Why.** Spectral entropy, a univariate second-order index, passes both bench criteria. The question is whether a multivariate second-order index, one built only from the window's cross-spectral matrix S(ω), does too. The joint IAAFT surrogate behind Δz preserves S(ω) (spectrum-final), so every such statistic is equal in the recording and its surrogates: these rows are the strongest representatives of the class Δz is constructed to exclude. Added after the bench output was known, so this is post hoc with respect to the bench and to Δz; it is a completeness check, not a confirmation.

**Code.** [`../bench_spec.py`](../bench_spec.py). Same windows, 32-channel subsets, rowmodes, duplicate rule, units, orientation, cells, C1 and C2 as `bench-prereg.md`, through `bench.score_frame`.

## Metrics (fixed)

- `OMEGA`, omega complexity (Wackermann 1996): Ω = exp(−Σ p_k log p_k), p_k = λ_k / Σλ, λ the eigenvalues (clipped at 0) of the window's 32-channel correlation matrix. Effective number of independent spatial modes, 1 to 32. Broadband; it is a function of the same eigenvalues as the bench's `EIG`.
- `MIR`, Gaussian MI rate, pair mean: per pair, −(1/fs) Σ_f log(1 − coh_ij(f)) Δf over 1–40 Hz, in nats per sample, then the mean over the 496 pairs. coh is magnitude-squared coherence from 1-s Hann segments with 50% overlap (19 segments per 10-s window, 1 Hz resolution), capped at 1 − 1e-12. This is the linear-Gaussian information the pair shares over all lags (Gelfand–Yaglom). The 32-channel log-det version is not estimable with 19 segments, so it is not computed.
- Estimator bias: segment-averaged coherence is biased up by about 1/19 for independent channels. It is the same for every window, and only within-session contrasts are read.

## Expectation (stated before output)

Both fail C1, like `EIG` and the coherence rows, by moving ketamine opposite to propofol (inferred from those rows). If either passes both criteria, it is reported as matching Δz on the criterion, as in `bench-prereg.md`.

## Reported

C1, C2, the ratio difference against Δz, the window AUCs and the matched slow-wave AUCs, as for every bench metric. Both rows are added to the bench figures in the generic tier.
