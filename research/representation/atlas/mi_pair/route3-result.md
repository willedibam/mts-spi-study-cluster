# Result: route-3 stage 1 (synthetic calibration), 29 November 2026

Rule: [`preregs/route3-prereg.md`](preregs/route3-prereg.md) (cbb124d9), code [`route3.py`](route3.py) and [`jobs/route3.pbs`](jobs/route3.pbs) (a17435a1), both committed before output. Gadi jobs 185517870–73, about 1.6 kSU. Outputs: gdata `.../atlas-mi-pair-261117/route3/stage1/`, scored locally into `results/representation/atlas-mi-pair-261117/route3/score1/` (`r3-1-score.json`, `r3-1-windows.csv.gz`). 17 Chibi and George drug sessions, 510 windows (eyes open, eyes closed, drug), B = 20.

## Verdict: G1 fails for both finals, so stage 2 is not run

By the frozen rule the source-basis null does not absorb route 3 in this data, and the design is revised under a new prereg.

| World, ratio D_I / D_S | Ratio [90% CI] | D_S [90% CI] (eyes-open SD) | Gate |
|---|---|---|---|
| R3, I_m / S_m | .95 [.48, 3.85] | −1.03 [−1.95, −.24] | G1: fail (needs inside ±.25) |
| R3, I_s / S_s | .80 [.72, 1.05] | −1.04 [−1.89, −.31] | G1: fail |
| R3, I_m^st / S_m | .89 [.47, 3.50] | | G1st: fail, so I_m^st is not read |
| R3o, I_m / S_m | 1.59 [1.27, 2.12] | −.46 [−.61, −.31] | G3: upper ≥ .25 |
| R3o, I_s / S_s | .99 [.85, 1.25] | −.40 [−.57, −.22] | G3: upper ≥ .25 |
| R2, I_m / S_m | 1.48 [1.33, 1.69] | −.83 [−1.04, −.64] | G2 retention |
| R2, I_s / S_s | 1.04 [.94, 1.15] | −.83 [−1.03, −.64] | G2 retention |

- **Not a threshold or scaling artefact.** On `dz_raw` (no division by draw SD or eyes-open SD) the R3 ratios are .95 [.53, 2.99] (I_m) and .88 [.78, .95] (I_s). The spectrum-final source null removes about 12% of a pure route-3 effect; no absorption band short of about .8 would pass.
- **Not ICA convergence.** Every whole-session fit converged (R3, R3o, R2; 0 of 51 failed after retries). 40 of 153 per-state fits did not converge, which only affects I_m^st.
- **Tails are not the cause for I_m.** Marginal-final draws keep the sources' excess kurtosis exactly (R3: .97 against .97). Spectrum-final draws lose most of it (.23), as expected.
- **The marginal-final source null overshoots.** In R2 and R3o, I_m makes the effect larger than the channel null does (1.48, 1.59), so it is not a conservative null either.
- **Wake windows sit below every null too.** In R3, eyes-closed and eyes-open windows have z below the draws by .005–.015 atanh units in every arm, against .05–.06 in drug windows.
- **Capacity, post hoc against the real fall in the same sessions.** The frozen comparator (stage-2 real D_S) will not exist, so the R3 channel-null fall is set beside mens on the same 17 sessions, drug minus eyes-closed in `dz_raw` (atanh units, no per-world SD scaling): real −.158 (Chibi −.244, George −.082); R3 −.046 under S_m and −.048 under S_s (Chibi −.092, George −.006). So the real sources' own dynamics, with all dependence between sources destroyed, reproduce about 30% of the real fall (Chibi about 37%, George about 7%). Reading (inferred): most of the fall needs alignment across sources. Limits: one shift draw; shifting also removes lagged linear structure between sources; mens IAAFT-ed the normal-scored window while route3 normal-scores after the surrogate; two animals.

## Candidate causes (separated by the diagnostic below)

1. Unmixing error in the refit ICA.
2. The prereg's "Idea" assumes that for independent sources same-sample MI depends only on the marginals. That holds for the population, not for a 10-s window: independent bursty sources burst in different seconds, so the window's channel covariance varies from second to second, which is the 1-s mixture structure `findings.md` (nonstat) already describes. A source-basis IAAFT keeps each source's marginal but not the timing of its large values, so it does not reproduce that within-window mixture.

## Post hoc synthetic diagnostic (not preregistered; [`route3_diag.py`](route3_diag.py), local, 11 min)

Pure route-3 worlds, 32 independent sources mixed by a fixed A (distance kernel plus noise; condition number 4e4), T = 1,000, 30 windows per session for the ICA fit, 6 windows evaluated, B = 6. Bursty sources: Gaussian AR(1) times an independent slow log-normal gain per source (excess kurtosis 1.75). Scrambled: each bursty source replaced by its own univariate IAAFT draw (same marginal, kurtosis 1.75, and spectrum; burst timing destroyed). dz_raw, mean over windows [range]:

| Sources | S_m (channel null) | I_m, oracle unmixing | I_m, ICA refit |
|---|---|---|---|
| bursty | −.055 [−.094, +.001] | −.075 [−.095, −.042] | −.080 [−.152, −.039] |
| scrambled | +.004 [−.058, +.076] | −.003 [−.068, +.057] | +.010 [−.065, +.095] |

- **Unmixing is not the cause.** The refit recovers the oracle closely (mean leakage .05 per row) and the oracle fails as badly; with bursty sources the source null overshoots, as I_m did in R2 and R3o.
- **Burst timing is the cause in this synthetic; static shape gives no detectable departure.** Bursty and scrambled worlds have the same instantaneous joint distribution in the population (same marginals, independent sources, same A), so the bursty departure is a finite-window timing effect by construction. The source-basis IAAFT keeps marginals but not the timing of large values, so it cannot absorb it. Not separated: few bursts per window against the Theiler exclusion acting on time-clustered samples. Whether this bears on the reading of the 1-s segment result in `findings.md` (nonstat) is open (inferred, flagged for the coordinator).
- **Consequence for the design (inferred).** The prereg's "Idea" holds for the population, not for 10-s windows, and the error is not repairable by a better unmixing or a different threshold. A route-3 null for windows has to keep each source's burst timing; the per-source circular shift used to build R3 does that, and its comparison with the real fall is the capacity row above. The question that remains is whether gain timing is shared across sources, which a source-envelope coupling test (stage 2's Q2, needing no KSG) addresses directly.
- **Limits.** One synthetic parameter set (broad kernel, so each channel sums many sources; condition number 4e4 against at most 74 in the real fits), 6 windows and no positive control: the scrambled S_m mean has a standard error of about .02, so "no detectable departure" means |dz_raw| below about .04, against −.055 bursty. Unmixing was ruled out in the synthetic, not in the R3 worlds.

## Erratum to the prereg

"Not claimed either way" lists "a source dependent on another only through its marginal". That phrase is muddled: dependence through a marginal is not a defined relation. The intended exclusion was nonlinear mixing and source dependence the test cannot see.
