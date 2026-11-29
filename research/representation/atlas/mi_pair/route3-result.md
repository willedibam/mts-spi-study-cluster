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
- **Capacity (D_S in R3, about −1.0 eyes-open SD) is not read as route-3 capacity.** Its comparator, stage-2 real D_S, will not exist; the R3 sources inherit marginals that a shared gain would also fatten; and if the cause below is temporal, part of it is a finite-window effect.

## Candidate causes (not yet separated)

1. Unmixing error in the refit ICA.
2. The prereg's "Idea" assumes that for independent sources same-sample MI depends only on the marginals. That holds for the population, not for a 10-s window: independent bursty sources burst in different seconds, so the window's channel covariance varies from second to second, which is the 1-s mixture structure `findings.md` (nonstat) already describes. A source-basis IAAFT keeps each source's marginal but not the timing of its large values, so it does not reproduce that within-window mixture.

A post hoc synthetic 2×2 (oracle against refit unmixing; bursty against scrambled sources) is below once run.

## Erratum to the prereg

"Not claimed either way" lists "a source dependent on another only through its marginal". That phrase is muddled: dependence through a marginal is not a defined relation. The intended exclusion was nonlinear mixing and source dependence the test cannot see.
