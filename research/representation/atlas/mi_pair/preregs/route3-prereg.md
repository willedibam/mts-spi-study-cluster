# Prereg: is the Δz drug effect explained by linearly mixed non-Gaussian sources? (29 November 2026, frozen before any output)

**Why.** `docs/interpreting-spi-pairs.md` lists three routes to non-Gaussian dependence: a nonlinear coupling function (1), linear coupling with a time-varying gain (2), and linear mixing of non-Gaussian sources (3). The current null (joint IAAFT in the channel basis) holds each channel's marginal and the cross-spectral matrix S(ω), so it removes none of the three. Route 3 is the ICA model x = A s with independent sources. If it explains the effect, Δz reports the sources' marginal shapes as seen through volume conduction, not dependence between generators. `kens-result.md`'s array-wide amplitude episodes do not separate routes 2 and 3: one bursty source projected to every electrode produces them too. The bipolar re-reference survival (branch `claude/mi-ref-bipolar`, f4546877) argues against a single far-field source, not against locally mixed sources.

**Idea.** The joint IAAFT's Fourier step commutes with any fixed linear map (it applies one phase rotation per frequency to all coordinates), so a joint IAAFT run on the sources ŝ = W x and remixed with A keeps the channel S(ω) = A S_s(ω) Aᴴ as the current null does (exactly for the spectrum-final variant, approximately for the marginal-final variant, in either basis). It differs only in where the rank step holds the marginals: on the sources instead of the channels. That null contains route 3 (independent or linearly correlated sources with any marginals) and destroys higher-order dependence between sources. Same-sample MI depends only on the joint distribution at one instant, and for independent sources that is fixed by their marginals, so each source's own temporal dynamics, linear or not, do not enter the population quantity.

**Code.** `../route3.py` and `../jobs/route3.pbs`, committed after this file and before any output. They implement exactly what is below; any deviation is a new prereg.

## Pipeline per session

- **Data.** Same windows, 32-channel subsets, KSG (k = 4, AUTO Theiler) and Gaussian MI as `edges.py recompute` and `mens.py`. Each session has one subset (checked: 30 sessions, 30–50 windows each).
- **Linear standardisation.** Per window, subtract each channel's mean; per session, divide each channel by its SD pooled over the session's windows. Both maps are linear, so route 3 is preserved. Call the result x.
- **ICA.** sklearn 1.9.0 `FastICA(n_components=32, whiten='unit-variance', fun='logcosh', max_iter=2000, tol=1e-5, random_state=<session index in sorted unit order>)`, fitted on the session's windows concatenated in time order (all bench states), full rank, no PCA reduction, so A W = I up to 1e-8 (checked per session). If it does not converge, retry with random_state + 1000, then + 2000; report the count. A = `mixing_`, W its inverse, ŝ = W x per window.
- **Arms, each with B = 30 draws per window, seeded [k, b, arm code]:**
  - `S_m`, `S_s`: joint IAAFT of x in the channel basis, final 'marginal' and final 'spectrum'.
  - `I_m`, `I_s`: joint IAAFT of ŝ, the same two finals, remixed as A ŝ*.
  - `I_m^st`: as `I_m`, with W fitted per session and state (sensitivity: state-dependent fit quality is the main false-positive path).
  - Every draw and the recording are normal-scored per channel after the surrogate step (`edges.ns`), then G and K per pair (`edges.edge_mi`).
- **Bridge.** With W = I the I arms equal the S arms draw for draw (checked to 1e-10 on one session before the run). `S_s` should reproduce mens `dz_ens` (mens IAAFT-ed the normal-scored window, here the order is surrogate then normal score): reported as window Spearman and animal-mean drug effect. Diagnostic, not blocking: the verdict compares I with S in the same order.
- **Readouts per arm,** as in mens: `dz_ens` = (atanh r_real(G, K) − mean_b atanh r_b) / sd_b, and `dz_raw`. Units as in panel (c): window minus its session's eyes-closed mean, in eyes-open SD units. The drug effect D is the mean over drug sessions; contrasts use sessions, then animal means.
- **Tail diagnostic.** Per window, the mean over sources of excess kurtosis in the I-arm draws against the real ŝ, per final. This explains any discordance between finals: spectrum-final draws lose tails (`docs/interpreting-spi-pairs.md`), which makes them too Gaussian a null for route 3.

## Stage 1: synthetic calibration (its own job, scored before stage 2 is submitted)

Windows: eyes-open, eyes-closed and drug windows of Chibi's and George's drug sessions (at most 650). Each synthetic window inherits the state label of the window it came from. Each synthetic session goes through the whole pipeline, including the ICA refit. B = 20 per arm.

- **R3, the route-3 world.** Real sources of the window, ŝ, each circularly shifted by its own offset drawn uniformly from 1–9 s, then remixed with the session's A. The sources are independent and keep their marginals and spectra exactly.
- **R3o, overcomplete (64 sources into 32 channels).** As R3, plus the next window's sources (same session and state, wrapping), shifted independently and mixed by A Q (Q a seeded random orthogonal matrix per session), each half scaled by 1/√2. This is the case ICA cannot unmix.
- **R2, the shared-gain world.** Normal-scored shifted sources (independent Gaussians) multiplied by a common gain h(t) and remixed with A. h is the square root of the channel-mean x² of the real window, smoothed over 0.5 s and divided by its mean.
- **Readouts:**
  - D under each arm in each world.
  - **Capacity:** D_S in R3 against D_S of the real windows in stage 2. If route 3, as estimated, gives a channel-basis effect far below the observed one, that bounds it on its own.

**Gates** (ratio CIs: 90% session bootstrap, 10,000 resamples):

- **G1, absorption, required.** In R3, the ratio D_I / D_S has its 90% CI inside [−.25, .25], for `I_m` and for `I_s`. This applies only if D_S(R3) has a CI excluding 0. Otherwise G1 is uninformative; the capacity result is reported as weaker evidence and stage 2 still runs.
- **G1st.** The same rule for `I_m^st` in R3 fitted per state. If it fails, `I_m^st` is not read.
- **G2, power, reported, not blocking.** In R2, the retention D_I / D_S, with D_S(R2) required to have a CI excluding 0. A shared gain makes each source heavy-tailed, so the source-basis null partly absorbs route 2. Low retention here means that a "vanishes" in stage 2 cannot separate route 3 from route 2.
- **G3, overcomplete, reported.** In R3o, the same ratio as G1. If its CI's upper bound is ≥ .25, a stage-2 "survives" is worded "not explained by up to 32 independent linearly mixed sources", not "route 3 excluded".

If G1 fails for both finals, stage 2 is not run: the null does not absorb route 3 in this data, and the design is revised under a new prereg.

## Stage 2: real data (all 1,260 windows, B = 30 per arm)

- **R0.** `S_m` and `S_s` reproduce the drug fall: `dz_ens` animal means below 0 in 4/4. If either fails, report it, and read the I arm with the same final only as a retention ratio.
- **Q1, survives.** `dz_ens` under `I_m` **and** under `I_s` has animal means below 0 in 4/4, one-sided t(3) p < .05 for each (the mens Q1 rule). Both finals are required, because the spectrum-final draws are too Gaussian a null on their own.
- **Q1b, retention.** ρ = D_I / D_S per final, with a 90% session-bootstrap CI.
  - Lower bound > .5: "mostly not route 3".
  - Upper bound < .25: "route 3 suffices".
  - Otherwise: "partial".
  - Per G2, partial retention is not a route-3 share.
- **Q2, descriptive.** Coupling of source envelopes: mean pairwise Spearman correlation of |Hilbert(ŝ_k)| over source pairs, real against `I_m` draws (z), drug against eyes closed. If it rises under drug beyond the null, the sources share a gain (route 2). Route 3 predicts no rise.
- **Q3, descriptive.** Sleep under `I_m`: sleep/drug ratio with its CI, as in mens Q2.

## Wording fixed here (asymmetric)

- **Survives, G1 passed, G3 below .25:** "The Δz drug effect is not explained by independent generators mixed linearly, whatever each generator's marginal shape or univariate dynamics. It lies in higher-order dependence between sources (routes 1 or 2)." Volume conduction is linear for field potentials (quasi-static), so linear mixing is the physically relevant model.
- **Survives, G3 at .25 or above:** the same, with "up to 32 independent sources" in place of "independent generators".
- **Survives, G1 uninformative:** "survives a source-marginal null", with no claim that route 3 is excluded.
- **Vanishes:** "route 3 suffices to explain the effect". This does not show that route 3 is the mechanism: route 2 is also partly absorbed (G2).
- **Not claimed either way:** that route 3 contributes nothing; that every univariate nonlinearity is excluded (a source dependent on another only through its marginal, or a nonlinear mixing, is outside this test); the animal level for sleep (two animals).

## Cost (inferred from the mens expectation of 0.75 kSU for 64k KSG passes, about 12 SU per 1,000 passes; ICA and IAAFT included at the mens ratio)

- **Stage 1.** About 650 windows × 224 passes, about 146k passes: expected 1.7 kSU, worst case 4.3 kSU.
- **Stage 2.** 1,260 windows × 151 passes, about 190k passes: expected 2.2 kSU, worst case 5.6 kSU.
- **Total.** Expected about 3.9 kSU, worst case about 10 kSU. Gadi `normal`, 48 cpus, split into jobs that finish within 10 h, per HPC.md (read before submission).
- **Outputs.** gdata `.../atlas-mi-pair-261117/route3/`, scored locally.
