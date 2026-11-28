# Result: surrogate-ensemble KSG MI per pair (29 November 2026)

Rule: [`preregs/mens-prereg.md`](preregs/mens-prereg.md), frozen before output (0604f507). Code [`mens.py`](mens.py), job [`jobs/mens.pbs`](jobs/mens.pbs) (Gadi 185285860, 185285861; snapshot `operations/sources/mi-mens-0604f507`). Outputs: [`mn-score.json`, `mn-windows.csv.gz`, `score.txt`](../../../../results/representation/atlas-mi-pair-261117/mens/); raw `mn_*.npz` (250 MB) on gdata `.../atlas-mi-pair-261117/mens/`, checksums in the same folder.

**Gate passed:** all 1,260 windows; draw 0 equals the stored `zns` real and surrogate z.

## Q1: the drug fall survives the 50-draw null (REPLICATES)

- Δz in null-SD units (`dz_ens`), animal means under drug, in eyes-open SD units: Chibi −4.4, George −1.0, Kin2 −1.6, Su −2.6. All 4 are negative; t(3) = −3.18, one-sided p = .025.
- The single-draw Δz gives the same result (t(3) = −4.00, p = .014), as does the 50-draw-mean Δz (t(3) = −4.01, p = .014). Draw noise does not drive the effect.
- By agent, session means in eyes-open SD units: KT −5.8, KTMD −1.9, PF −1.7, MD −1.5, recovery −0.9, sleep −0.3.
- Reading, under `docs/interpreting-spi-pairs.md`: the drug changes pairwise dependence beyond what a window-matched, spectrum-preserving IAAFT ensemble produces. That is a calibrated departure from linear-Gaussian dependence. Which of the three routes generates it (a nonlinear coupling function, time-varying gain, or non-Gaussian sources) is not identified. `kens-result.md` points to array-wide episodic decoupling, which is route 2.

## Q2: sleep is small relative to drug (equivalence at the fixed margin passes)

- Sleep/drug ratio of `dz_ens` session means: .12, 90% bootstrap CI [.05, .23]. This lies inside [−.25, .25], so "sleep is small relative to drug" holds at the prereg margin.
- The sleep session mean is −0.30 [−0.53, −0.06] (90% t CI). Sleep is not at wake. It moves a little toward drug, about an eighth of the drug effect. "Sleep equals wake" is not claimed.
- This covers 7 sleep sessions in two animals, so it is not an animal-level claim.

## Q3: which part of the excess moves (descriptive)

| Readout | Drug, animal means (wake SDs) | Sleep/drug ratio |
|---|---|---|
| Per-pair excess scatter (`scat`) | +3.9 to +6.9, 4/4 positive | .07 |
| Share of pairs with excess beyond ±1.96 null SDs (`exc`) | +2.9 to +6.9, 4/4 positive | .02 |
| Alignment of the excess with Gaussian MI (`rho_eG`) | +1.1 to +2.4, 4/4 positive | −.02 |

- By agent, `rho_eG` rises under KT (+1.0), KTMD (+1.9) and PF (+1.9), and not under MD (−0.0).
- The raw exceedance share is .08 in wake against a nominal .05 under the null, so the normal approximation or a wake-level excess inflates it. Under KT it is .24, and in sleep .09.
- `lvl` is mixed in sign, as expected from the KSG bias (`ksg-bias-result.md`), and is not read.
