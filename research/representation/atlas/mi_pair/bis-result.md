# Result: openibis (BIS approximation) against Δz (29 November 2026)

Rule: [`preregs/bis-prereg.md`](preregs/bis-prereg.md), frozen before output (e2b47556). Code: [`openibis.py`](openibis.py), [`openibis_check.py`](openibis_check.py), [`bis.py`](bis.py), [`jobs/bis.pbs`](jobs/bis.pbs). Gadi job 185504470 (7.4 min, 54 GB, about 8 SU), snapshot `operations/sources/mi-bis-e2b47556`. Outputs: [`bis-score.json`, `bis-windows.csv.gz`, `bis-diagnostics.json`](../../../../results/representation/atlas-mi-pair-261117/bis/); raw `bis_*.npz` on gdata `.../atlas-mi-pair-261117/bis/`. Units and orientation as the bench: wake SDs from each session's eyes-closed mean, oriented so that drug is positive (`BIS` is oriented negative, so its fall reads positive).

**Scope.** The port matches the paper's listing under Octave (5e-11, all branches). It is not validated against a monitor. The input is ECoG averaged over 32 channels, not frontal scalp EEG, so absolute values are not clinical BIS. Only within-session contrasts are read.

## Diagnostics

- **Not uninformative:** no session has zero eyes-open SD, and no window is clamped (mixer input never ≤ −40 or ≥ 110). BSR is 0 everywhere. Raw RMS is 210–410 per state, consistent with µV ECoG (unit inferred).
- **The sawtooth detector fires more under drugs:** in 10–20% of epochs, against 3–5% in wake and 5.5% in sleep. It rescales 0–6 Hz power, so part of the drug effect on `BC3` and the mixer weighting may come from the detector.
- **Raw channel-mean BIS by state:** eyes open 83, eyes closed 75, recovery 86, sleep 75, ketamine 82, ketamine–medetomidine 72, propofol 65, medetomidine 56.

## Verdict on the frozen criterion

| Metric | C1 cells | Pooled drug cells | C2: sleep/drug ratio [90% CI] | Ratio − DZ ratio [90% CI] |
|---|---|---|---|---|
| Δz (DZ) | 10/10 | all positive | .07 [.04, .11] passes | — |
| BIS (primary) | 7/10, fails | KT −1.9, KTMD +1.3, MD +3.0, PF +1.5 | .16 [.02, .61] fails | [−.05, .52] |
| BIS30 (monitor's 30-s average) | 7/10, fails | KT −1.8 | .07 [.00, .24] passes | [−.07, .16] |
| MIX (unclamped) | 7/10, fails | KT −1.9 | .17 [.02, .65] fails | [−.05, .58] |
| BC1 (30–47 against 11–20 Hz) | 9/10, fails (George MD −0.08) | KT +6.8, KTMD +5.3, MD +0.2, PF +3.7 | .02 [−.03, .07] passes | [−.10, −.00] |
| BC2 (40–47 Hz concentration) | 8/10, fails | KT −0.2 | .34 [.20, .59] fails | [.11, .52] |
| BC3 (0.5–4 against 11–20 Hz) | 10/10 | all positive | .23 [.15, .31] fails | [.05, .26] |

- **BIS fails C1 on ketamine.** BIS rises relative to eyes closed in both ketamine cells (Chibi −1.6, George −2.3 oriented) and in Su's ketamine–medetomidine cell (−2.3). The other agents lower it. Raw ketamine BIS (82) is at eyes open (83), so "ketamine does not lower BIS" is the accurate statement. It rises only relative to eyes closed. This is consistent with the clinical reports.
- **C2 is inconclusive for BIS.** The ratio uses the pooled drug mean, and with ketamine of opposite sign that mean nets to +1.1. So neither the primary's fail (.16 [.02, .61]) nor BIS30's pass (.07 [.00, .24]) is informative.
- **Read sleep directly instead.**
  - The sleep session mean is +0.18 [−0.01, 0.37] wake SDs (90% t CI, 7 sessions). Δz is +0.24 [+0.11, +0.37] by the same computation.
  - Against the agents that lower BIS (MD, PF and KTMD sessions; post hoc), the sleep ratio is .10 for BIS, .04 for BIS30 and .08 for Δz.
  - In raw values, sleep BIS equals each sleep session's own eyes-closed rest (mean difference −0.9 points), and eyes open is 6.8 points higher. openibis on ECoG does not move sleep beyond eyes-closed rest, and on sleep it does as well as Δz.
- **Δz remains the only metric passing both criteria, here and in the bench.** BIS30 passes C2 but fails C1. BC3 (the slow-wave component) passes C1 but fails C2, like the bench's slow-wave share.
- **Component 1 is a near miss on C1, by one cell.** In George, medetomidine sits at −0.08 against eyes closed. Its sleep ratio, .02, is the lowest of any metric, and its difference from Δz's ratio just excludes 0 ([−.10, −.00]). It is the full-band version of the bench's beta-ratio proxy (30–40 Hz, which also failed on medetomidine). Relative 30–47 Hz power rises under ketamine, ketamine–medetomidine and propofol, barely under medetomidine, and not in sleep.

## Reading

- **Ketamine, not sleep, is where BIS fails here.** openibis on ECoG separates Δz from the deployed index on ketamine (C1), not on sleep. On sleep, BIS stays at eyes-closed rest, as Δz stays near wake. So for BIS, this does not support the claim that the leading methods confound sleep with anaesthesia. What remains for Δz against BIS is one direction under all four agents.
- **openibis on ECoG is likely outside its design regime.** Raw component 1 (30–47 Hz against 11–20 Hz) rises under propofol (−10.8 dB against −14.3 eyes closed), ketamine and ketamine–medetomidine, and stays at eyes closed under medetomidine. A higher component 1 raises the sedation score, so the falls under propofol and medetomidine come through component 2 (40–47 Hz concentration: −24.7 and −26.9 dB, against −18.8). Ketamine keeps component 2 at eyes closed (−19.5). On scalp EEG, 30–47 Hz is partly muscle, and the s-curves were fitted there. So the agreement with clinical ketamine reports is "consistent with", not a replication.
- **Matched slow-wave share** (reported, not part of the criterion): in Chibi's ketamine overlap, BIS reads the matched drug windows as less anaesthetised than sleep (AUC .05). In George it reads them as more (.71). Δz gives .97 and .44.
- **Window check:** component 1 tracks the bench's 30–40 Hz beta-ratio proxy at within-session-and-state Spearman .87 (median of 112 cells; pooled .86). Component 3 tracks slow-wave share at .62. So the rebuilt windows are the banked ones.
- **Caveats:**
  - ECoG, not frontal scalp EEG, and a 32-channel mean, not a monitor montage.
  - The sawtooth detector fires more under drugs.
  - There are two sleep animals.
