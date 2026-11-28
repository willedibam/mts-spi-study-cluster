# Prereg: openibis (BIS approximation) against Δz (29 November 2026, frozen before any NeuroTycho output)

**Why.** BIS is the most widely deployed depth-of-anaesthesia index, and the bench ([`bench-prereg.md`](bench-prereg.md), [`../bench-result.md`](../bench-result.md)) could not compute it: the bank is low-passed at 40 Hz and BIS needs 30–47 Hz. The raw archives are 1 kHz, and Connor 2022 (Anesth Analg 135:855–64) publishes openibis, an open approximation of the BIS A-2000 (r = .94 against the monitor in that paper; the full ibis emulation, r = .997, is not public). This tests openibis on the bench windows under the bench's criterion. It is post hoc with respect to Δz.

**Code.** [`../openibis.py`](../openibis.py) (port), [`../openibis_check.py`](../openibis_check.py) (check), [`../bis.py`](../bis.py) (run and score), [`../jobs/bis.pbs`](../jobs/bis.pbs).

## Port check (done before this prereg)

- The paper's Table 1 listing, taken from the NCBI efetch XML of PMC9481655, run under Octave 7.3 on Gadi, against `openibis.openibis` on 15 synthetic 150-s signals: max |difference| 5.0e-11 over 4,320 epochs.
- The test signals hit every branch: component 2 on both sides of −30 (3,564 and 568 epochs), general below sedation score (1,967), BSR above 10% (370), sawtooth detected (117).
- Octave lacks `butter`, `trimmean` and `nanmean`, and returns an empty array for `mean` of an empty array, where MATLAB returns NaN. These are shimmed. `butter` returns scipy's coefficients (checked against the analytic bilinear design); `trimmean(x, 50)` drops round(n/4) values from each end after removing NaN. So the check does not test those readings independently.
- What this establishes: the port matches the paper's listing. It is not validated against a monitor, and on ECoG the absolute values are not clinical BIS. A third-party GitHub transcription of the listing has 43-1 where the paper has 43.1; the port follows the paper.

## Input

- Raw archive, 1 kHz. Notch at 50 Hz (`prepare.notch`, as in prepare's pass 2), then common average over the unit's good channels, at the source rate (linear, so the same as referencing after resampling).
- The bench's windows and 32-channel subsets: rowmode `first` per agent group, per-row for stage B sleep, with duplicates dropped by window id.
- Cut from the lead-in to 1 s after the window, with 0.5-s margins. Polyphase resample 16/125 to 128 Hz; drop the margins.
- Units are taken as µV (not stated in the archive; raw RMS is reported per state). Only the ±5 µV suppression test and the sawtooth detector's variance > 10 gate depend on scale.
- No electrode map is in the archives, so there is no frontal or monitor-like montage variant. openibis runs per channel, and window values are channel means.

## Metrics

- **`BIS` (primary):** the mixer output from the 17 PSD epochs (2 s, 0.5-s stride) lying inside the 10-s window, with BSR over the window's 18 one-second segments. At least 4 s of in-state lead-in feeds the high-pass filter (the windows start ≥ 5 s into their state). The averaging covers the same 10 s as every bench metric.
- **`BIS30` (sensitivity, monitor-faithful):** the paper's 30-s trailing PSD average and 63-s trailing BSR, ending at the window end, truncated at 4 s after the state start where the state is shorter. The share of truncated windows is reported.
- **`MIX`:** the mixer input before the final compression to 0–100 (the saturation-free version of `BIS`).
- **`BC1`:** component 1, mean dB in 30–47 Hz minus the 11–20 Hz band power (the full-band version of the bench's `BR` proxy). **`BC2`:** component 2, 40–47 Hz power concentration relative to 0.5–47 Hz. **`BC3`:** component 3, 0.5–4 Hz minus 11–20 Hz.
- **`DZ`:** panel (c)'s Δz, from `bench-windows.csv.gz`.

## Criterion (the bench's, unchanged)

- Units: window minus its session's eyes-closed mean, in eyes-open SD units, oriented so that the pooled drug session mean is positive. Cells: agent by animal, 10 drug cells.
- **C1:** all 10 drug cells have the pooled sign. **C2:** sleep/drug ratio, 90% session-bootstrap CI upper bound below .25.
- Reported, not part of the criterion: window AUCs per animal, the matched slow-wave AUC, and the ratio difference against DZ.

## Uninformative rule

`BIS` (and `BIS30`) is declared uninformative, and only `MIX` and the components are read, if either of these holds:

- eyes-open channel-mean `BIS` has zero SD in any session;
- in more than half of eyes-open windows, most channels have the mixer input clamped (≤ −40 or ≥ 110).

## Diagnostics reported per state

- Sawtooth-detector share of epochs. The detector rescales 0–6 Hz power, so a sleep or drug effect on `BC3` and `BIS` could be the detector.
- BSR. Expected to be 0, since ECoG amplitudes are far above 5 µV.
- Clamp shares, raw RMS, and the 30-s truncation share.

## Predictions (literature, from memory, primary texts not re-read)

- Ketamine does not lower BIS, or raises it (e.g. Hans et al. 2005, BJA 94:336). So `BIS` is expected to fail C1 on the ketamine cells.
- BIS falls in natural slow-wave sleep (e.g. Sleigh et al. 1999; Nieuwenhuijs et al. 2002). So `BIS` is expected to fail C2.
- Propofol and medetomidine (an α2 agonist like dexmedetomidine) are expected to lower BIS.
- If both predictions hold, the deployed index confounds sleep with anaesthesia in this preparation, which is the claim under test for the leading methods. If `BIS` passes both, Δz is not alone on this criterion against the deployed index either.
