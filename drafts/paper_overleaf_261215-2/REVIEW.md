# Draft 261215-2: review notes

Iteration on `paper_overleaf_261215`. Upload `paper_overleaf_261215-2.zip` (sibling of this folder) to Overleaf; it compiles with the `nature` switch and pdflatex/BibTeX, no undefined references or citations. Purple `\will{}` notes in the PDF mark everything still to be decided or pinned; `\draftnotesfalse` hides them. The anaesthesia section is behind `\anaesthesiatrue` near the top of the body; `\anaesthesiafalse` removes the section, its figure, its abstract sentence and every forward reference.

## What changed

- **Abstract** written to your eight-move template (topic, "While…", "In this work", "Specifically", "Leveraging", "Finally", narrow, broad).
- **Introduction** rebuilt as one argument:
  - the comparison problem;
  - the strength lineage (entry-wise, topological, multilayer, ML);
  - the hctsa/catch22 segue as the interpretable middle ground between one statistic and latent representations, then pyspi;
  - the core limitation as two decisions ("pick a how, then measure how strongly"), with libraries fixing only the first;
  - why character matters (delays, sleep lag structure, phase transitions as the definitional case, interpretability);
  - bespoke one-hypothesis probes, then the gap (general-purpose, data-driven, per recording);
  - the proposal, its scope (affine invariance, strength bleed, size-free), and contributions.

  The duplicated Introduction stub is gone.
- **Case studies** merged into one subsection with a shared design paragraph and two short paragraphs (form, timing), plus one closing paragraph. About 40% shorter, numbers unchanged (checked against `results/cases/*-261126/summary.json`). The sinh algebra moved to the appendix.
- **Proof of concept** now uses the current bank (pyspi 3.0.0rc2, 207 SPIs, `results/proof/figure-261126/`): new figure, new strays figure, and text rewritten for its coordinates (covariance × L1 for Kuramoto; lag-2 × lag-5 for CML) and for its strays diagnosis (41% undefined; finite-only neighbours are slow Kuramoto and noise, no longer "all noise"). The old text described the 18 Nov figure.
- **Transitions** reframed: phase transitions as the case where interaction must change. The scope of the advantage is stated plainly; the hardware localisation result and the matched-mean-correlation hardware contrast are added.
- **Anaesthesia** reframed as "from a coordinate to a test": SPI–SPI surfaces the pair, then a targeted pyspi-free statistic tests it. This is your "discovery seed" framing. It is about 30% shorter.
- **Discussion** drafted from the transcript's "extensions":
  - what z is and isn't;
  - limits;
  - dedicated character axes ([0,1] linear→nonlinear rather than independent→dependent);
  - SPI–SPI as the general first step.

  The separate Conclusion was dropped, since Nature style has none.
- **Methods** add three equations:
  - z as a cosine on the sphere of centred profiles (geometric reading: "the shape the library takes on this system");
  - a minimal edge model, Eqs. (2)–(3). It shows in one line why z falls when a property varies across pairs, why uniform changes don't register, and how strength bleeds in (range restriction, reliability, saturation);
  - the Gaussian–MI identity, Eq. (4).

  Methods also add a per-study software statement. Methods stays short; I don't think it needs to be large.
- **Appendix** rewritten in the Owens & Fulcher (arXiv 2407.08987) style: systems grouped by study, shared settings stated once, one paragraph per system with numbered equations, fixed and varied parameters, observation and source. It covers the case generators, all nine proof classes, the four order-parameter systems, the baselines and the cortical datasets.

## Decisions for you

1. **Title.** "Mechanistic similarity" contradicts the body, which says z does not identify mechanism, and a referee will hit that first. Candidates:
   - *How, not how strongly: reading the character of dependence in multivariate time series*
   - *Beyond coupling strength: the character of interaction from the agreement of pairwise statistics*
   - *Representing how, not how strongly, the components of complex systems interact*
2. **Abstract length.** Your template gives about 290 words; Nature summary paragraphs run about 150–200. A 170-word alternative that drops the narrow-impact move:
   > Many properties of complex systems reside in how their components interact. Comparisons of multivariate recordings reduce each to the strengths of its pairwise couplings, under statistics that fix in advance how components are taken to interact, so a change in how they interact registers only as an apparent change of strength. Here we represent a recording by how a library of pairwise statistics agree across its channel pairs: statistics that differ in one assumption disagree exactly when the property it concerns varies across the system. Single coordinates read the form and timing of dependence in constructed systems; the representation groups recordings of nine generative processes by mechanism across channel counts and lengths, and without labels its leading direction tracks order parameters through dynamical transitions in simulated and electronic oscillators. Under four anaesthetics, a coordinate it suggests shows correlation predicting less of how cortical sites share information, in three species. The relations among existing statistics thus open questions about how interactions differ that strength-based representations cannot pose.
3. **Anaesthesia section: keep or drop.** My recommendation is to keep it, in the "coordinate → test" framing. The abstract and introduction now say only "one of its minimal pairs". Strengthen that to "suggested by" once one fact checks out: that the MI pair was actually surfaced by a z screen (the atlas named-pair / movers runs, 12–17 Nov) rather than chosen by hand. If it was chosen by hand, the framing is false; reword it as "a minimal pair of the representation" or drop the section. The human N3 result weakens "anaesthesia-specific" but not "character, not strength", which is what the paper needs.
4. **Proof coordinates.** Three of the four are good minimal or near-minimal pairs with mechanistic readings. Covariance × L1 (Kuramoto) is the weak one:
   - It reads level offsets only because the proof bank is not z-scored. It is literally "sub-cycle vs multi-cycle records", a timescale-to-record property, not coupling.
   - Options:
     - (a) keep it with the literal reading, as now;
     - (b) rerun the screen restricted to statistics invariant to channel offsets and pick one reading coupling- vs frequency-dominated dynamics (a phase-locking statistic against Pearson is the natural minimal pair);
     - (c) relabel the classes by the ratio K/s_ω, which is the real generative difference.

     I recommend (b) then (c).
   - Separately, the proof bank's `normalise: false` makes covariance and distance profiles depend on channel scales. That is a design choice worth stating or revisiting, because the Methods previously claimed every channel was z-scored.
5. **Order-parameter coordinates (Fig. 4c): best choices?**
   - **Lag 2 × lag 20² (right).** This is the largest-loading family: all of the top 20 PC1 weights are lagged correlations. It reads frequency entrainment within communities (cos ωτ), not dependence between them. It is honest to show it, but it is not a character reading of the transition.
   - **LCSS × TE.** This is the best candidate reading: dependence without waveform alignment. The cleanest tracker in the locking audit is LCSS × kernel SI (|ρ_s| with Q .91; with noise .03), then LCSS × TE (.89/.08). I would swap the Johansen panel (descriptive only: short- vs long-history model sensitivity, not cointegration) for LCSS × kernel SI, or keep two panels.
   - **Hardware.** SI × IDS (a reversal at locking) and the 2 ms × 20 ms lag-profile coordinate (calibrated: it reconstructs from measured cross-spectra) are the readable ones.
   - **Selection.** All of these were selected after the fact from about 25,000 coordinates, so the text reads them as illustrations.
   - **Hardware panel.** It is in-sample: q is fitted on the same 29 ER recordings. The caption, Methods and appendix now say so.
6. **pyspi versions.** Cases and proof are on 3.0.0rc2. The order-parameter analyses (locking 289 SPIs; hardware r9) are on an older development build. CLAUDE.md says to re-run rather than mix. The startup hook also reports that the pin is 31 commits behind upstream (3.0.1, with spectral GC/Wilson fixes that affect `sgc`/`dcoh`). The recommendation is to bump the pin, then rerun cases, proof and order parameters on one version.

## Where the brief's rhetoric outruns the evidence (kept, but scoped)

- **"Could never see character."** Kept for one strength statistic. But per-SPI means across the full library are not strength-only: the mean-SPI PC1 steps at locking in clean data and matches z on many labels. The introduction therefore says "under one statistic", and the scope paragraph says z targets organisation across pairs.
- **Uniform changes.** "All delays increased in old people" is a level change, which z barely registers (Eq. 3). The motivation uses heterogeneous delays (Lemaréchal, van Blooijs) and lag reorganisation (Mitra), and the Discussion states the limit.
- **"Baselines outclassed."** Only in 2:1 locking under sensor noise. In SL, CML2D and hardware the baselines match or beat q in rank. The text claims unsupervised accessibility and localisation, not superiority.
- **"More nonlinear."** Δz is organisation relative to the Gaussian profile, not the amount of excess MI (see `docs/interpreting-spi-pairs.md`). The text says "correlation predicts less of which pairs share most information".

## Phrases from the transcript adopted or adapted

- "pick a *how*, then measure *how strongly*" → the two-decisions paragraph.
- "you can never get around the fact that you think the best representation of your system is the set of strengths" → "whatever the statistic, the representation is a set of strengths".
- "r ≈ 0.7 linear vs exponential" → kept as the aliasing example.
- "phase transitions explicitly rely on a change in the way things couple" → opening of the transitions section.
- "seed for scientific discovery … develop new test statistics" → anaesthesia framing and the last Discussion paragraph.
- "scale [0,1] ↦ [linear, nonlinear] rather than [independent, dependent]" → Discussion.

I liked "Once a recording has been reduced to its strengths … the question was settled, by assumption, at the first step." It is the line to protect in edits.

## High-value additions (not run; ranked)

1. **Matched-strength demonstration, main text.** This is the cleanest "the information is in the way, not the strength" figure. Two existing results could form a panel now, but both are on older pyspi and the symmetrised contract:
   - hardware settings 63/70 (mean Pearson .91966/.91966; lag-profile z .720/.850; survives halves and channel deletion), plus the small-world 14/28 pair;
   - the strength-factorial retrieval result: under physical-coupling plus sensor-noise variation, clean-gallery mAP .405 (means) vs .665 (z).

   A cheap new synthetic would make it decisive: a 2 × 2 factorial (strength spread × character) on the case generators, reporting mean |r|, per-SPI means and z. The case studies already fix strength by construction; reporting the per-SPI means there (the remaining `\will`) is the first step and needs no Gadi.
2. **End-to-end baseline on the proof corpus (appendix).** Your point is that size-varying recordings that look different but share a mechanism are hard for end-to-end models. That has not been measured: predict nothing until it is run. Two designs:
   - a per-channel-pooled ROCKET/MiniRocket or InceptionTime with channel pooling, which handles variable M;
   - a 2-D CNN on resized carpets.

   Report held-out-(M,T)-cell accuracy beside the 0.998. If it also scores near 1, the argument moves to interpretability, which the text already leans on.
3. **Re-run order parameters on the 3.0 pin** (see decision 6). The figure's numbers would change slightly.
4. **Noise/CML-intermittency crossover.** It is already explained by the strays analysis. I would not expand it further; it is a limit, not a strength.

## Figures to regenerate

- **Cases figure:** re-letter the bottom half d–f. The caption already assumes it.
- **MI figure:** the panel c title "not in sleep" conflicts with human N3.
- **Proof figure:** only if decision 4 changes the Kuramoto coordinate.
- **Method schematic:** fine. Panel e's "change detection" is not demonstrated in the paper; drop it or call it "proposed" (the caption does).

## Unverified or to pin (all marked `\will` in the PDF)

- **Bib entries.** Verified this session:
  - Komarov & Pikovsky 2015 (title is "Intercommunity resonances…");
  - Marcq, Chaté & Manneville 2006 (the CML2D source; the journal is from the arXiv page);
  - Vera-Ávila et al. 2026 (Data in Brief 66, 112785);
  - Kobak et al. 2020;
  - Frauscher et al. 2018.

  From memory, flagged `UNVERIFIED` in `refs.bib`: catch22, Ismail Fawaz 2019, Rudin 2019. Nguyen 2025 is from the repo record. Still to add: openTSNE (Poličar et al.) and the MNI atlas sleep release.
- **Stuart–Landau:** sampling interval and whether R is the amplitude or the phase order parameter in the fine sweep.
- **CML2D:** the map and coupling stencil as implemented.
- **Hardware:** that the lag-profile coordinate is Pearson at 2 ms × 20 ms; whether the oscillators are Rössler-type (the text says only "electronic oscillators").
- **Cortical data:** electrode selection, reference, filtering and windowing for macaque, mouse and human.
- **Software:** the exact commit and catalogue for the order-parameter runs.
