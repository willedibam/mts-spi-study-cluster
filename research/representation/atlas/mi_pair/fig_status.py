"""Status figures for a supervisor/group update (post hoc display; no new computation beyond session means of banked windows).
Figure 1 (status-dependence): where the drug Δz fall lives. a: per-session Δz beyond joint IAAFT (10-s anchor, normal-scored,
drug or sleep minus eyes-closed wake); b: fraction of the stationary-IAAFT drug fall retained under each control, split into
controls that keep it (excluded explanations) and those that do not (open).
Figure 2 (status-bench): Δz against the conventional indices. c: sleep/drug ratio (frozen C2) with C1 marked; d: window AUC drug
against sleep; e: session means, Δz against spectral entropy (post hoc); f: human N3 minus wake in each metric's own null SD.
Read from banked JSON: transient-score.json, nonstat-score.json, bench/bis via bench_fig.load. Transcribed (marked T in the
figure): burst-index-matched macaque (findings.md, Claar section), route-3 capacity (route3-result.md), human N3 panel
(human-sleep-result.md on origin/claude/human-sleep-dz-75c4ff).
  python fig_status.py <atlas-mi-pair-261117 results dir> <output dir>
"""
import sys, json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from mtsspi.figures import figure_style
from plot_character_draft import COLOR, MARK, SHORT                                      # read only
from bench_fig import load, NAMES

ANIMALS = ('Chibi', 'George', 'Kin2', 'Su')                                             # order of nonstat 'animals' lists (checked against N0)
AGENTS = ('KT', 'KTMD', 'MD', 'PF', 'SLP')
EXCL, OPEN = '#1B7F5E', '#C8553D'
# transcribed (T): per-agent Δz raw and at matched burst index (findings.md, "Macaque at matched burst index")
BURST = {'KT': (-.0159, -.0128), 'KTMD': (-.0155, -.0132), 'PF': (-.0117, -.0121), 'MD': (-.0062, -.0027)}
# transcribed (T): route-3 R3 fall over the real dz_raw fall, same 17 sessions (route3-result.md, capacity bullet)
ROUTE3 = {'pooled': .046 / .158, 'Chibi': .092 / .244, 'George': .006 / .082}
# transcribed (T): human N3 - wake, each metric's own wake split-half null SD (human-sleep-result.md)
HUMAN = (('DZ', -2.07), ('PE', -9.3), ('SEF95', -16.7), ('SW', 23.0), ('LZC', -30.4), ('SE', -32.0))


def agent_of(unit):
    for tag, a in (('ktmd', 'KTMD'), ('slp', 'SLP'), ('kt', 'KT'), ('md', 'MD'), ('pf', 'PF')):
        if unit[8:].startswith(tag):
            return a


def animal_of(unit):
    return next(a for a in ANIMALS if a.lower() in unit)


def fig_dependence(R, out):
    T = json.load(open(R / 'transient/transient-score.json')); N = json.load(open(R / 'nonstat/nonstat-score.json'))
    n0 = T['nulls']['N0']; eo = n0['eo_sd']
    fig = plt.figure(figsize=(7.2, 3.3), layout='constrained'); a, b = fig.subplots(1, 2, width_ratios=(1, 1.35))
    # a: per session
    rng = np.random.default_rng(0)
    for i, ag in enumerate(AGENTS):
        s = [(u, v) for u, v in n0['sessions'].items() if agent_of(u) == ag]
        for u, v in s:
            a.plot(i + rng.uniform(-.18, .18), v, MARK[animal_of(u)], color=COLOR[ag], ms=3.6, mfc='none' if ag == 'SLP' else COLOR[ag], mew=.8)
        m = np.mean([v for _, v in s]); a.plot([i - .3, i + .3], [m, m], color=COLOR['ink'], lw=1.2)
        a.text(i, .0035, f'{sum(v < 0 for _, v in s)}/{len(s)}', ha='center', fontsize=6.5)
    a.axhspan(-eo, eo, color='#D9DDE0', lw=0); a.axhline(0, color='#8C969C', lw=.6)
    a.set_xticks(range(len(AGENTS)), [SHORT[g] for g in AGENTS]); a.set_ylim(-.032, .005)
    a.set_ylabel(r'$\Delta z$ beyond joint IAAFT (state $-$ eyes closed)')
    a.set_title(r'\textbf{a}\; every drug session falls; sleep about a tenth', loc='left', fontsize=7.5)
    a.legend([Line2D([], [], ls='', marker=MARK[x], color='k', mfc='none', ms=3.6) for x in ANIMALS], ANIMALS, fontsize=6, loc='lower right', ncol=2,
             handletextpad=.1, columnspacing=.6)
    a.text(-.45, -eo * 1.15, 'eyes-open $\\pm$1 SD', fontsize=5.5, color='#78838A', ha='left', va='top')
    # b: retention
    base = np.array([n0["animals"][x] for x in ANIMALS])
    cut = np.array([T['nulls']['CUT']['animals'][x] for x in ANIMALS]); sh = np.array([T['nulls']['SHIFT']['animals'][x] for x in ANIMALS])
    seg = {L: np.array(N['nulls'][f'N2 L{L}']['animals']) / base for L in (500, 200, 100, 50)}
    rows = [  # label, pooled, per-point values, point markers, group
        ('5-SD events removed\n(vs same-size random cut)', T['nulls']['CUT']['pooled'] / T['nulls']['SHIFT']['pooled'], cut / sh, [MARK[x] for x in ANIMALS], EXCL),
        ('slow drift: 5-s segment null', N['retention']['500'], seg[500], [MARK[x] for x in ANIMALS], EXCL),
        ('slow drift: 2-s segment null', N['retention']['200'], seg[200], [MARK[x] for x in ANIMALS], EXCL),
        ('matched burst index$^{T}$\n(KT, KTMD, PF; agents)', None, np.array([BURST[g][1] / BURST[g][0] for g in ('KT', 'KTMD', 'PF')]), ['P'] * 3, EXCL),
        ('matched burst index$^{T}$, medetomidine', BURST['MD'][1] / BURST['MD'][0], None, None, OPEN),
        ('1-s segment null', N['retention']['100'], seg[100], [MARK[x] for x in ANIMALS], OPEN),
        ('0.5-s segment null', N['retention']['50'], seg[50], [MARK[x] for x in ANIMALS], OPEN),
        ('left after independent-source\nbursting (route 3, post hoc)$^{T}$', 1 - ROUTE3['pooled'], np.array([1 - ROUTE3['Chibi'], 1 - ROUTE3['George']]), [MARK['Chibi'], MARK['George']], OPEN),
    ]
    y = np.arange(len(rows))[::-1]
    for yi, (lab, pooled, pts, mk, c) in zip(y, rows):
        if pooled is not None:
            b.barh(yi, pooled, height=.55, color=c, alpha=.28, lw=0); b.text(max(pooled, 0) + .03, yi + .18, f'{pooled:.2f}', fontsize=6, color=c)
        if pts is not None:
            for v, m in zip(pts, mk):
                b.plot(v, yi, m, color=c, mfc='none', ms=3.4, mew=.8)
            if pooled is None:
                b.text(pts.max() + .05, yi + .18, f'{pts.min():.2f}-{pts.max():.2f}', fontsize=6, color=c)
    b.axvline(1, color='#2B2B2B', lw=.7); b.axvline(0, color='#8C969C', lw=.6); b.axhline(y[3] - .5, color='#8C969C', lw=.5, ls=':')
    b.set_yticks(y, [r[0] for r in rows], fontsize=6); b.set_xlim(0, 1.4)
    b.set_xlabel('fraction of the drug fall retained (1 = control explains none of it)')
    b.text(1.38, y[0] + .4, 'excluded', color=EXCL, ha='right', fontsize=6.5); b.text(1.38, y[4] + .4, 'open', color=OPEN, ha='right', fontsize=6.5)
    b.set_title(r'\textbf{b}\; what the fall survives', loc='left', fontsize=7.5)
    save(fig, out / 'status-dependence')


def fig_bench(R, out):
    S, sign, W = load(R / 'bench')
    M = ('DZ', 'SE', 'LZC', 'SEF95', 'ALPHA', 'SW', 'BC3', 'BC1', 'BIS30', 'BIS')
    lab = {**NAMES, 'DZ': r'$\Delta z$ (ours)'}
    fig = plt.figure(figsize=(7.2, 5.4), layout='constrained'); (c, d), (e, f) = fig.subplots(2, 2)
    y = np.arange(len(M))[::-1]
    for yi, m in zip(y, M):
        r, (lo, hi), ok = S[m]['ratio'], S[m]['ratio_ci90'], S[m]['C1']; col = COLOR['ink'] if m == 'DZ' else '#3E6FB0'
        c.plot([lo, hi], [yi, yi], color=col, lw=1); c.plot(r, yi, 'o', color=col, mfc=col if ok else 'white', ms=4, mew=.9)
        for k, (an, mk) in enumerate((('Chibi', 's'), ('George', 'o'))):
            d.plot(S[m][an]['drug_vs_sleep'], yi + (.12 if k else -.12), mk, color=col, mfc=col if ok else 'white', ms=3.4, mew=.8)
    c.axvline(.25, color=OPEN, lw=.7, ls='--'); c.text(.26, y[-1] - .4, 'C2 limit .25', color=OPEN, fontsize=5.5)
    c.axvline(0, color='#8C969C', lw=.6); c.set_xlim(-.1, .7)
    c.set_yticks(y, [lab[m] for m in M], fontsize=6); c.set_xlabel('sleep effect / drug effect (90\\% CI)')
    c.set_title(r'\textbf{c}\; how far sleep moves (filled: same sign in all 10 drug cells)', loc='left', fontsize=7)
    d.axvline(.5, color='#8C969C', lw=.6); d.set_yticks(y, [''] * len(M)); d.set_xlim(.45, 1.02); d.set_xlabel('window AUC, drug vs sleep')
    d.legend([Line2D([], [], ls='', marker=mk, color='k', mfc='none', ms=3.4) for mk in 'so'], ['Chibi', 'George'], fontsize=6, loc='lower left')
    d.set_title(r'\textbf{d}\; separating drug from sleep', loc='left', fontsize=7)
    # e: session means, oriented wake SD, state minus the session's eyes closed
    for u, g in W.groupby('unit'):
        ec = g[g.group == 'awake_ec']
        for grp in g.group.unique():
            if grp in ('KT', 'KTMD', 'MD', 'PF', 'SLP'):
                s = g[g.group == grp]
                dz = s.DZ.mean() - ec.DZ.mean(); se = s.SE.mean() - ec.SE.mean()   # windows are stored oriented (drug positive)
                e.plot(se, dz, MARK[animal_of(u)], color=COLOR[grp], mfc='none' if grp == 'SLP' else COLOR[grp], ms=3.6, mew=.8)
    e.axhline(0, color='#8C969C', lw=.6); e.axvline(0, color='#8C969C', lw=.6)
    e.set_xlabel('spectral entropy fall (wake SD)'); e.set_ylabel(r'$\Delta z$ fall (wake SD)')
    e.legend([Line2D([], [], ls='', marker='o', color=COLOR[g], mfc='none' if g == 'SLP' else COLOR[g], ms=3.6) for g in AGENTS],
             [SHORT[g].replace('\n', ' ') for g in AGENTS], fontsize=6, loc='upper left')
    e.set_title(r'\textbf{e}\; sessions: sleep moves spectral entropy, not $\Delta z$ (post hoc)', loc='left', fontsize=7)
    # f: human N3
    yy = np.arange(len(HUMAN))[::-1]
    for yi, (m, v) in zip(yy, HUMAN):
        f.barh(yi, v, height=.55, color=COLOR['ink'] if m == 'DZ' else '#3E6FB0', alpha=.8 if m == 'DZ' else .45, lw=0)
        f.text(v + (1 if v >= 0 else -1), yi, f'{v:+.1f}', va='center', ha='left' if v >= 0 else 'right', fontsize=6)
    f.axvline(0, color='#8C969C', lw=.6); f.set_xlim(-40, 30); f.set_yticks(yy, [lab[m] for m, _ in HUMAN], fontsize=6)
    f.set_xlabel("human N3 $-$ wake (each metric's null SD)")
    f.set_title(r'\textbf{f}\; human NREM (65 patients, sEEG)$^{T}$: $\Delta z$ moves too', loc='left', fontsize=7)
    save(fig, out / 'status-bench')


def save(fig, stem):
    for ext in ('png', 'pdf', 'svg'):
        fig.savefig(f'{stem}.{ext}', dpi=180 if ext == 'png' else None)
    plt.close(fig)


if __name__ == '__main__':
    R, out = Path(sys.argv[1]), Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
    figure_style(); plt.rcParams.update({'font.size': 7, 'axes.labelsize': 7, 'xtick.labelsize': 6.3, 'ytick.labelsize': 6.3, 'svg.hashsalt': 'status'})
    fig_dependence(R, out); fig_bench(R, out)
