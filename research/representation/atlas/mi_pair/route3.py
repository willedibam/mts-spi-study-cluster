"""Route-3 test: joint IAAFT in the ICA source basis, remixed, against the channel basis (rule preregs/route3-prereg.md).

run:   python route3.py run <stage 1|2> <bank a> <bank b> <out dir> <shard i> <n shards> <n workers> <B>
       One file per session, r3_<stage>_<unit>.npz; existing files are skipped, so a killed job resumes.
check: python route3.py check <bank a> <bank b>   (invariants on one wake-only window: no KSG, no drug window read)
score: python route3.py score <stage 1|2> <dir with r3_*.npz> <out dir> [<mens dir, stage 2 bridge>]

Choices the prereg leaves open, fixed here before any output:
- Windows: bench states of edges.STATES, banks a then b, manifest order; k = position in that global list.
  Channel subsets follow mens exactly: per bank and agent call, the first row's sub32 (rowmode 'first'),
  except bank b SLP (rowmode 'row').
- Session index: position of the unit in the sorted list of all units of both banks; FastICA random_state is that
  index (+1000, +2000 on retry). Synthetic sessions and per-state fits use the same random_state as their real session.
  Converged means n_iter_ < max_iter (warnings are recorded, not ignored).
- Draw seeds: [k, b, world code, final code] with world codes real 0, R3 1, R3o 2, R2 3 and final codes
  marginal 0, spectrum 1. The basis is not in the seed, so S_m, I_m and I_m^st share draws' random numbers; with
  W = I the I arms equal the S arms draw for draw (the prereg's bridge).
- World construction: shifts for window k from default_rng([k, 99, world code]); R3o's second set of sources from
  default_rng([k, 98, world code]); Q per session from default_rng([session index, 97]). Shifts are integers in
  [100, 900] samples. R2's gain: channel mean of x^2, circular moving average over 50 samples, square root,
  divided by its mean.
- Stage 1 computes all five arms in all three worlds (the prereg's gates read I_m, I_s in R3 and R3o, I_m^st in
  R3, and the R2 retentions; the rest is reported).
- The real-session ICA (all bench states of the session) gives the sources from which stage 1 builds its worlds.
"""
import sys, json, warnings, numpy as np
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
FS, MAXIT = 100, 2000
WORLD = {'real': 0, 'R3': 1, 'R3o': 2, 'R2': 3}
FINAL = {'marginal': 0, 'spectrum': 1}
ARMS = {'S_m': ('S', 'marginal'), 'S_s': ('S', 'spectrum'), 'I_m': ('I', 'marginal'), 'I_s': ('I', 'spectrum'), 'I_m^st': ('Ist', 'marginal')}
STAGE1_ANIMALS, STAGE1_STATES = ('Chibi', 'George'), ('awake_eo', 'awake_ec', 'drug')


# ---------- data ----------
def windows(da, db):
    """Every bench-state window of both banks with the mens channel subset: list of dicts with x (1000, 32)."""
    from edges import STATES, sub32
    out = []
    for tag, d in (('a', da), ('b', db)):
        man = json.load(open(f'{d}/manifest.json')); W = np.load(f'{d}/windows.npz')
        rows = [r for r in man['rows'] if r['state'] in STATES]
        sub = {}
        for a in ('PF', 'KT', 'KTMD', 'MD', 'SLP'):
            ra = [r for r in rows if r['agent'] == a]
            for r in ra: sub[r['id']] = sub32(r['M']) if (tag == 'b' and a == 'SLP') else sub32(ra[0]['M'])
        for r in rows:
            out.append(dict(id=r['id'], unit=r['unit'], state=r['state'], agent=r['agent'], animal=r['animal'], start=r['start_s'],
                            bank=tag, x=W[r['id']].astype(float)[:, sub[r['id']]]))
    for k, w in enumerate(out): w['k'] = k
    return out


def standardise(xs):
    """Per window, subtract each channel's mean; per session, divide each channel by its SD pooled over the windows."""
    xs = [x - x.mean(0) for x in xs]; sd = np.sqrt(np.mean(np.concatenate(xs) ** 2, 0)); return [x / sd for x in xs]


def ica(xs, seed):
    """FastICA on the concatenated windows, full rank. Returns A, W = inv(A) and a diagnostic dict."""
    from sklearn.decomposition import FastICA
    X = np.concatenate(xs); M = X.shape[1]; tries = 0
    for rs in (seed, seed + 1000, seed + 2000):
        with warnings.catch_warnings(record=True) as wl:
            warnings.simplefilter('always')
            f = FastICA(n_components=M, whiten='unit-variance', fun='logcosh', max_iter=MAXIT, tol=1e-5, random_state=rs).fit(X)
        tries += 1
        if f.n_iter_ < MAXIT: break
    A = f.mixing_; Wm = np.linalg.inv(A)
    return A, Wm, dict(converged=bool(f.n_iter_ < MAXIT), n_iter=int(f.n_iter_), tries=tries, n_warn=len(wl),
                       aw_err=float(np.abs(A @ f.components_ - np.eye(M)).max()), cond=float(np.linalg.cond(A)))


# ---------- worlds (stage 1) ----------
def shift(s, rng):
    off = rng.integers(FS, 9 * FS + 1, s.shape[1]); return np.stack([np.roll(s[:, j], off[j]) for j in range(s.shape[1])], 1), off


def worlds(ws, A, Wm, sidx):
    """Synthetic windows of one session per world, built from the real sources s = W x (x standardised)."""
    from edges import ns
    from scipy.ndimage import uniform_filter1d
    xs = standardise([w['x'] for w in ws]); S = [x @ Wm.T for x in xs]; M = A.shape[0]
    Q = np.linalg.qr(np.random.default_rng([sidx, 97]).standard_normal((M, M)))[0]
    nxt = {}
    for st in STAGE1_STATES:
        idx = [i for i, w in enumerate(ws) if w['state'] == st]
        for a, b in zip(idx, idx[1:] + idx[:1]): nxt[a] = b
    out = {'R3': [], 'R3o': [], 'R2': []}; diag = []
    for i, w in enumerate(ws):
        k = w['k']
        s1, off = shift(S[i], np.random.default_rng([k, 99, WORLD['R3']])); out['R3'].append(s1 @ A.T)
        d = np.abs(off[:, None] - off[None, :])[np.triu_indices(M, 1)]
        a1, _ = shift(S[i], np.random.default_rng([k, 99, WORLD['R3o']])); a2, _ = shift(S[nxt[i]], np.random.default_rng([k, 98, WORLD['R3o']]))
        out['R3o'].append((a1 @ A.T + a2 @ (A @ Q).T) / np.sqrt(2))
        g, _ = shift(S[i], np.random.default_rng([k, 99, WORLD['R2']]))
        h = np.sqrt(uniform_filter1d(np.mean(xs[i] ** 2, 1), FS // 2, mode='wrap')); h = h / h.mean()
        out['R2'].append((ns(g) * h[:, None]) @ A.T)
        diag.append(dict(near_offsets=float(np.mean(d < 10))))  # share of source pairs whose shifts differ by under 0.1 s
    return out, diag


# ---------- passes ----------
def draw(x, arm, A, Wm, seed):
    """One surrogate of the standardised window x for an arm, before normal scoring. Returns (channel draw, source draw)."""
    from mtsspi.surrogates import multivariate_iaaft
    basis, final = ARMS[arm]; rng = np.random.default_rng(seed)
    if basis == 'S': return multivariate_iaaft(x, rng, final=final)[0], None
    s = multivariate_iaaft(x @ Wm.T, rng, final=final)[0]; return s @ A.T, s


def env_coupling(s):
    """Mean pairwise Spearman correlation of source envelopes |Hilbert(s_k)|."""
    from scipy.signal import hilbert
    from scipy.stats import rankdata
    e = np.apply_along_axis(rankdata, 0, np.abs(hilbert(s, axis=0))); c = np.corrcoef(e.T); return float(c[np.triu_indices(len(c), 1)].mean())


def task(args):
    """One pass: G and K per pair for the recording (b = -1) or for draw b of an arm, with source diagnostics."""
    from edges import edge_mi, ns
    from scipy.stats import kurtosis
    x, k, world, arm, b, A, Wm = args
    if b < 0: c, s = x, x @ Wm.T
    else: c, s = draw(x, arm, A, Wm, [k, b, WORLD[world], FINAL[ARMS[arm][1]]])
    g, kk = edge_mi(ns(c))
    return g, kk, (kurtosis(s, axis=0).mean(), env_coupling(s)) if s is not None else (np.nan, np.nan)


def run(stage, da, db, outd, shard, nsh, nw, B):
    from multiprocessing import Pool
    allw = windows(da, db); units = sorted({w['unit'] for w in allw}); sidx = {u: i for i, u in enumerate(units)}; ws = allw
    if stage == 1:
        ws = [w for w in allw if w['animal'] in STAGE1_ANIMALS and w['agent'] != 'SLP' and w['state'] in STAGE1_STATES]
    mine = sorted({w['unit'] for w in ws}); load = {u: sum(w['unit'] == u for w in ws) for u in mine}; bins = [[] for _ in range(nsh)]
    for u in sorted(mine, key=lambda u: (-load[u], u)): min(bins, key=lambda b: (sum(load[v] for v in b), len(b))).append(u)
    Path(outd).mkdir(parents=True, exist_ok=True)
    with Pool(nw) as p:
        for u in sorted(bins[shard]):
            out = Path(outd) / f'r3_{stage}_{u}.npz'
            if out.exists(): print('exists', out, flush=True); continue
            sw = sorted([w for w in ws if w['unit'] == u], key=lambda w: (w['state'], w['start']))
            if stage == 1:  # real fit on all bench states of the session, then the worlds, then their own fits
                real = sorted([w for w in allw if w['unit'] == u], key=lambda w: w['start'])
                A0, W0, d0 = ica(standardise([w['x'] for w in real]), sidx[u])
                syn, wdiag = worlds(sw, A0, W0, sidx[u]); sets = {wd: standardise(syn[wd]) for wd in syn}
            else:
                sets = {'real': standardise([w['x'] for w in sw])}; d0, wdiag = {}, []
            fits = {}
            for wd, xs in sets.items():
                fits[wd] = ica(xs, sidx[u])
                for st in sorted({w['state'] for w in sw}):
                    fits[(wd, st)] = ica([x for x, w in zip(xs, sw) if w['state'] == st], sidx[u])
            jobs, keys = [], []
            for wd, xs in sets.items():
                for x, w in zip(xs, sw):
                    jobs.append((x, w['k'], wd, 'real', -1, *fits[wd][:2])); keys.append((wd, w['id'], 'real'))
                    for arm in ARMS:
                        A, Wm, _ = fits[(wd, w['state'])] if arm == 'I_m^st' else fits[wd]
                        for b in range(B): jobs.append((x, w['k'], wd, arm, b, A, Wm)); keys.append((wd, w['id'], arm))
            acc = {}
            for key, r in zip(keys, p.imap(task, jobs, chunksize=1)): acc.setdefault(key, []).append(r)
            save = {}
            for (wd, wid, arm), rs in acc.items():  # draws in order b = 0..B-1
                pre = f'{wd}|{wid}|{arm}|'; save[pre + 'g'] = np.array([r[0] for r in rs], np.float32); save[pre + 'k'] = np.array([r[1] for r in rs], np.float32)
                save[pre + 'kurt'] = np.array([r[2][0] for r in rs], np.float32); save[pre + 'env'] = np.array([r[2][1] for r in rs], np.float32)
            meta = dict(unit=u, sidx=sidx[u], stage=stage, B=B, worlds=list(sets), arms=list(ARMS),
                        windows=[{k_: w[k_] for k_ in ('id', 'unit', 'state', 'agent', 'animal', 'bank', 'k', 'start')} for w in sw],
                        ica={('|'.join(f) if isinstance(f, tuple) else f): v[2] for f, v in fits.items()}, ica_real=d0, world_diag=wdiag)
            np.savez(out, meta=json.dumps(meta, default=str), **save); print('done', out, flush=True)


# ---------- check (no KSG, no drug window) ----------
def check(da, db):
    ws = windows(da, db); u = sorted({w['unit'] for w in ws})[0]
    sw = [w for w in ws if w['unit'] == u and w['state'] in ('awake_eo', 'awake_ec')]; xs = standardise([w['x'] for w in sw])
    A, Wm, d = ica(xs, 0); print('ICA on wake windows of', u, d)
    x = xs[0]; M = x.shape[1]; I = np.eye(M); seed = [sw[0]['k'], 0, 0, 1]
    for arm in ('I_m', 'I_s'):
        a, _ = draw(x, arm, I, I, seed); b_, _ = draw(x, 'S_' + arm[-1], I, I, seed); print(f'bridge W=I {arm}: max |I - S| = {np.abs(a - b_).max():.2e}')
    F0 = np.fft.rfft(x, axis=0); C0 = np.einsum('fi,fj->fij', F0, F0.conj())
    for arm in ('S_s', 'I_s', 'S_m', 'I_m'):
        c, s = draw(x, arm, A, Wm, seed); F = np.fft.rfft(c, axis=0); C = np.einsum('fi,fj->fij', F, F.conj())
        e = np.abs(C - C0).max() / np.abs(C0).max(); mk = np.abs(np.sort(c, 0) - np.sort(x, 0)).max() / np.abs(x).max()
        print(f'{arm}: cross-spectrum max rel err {e:.2e}; channel marginal max rel err {mk:.2e}' + (f'; source marginal err {np.abs(np.sort(s, 0) - np.sort(x @ Wm.T, 0)).max() / np.abs(x @ Wm.T).max():.2e}' if s is not None else ''))
    syn, wd = worlds([dict(w, state='awake_eo') for w in sw], A, Wm, 0)
    from scipy.stats import kurtosis
    S0 = x @ Wm.T; S1 = syn['R3'][0] @ Wm.T
    print('R3 sources: kurtosis equal', np.allclose(np.sort(kurtosis(S0, axis=0)), np.sort(kurtosis(S1, axis=0))),
          '| max |corr| real', np.abs(np.corrcoef(S0.T) - I).max().round(3), 'R3', np.abs(np.corrcoef(S1.T) - I).max().round(3))
    print('env coupling real', round(env_coupling(S0), 3), 'R3', round(env_coupling(S1), 3), 'R2', round(env_coupling(syn['R2'][0] @ Wm.T), 3))
    print('near-offset share', np.mean([q['near_offsets'] for q in wd]).round(4))


# ---------- score ----------
def table(d, stage):
    """Per (world, window, arm): zr, mean and sd of draw z, dz_ens, dz_raw, kurtosis and envelope diagnostics."""
    import pandas as pd
    fz = lambda a, b: np.arctanh(np.corrcoef(a, b)[0, 1]); rows, icas = [], []
    for p in sorted(Path(d).glob(f'r3_{stage}_*.npz')):
        with np.load(p) as a:
            m = json.loads(str(a['meta'])); icas.append(dict(unit=m['unit'], **{f'{k}_{q}': v for k, d_ in m['ica'].items() for q, v in d_.items()}))
            for wd in m['worlds']:
                for w in m['windows']:
                    g = lambda arm, f: a[f"{wd}|{w['id']}|{arm}|{f}"].astype(float)
                    zr = fz(g('real', 'g')[0], g('real', 'k')[0]); base = dict(world=wd, **{k: w[k] for k in ('id', 'unit', 'state', 'agent', 'animal')},
                                                                         zr=zr, kurt_real=g('real', 'kurt')[0], env_real=g('real', 'env')[0])
                    for arm in m['arms']:
                        zs = np.array([fz(a_, b_) for a_, b_ in zip(g(arm, 'g'), g(arm, 'k'))]); ku, en = g(arm, 'kurt'), g(arm, 'env'); ku, en = ku[np.isfinite(ku)], en[np.isfinite(en)]
                        rows.append(dict(base, arm=arm, zs_mean=zs.mean(), zs_sd=zs.std(ddof=1), dz_ens=(zr - zs.mean()) / zs.std(ddof=1), dz_raw=zr - zs.mean(),
                                         kurt_draw=ku.mean() if len(ku) else np.nan, env_draw=en.mean() if len(en) else np.nan,
                                         env_z=(base['env_real'] - en.mean()) / en.std(ddof=1) if len(en) > 1 else np.nan))
    return pd.DataFrame(rows), pd.DataFrame(icas)


def units_sd(df, c):
    """Window minus its session's eyes-closed mean, in eyes-open SD units, within each (world, arm)."""
    out = df[c] * np.nan
    for _, g in df.groupby(['world', 'arm']):
        dd = g[c] - g.unit.map(g[g.state == 'awake_ec'].groupby('unit')[c].mean()); out[g.index] = dd / dd[g.state == 'awake_eo'].std(ddof=1)
    return out


def drug_sessions(df, c):
    s = df[df.state == 'drug'].groupby(['world', 'arm', 'unit', 'animal'])[c].mean().reset_index(); return s


def boot_ratio(num, den, n=10000, seed=0):
    """Ratio of means over sessions (paired), 90% percentile CI from a session bootstrap; also the CI of den alone."""
    rng = np.random.default_rng(seed); i = rng.integers(0, len(num), (n, len(num)))
    r = num[i].mean(1) / den[i].mean(1); dm = den[i].mean(1)
    return dict(ratio=float(num.mean() / den.mean()), ci90=np.percentile(r, [5, 95]).tolist(), den=float(den.mean()), den_ci90=np.percentile(dm, [5, 95]).tolist())


def score(stage, d, outd, mensd=None):
    import pandas as pd
    from scipy import stats
    df, ic = table(d, stage); Path(outd).mkdir(parents=True, exist_ok=True)
    for c in ('dz_ens', 'dz_raw'): df[c + '_sd'] = units_sd(df, c)
    print('ICA: sessions', len(ic), '| all converged', bool(ic.filter(like='_converged').all().all()),
          '| retries', int((ic.filter(like='_tries') > 1).sum().sum()), '| max AW err', float(ic.filter(like='_aw_err').max().max()), '| max cond', round(float(ic.filter(like='_cond').max().max()), 1))
    out = dict(stage=stage, n_windows=int(df.id.nunique()), ica=ic.to_dict('list'))
    print('\nmean source excess kurtosis, real against I-arm draws, by world:'); print(df[df.arm.str.startswith('I')].groupby(['world', 'arm'])[['kurt_real', 'kurt_draw']].mean().round(3).to_string())
    print('\ndz_ens raw means by world, arm and state:'); print(df.groupby(['world', 'arm', 'state']).dz_ens.mean().unstack().round(3).to_string())
    S = drug_sessions(df, 'dz_ens_sd'); Sr = drug_sessions(df, 'dz_raw')
    print('\nD (mean over drug sessions, eyes-open SD units) by world and arm:'); print(S.groupby(['world', 'arm']).dz_ens_sd.mean().unstack().round(3).to_string())
    if stage == 1:
        res = {}
        for wd in ('R3', 'R3o', 'R2'):
            Dw = S[S.world == wd].pivot(index='unit', columns='arm', values='dz_ens_sd')
            for num, den in (('I_m', 'S_m'), ('I_s', 'S_s'), ('I_m^st', 'S_m')):
                res[f'{wd}|{num}/{den}'] = boot_ratio(Dw[num].values, Dw[den].values)
        out['ratios'] = res
        inside = lambda r: -.25 < r['ci90'][0] and r['ci90'][1] < .25; ex0 = lambda r: r['den_ci90'][0] > 0 or r['den_ci90'][1] < 0
        G = {}
        for nm, keys in (('G1', ('R3|I_m/S_m', 'R3|I_s/S_s')), ('G1st', ('R3|I_m^st/S_m',)), ('G3', ('R3o|I_m/S_m', 'R3o|I_s/S_s'))):
            G[nm] = {k: dict(informative=ex0(res[k]), inside=inside(res[k]), upper=res[k]['ci90'][1]) for k in keys}
        G['G2'] = {k: dict(informative=ex0(res[k]), retention=res[k]['ratio'], ci90=res[k]['ci90']) for k in ('R2|I_m/S_m', 'R2|I_s/S_s')}
        out['gates'] = G
        g1 = [G['G1'][k] for k in G['G1']]
        out['G1_verdict'] = 'uninformative' if not all(v['informative'] for v in g1) else ('pass' if all(v['inside'] for v in g1) else
                                                                                        ('pass_one_final' if any(v['inside'] for v in g1) else 'fail'))
        out['capacity_DS_R3'] = {f: dict(D=res[f'R3|I_{f[-1]}/{f}']['den'], ci90=res[f'R3|I_{f[-1]}/{f}']['den_ci90'],
                                         D_raw=float(Sr[(Sr.world == 'R3') & (Sr.arm == f)].dz_raw.mean())) for f in ('S_m', 'S_s')}
        print('capacity, D_S in R3 (compare with stage-2 real D_S):', out['capacity_DS_R3'])
        for k, r in res.items(): print(f"{k:16s} ratio {r['ratio']:+.3f} [{r['ci90'][0]:+.3f}, {r['ci90'][1]:+.3f}]  D_den {r['den']:+.3f} [{r['den_ci90'][0]:+.3f}, {r['den_ci90'][1]:+.3f}]")
        print('\ngates:', json.dumps(G, indent=1)); print('G1 verdict:', out['G1_verdict'])
        print('\nenvelope coupling of sources (real world sources), by world and state:'); print(df[df.arm == 'I_m'].groupby(['world', 'state']).env_real.mean().unstack().round(4).to_string())
    else:
        D = S[S.world == 'real']; out['by_arm'] = {}
        for arm in ARMS:
            am = D[D.arm == arm].groupby('animal').dz_ens_sd.mean(); t = stats.ttest_1samp(am, 0)
            out['by_arm'][arm] = dict(animals=am.round(3).to_dict(), neg=int((am < 0).sum()), t=float(t.statistic), p1=float(t.pvalue / 2 if t.statistic < 0 else 1 - t.pvalue / 2))
            print(f"{arm:7s} animals {out['by_arm'][arm]['animals']} neg {out['by_arm'][arm]['neg']}/4 t(3) {t.statistic:+.2f} p1 {out['by_arm'][arm]['p1']:.3f}")
        b = out['by_arm']; out['R0'] = {f: b[f]['neg'] == 4 for f in ('S_m', 'S_s')}
        out['Q1_survives'] = all(b[f]['neg'] == 4 and b[f]['p1'] < .05 for f in ('I_m', 'I_s'))
        Dw = D.pivot(index='unit', columns='arm', values='dz_ens_sd')
        out['Q1b'] = {f'{n}/{d_}': boot_ratio(Dw[n].values, Dw[d_].values) for n, d_ in (('I_m', 'S_m'), ('I_s', 'S_s'), ('I_m^st', 'S_m'))}
        for k, r in out['Q1b'].items():
            r['reading'] = 'mostly not route 3' if r['ci90'][0] > .5 else ('route 3 suffices' if r['ci90'][1] < .25 else 'partial')
            print(f"Q1b {k:12s} {r['ratio']:+.3f} [{r['ci90'][0]:+.3f}, {r['ci90'][1]:+.3f}] -> {r['reading']}")
        print('R0', out['R0'], '| Q1 survives:', out['Q1_survives'])
        e = df[(df.world == 'real') & (df.arm == 'I_m')].copy(); e['env_z_sd'] = units_sd(e.assign(world='real', arm='I_m'), 'env_z'); e['env_real_sd'] = units_sd(e, 'env_real')
        q2 = e[e.state == 'drug'].groupby(['unit', 'animal'])[['env_z_sd', 'env_real_sd']].mean().groupby('animal').mean()
        out['Q2'] = q2.round(3).to_dict(); print('\nQ2 envelope coupling, drug vs EC (animal means, EO SD units):'); print(q2.round(3).to_string())
        sl = df[(df.world == 'real') & (df.arm == 'I_m') & (df.state == 'sleep')].groupby('unit').dz_ens_sd.mean().values
        dr = D[D.arm == 'I_m'].dz_ens_sd.values; rng = np.random.default_rng(0)
        bs = [sl[rng.integers(0, len(sl), len(sl))].mean() / dr[rng.integers(0, len(dr), len(dr))].mean() for _ in range(10000)]
        out['Q3'] = dict(ratio=float(sl.mean() / dr.mean()), ci90=np.percentile(bs, [5, 95]).tolist()); print('Q3 sleep/drug under I_m', out['Q3'])
        if mensd:  # bridge: real z equals mens; S_s against mens dz_ens
            mz = {}
            for p in sorted(Path(mensd).glob('mn_*.npz')):
                with np.load(p) as a:
                    for i, wid in enumerate(a['id']): mz[str(wid)] = np.arctanh(np.corrcoef(a['g'][i].astype(float), a['k'][i].astype(float))[0, 1])
            r = df[(df.world == 'real') & (df.arm == 'S_s')]; dzr = np.array([mz[i] for i in r.id]) - r.zr.values
            out['bridge_real_z_maxabs'] = float(np.abs(dzr).max()); print('bridge: max |zr - mens zr| =', out['bridge_real_z_maxabs'])
            mw = pd.read_csv(Path(mensd) / 'mn-windows.csv.gz') if (Path(mensd) / 'mn-windows.csv.gz').exists() else None
            if mw is not None:
                j = r.merge(mw[['id', 'dz_ens']], on='id', suffixes=('', '_mens')); out['bridge_Ss_spearman'] = float(stats.spearmanr(j.dz_ens, j.dz_ens_mens)[0]); print('S_s vs mens dz_ens Spearman', out['bridge_Ss_spearman'])
    json.dump(out, open(Path(outd) / f'r3-{stage}-score.json', 'w'), indent=1, default=float); df.to_csv(Path(outd) / f'r3-{stage}-windows.csv.gz', index=False)


if __name__ == '__main__':
    c = sys.argv[1]
    if c == 'run':
        st, da, db, o, i, n, nw, B = sys.argv[2:10]; run(int(st), da, db, o, int(i), int(n), int(nw), int(B))
    elif c == 'check': check(*sys.argv[2:4])
    elif c == 'score': score(int(sys.argv[2]), sys.argv[3], sys.argv[4], sys.argv[5] if len(sys.argv) > 5 else None)
