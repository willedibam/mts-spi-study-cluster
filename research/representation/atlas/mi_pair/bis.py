"""openibis (BIS approximation) on the bench windows, from the 1 kHz NeuroTycho archives (rule preregs/bis-prereg.md, frozen before output).

run:   python bis.py run <banks dir> <raw archive dir> <out dir> <n workers>       (Gadi; one worker per archive)
score: python bis.py score <dir with bis_*.npz> <bench out dir holding bench-windows.csv.gz> <out dir>

Per banked window (stage A and B, the bench's rows and 32-channel subsets): the raw session at 1 kHz, notched at 50 Hz and common-average
referenced over the unit's good channels as in prepare.py, is cut from the in-state lead-in to 1 s after the window, resampled to 128 Hz
(polyphase 16/125, 0.5-s margins dropped) and run through openibis per channel. Primary: the 17 PSD epochs inside the window and BSR over
the window's 1-s segments. Sensitivity: the monitor's 30-s trailing PSD average ending at the window end (truncated at the state start, flagged).
"""
import sys, json, re, zipfile, numpy as np
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
import openibis as oi

NT, MARGIN, LEAD, HIST, POST = 1000, 500, 4000, 26000, 1000               # ms: source rate, resample margin, min lead-in, 30-s history, post-window
GROUPS = ('PF', 'KT', 'KTMD', 'MD', 'SLP')
FIELDS = ('BIS', 'MIX', 'BC1', 'BC2', 'BC3', 'BSRW', 'SAW', 'BIS30', 'MIX30')


def jobs(banks):
    """[(bank, row, kept-channel column indices)] exactly as bench.py run selects them."""
    from edges import STATES, sub32
    out = []
    for st in 'ab':
        man = json.load(open(f'{banks}/neurotycho-long-stage-{st}/manifest.json'))
        for g in GROUPS:
            rows = [r for r in man['rows'] if r['state'] in STATES and r['agent'] == g]
            S0 = sub32(rows[0]['M'])
            out += [(st, r, S0 if not (st == 'b' and g == 'SLP') else sub32(r['M'])) for r in rows]
    return out


def score_window(x, p):
    """x: (n, C) at 128 Hz with the window starting at sample p (a multiple of 64, >= 512). Returns (C, len(FIELDS)) and the 30-s truncation flag."""
    n0 = p // oi.NS - 4; n1 = n0 + 16                                    # 1-based PSD epochs inside the window: (n+4)*64 >= p, (n+8)*64 <= p + 1280
    b0, b1 = p // oi.NS - 6, p // oi.NS + 11                             # BSR epochs whose 1-s segment (n+6.5)*64 .. +128 lies inside the window
    lo30 = max(n1 - 59, 1, 512 // oi.NS - 4)                             # 30-s history, truncated to >= 4 s lead-in
    out = np.full((x.shape[1], len(FIELDS)), np.nan)
    for c in range(x.shape[1]):
        bsr, P, saw = oi.epochs(x[:, c], n1 + 1)
        C = oi.components(P[n0 - 1:n1]); B = 100 * bsr[b0 - 1:b1].mean()
        y, m = oi.mixer(C[None], B, raw=True)
        C30 = oi.components(P[lo30 - 1:n1]); B30 = 100 * bsr[max(0, n1 - 126):n1].mean()
        y30, m30 = oi.mixer(C30[None], B30, raw=True)
        out[c] = [y[0], m[0], *C, B, saw[n0 - 1:n1].mean(), y30[0], m30[0]]
    return out, lo30 > n1 - 59


def unit_run(args):
    from scipy.signal import resample_poly
    from prepare import mat_vector, nt_intervals, notch, NT_MAINS
    path, meta, wins = args
    good = meta['kept_channels'] + [meta['dropped_after_car']]
    res = []
    with zipfile.ZipFile(path) as z:
        names = set(z.namelist())
        full = {m[1].rsplit('/', 1)[1]: m[1] for n in names if (m := re.fullmatch(r'(.*/Session\d+)/Condition\.mat', n))}
        for s in sorted({w[1]['session'] for w in wins}):
            iv = [v for vs in nt_intervals(z.read(f'{full[s]}/Condition.mat')).values() for v in vs]
            need = sorted({meta['kept_channels'][j] for _, r, cols in wins if r['session'] == s for j in cols})
            tot, keep = None, {}
            for ch in good:
                v = notch(np.nan_to_num(mat_vector(z.read(f'{full[s]}/ECoG_ch{ch}.mat'))), NT, NT_MAINS)
                tot = v.copy() if tot is None else tot + v
                if ch in need: keep[ch] = v
            car = {ch: v - tot / len(good) for ch, v in keep.items()}; del tot, keep
            for st, r, cols in wins:
                if r['session'] != s: continue
                a = int(round(r['start_s'] * NT)); [(i0, i1)] = [(i, j) for i, j in iv if i <= a and a + 10 * NT <= j]
                pre = min(HIST, ((a - MARGIN - i0) // 500) * 500); assert pre >= LEAD, (r['id'], pre)
                X = np.column_stack([car[meta['kept_channels'][j]][a - pre - MARGIN:a + 10 * NT + POST + MARGIN] for j in cols])
                assert a + 10 * NT + POST + MARGIN <= i1 and X.shape[0] == pre + 12000, r['id']
                y = resample_poly(X, 16, 125, axis=0)[64:-64]                 # 0.5-s margins at 128 Hz
                o, trunc = score_window(y, pre * 128 // NT)
                rms = float(np.sqrt(np.mean(X[pre + MARGIN:pre + MARGIN + 10 * NT] ** 2)))
                res.append((st, r['id'], o, trunc, rms, pre))
    return res


def run(banks, raw, outd, nw):
    from multiprocessing import Pool
    man = json.load(open(f'{banks}/neurotycho-long/manifest.json')); U = {u['unit']: u for u in man['preprocessing']['units']}
    J = jobs(banks); by = {}
    for st, r, cols in J:
        assert r['M'] == len(U[r['unit']]['kept_channels']), r['id']
        by.setdefault(r['unit'], []).append((st, r, cols))
    tasks = sorted(((f'{raw}/{u}.zip', U[u], w) for u, w in by.items()), key=lambda t: -len(t[2]))
    Path(outd).mkdir(parents=True, exist_ok=True); rows = {r['id']: r for _, r, _ in J}
    with Pool(int(nw)) as p:
        for res in p.imap_unordered(unit_run, tasks):
            u = rows[res[0][1]]['unit']
            np.savez(f'{outd}/bis_{u}.npz', stage=[x[0] for x in res], id=[x[1] for x in res], X=np.array([x[2] for x in res]),
                     trunc30=[x[3] for x in res], rms=[x[4] for x in res], pre_ms=[x[5] for x in res], fields=FIELDS)
            print('done', u, len(res), flush=True)


def score(d, bench, outd):
    import pandas as pd
    from bench import score_frame
    fr = []
    for p in sorted(Path(d).glob('bis_*.npz')):
        with np.load(p) as a:
            X = a['X']; f = pd.DataFrame(np.nanmean(X, axis=1), columns=FIELDS)
            f['id'] = a['id']; f['trunc30'] = a['trunc30']; f['rms'] = a['rms']
            f['sat_lo'] = (X[:, :, 1] <= -40).mean(1); f['sat_hi'] = (X[:, :, 1] >= 110).mean(1); f['nan'] = np.isnan(X[:, :, 0]).mean(1)
            fr.append(f)
    b = pd.concat(fr, ignore_index=True).drop_duplicates('id')
    W = pd.read_csv(Path(bench) / 'bench-windows.csv.gz')
    df = W[['id', 'unit', 'state', 'animal', 'group', 'DZ', 'sw_raw']].rename(columns={'sw_raw': 'SW'}).merge(b, on='id', how='left')
    assert df.BIS.notna().all(), 'windows without a score'
    print('diagnostics by group (channel means): BIS, mixer input, BSR %, sawtooth share, clamp low/high share, raw RMS, 30-s truncated')
    print(df.groupby('group')[['BIS', 'MIX', 'BSRW', 'SAW', 'sat_lo', 'sat_hi', 'rms', 'trunc30']].mean().round(3).to_string())
    eo = df[df.state == 'awake_eo']
    flat = eo.groupby('unit').BIS.std(ddof=1).eq(0).any(); clamped = ((eo.sat_lo + eo.sat_hi) > .5).mean() > .5
    print(f'uninformative BIS rule: zero eyes-open SD in a session {flat}; >50% of eyes-open windows mostly clamped {clamped}')
    metrics = ('DZ', 'BIS', 'BIS30', 'MIX', 'BC1', 'BC2', 'BC3')
    res = score_frame(df, metrics, outd, 'bis')
    json.dump(dict(uninformative=bool(flat or clamped), sawtooth=df.groupby('group').SAW.mean().to_dict(), bsr=df.groupby('group').BSRW.mean().to_dict(),
                   rms=df.groupby('group').rms.mean().to_dict(), trunc30=df.groupby('group').trunc30.mean().to_dict()),
              open(Path(outd) / 'bis-diagnostics.json', 'w'), indent=1)
    return res


if __name__ == '__main__':
    {'run': lambda: run(*sys.argv[2:6]), 'score': lambda: score(*sys.argv[2:5])}[sys.argv[1]]()
