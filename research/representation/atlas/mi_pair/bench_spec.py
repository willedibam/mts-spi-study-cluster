"""Omega complexity and the pair-mean Gaussian MI rate against Δz (rule preregs/bench-spec-prereg.md, frozen before output).

run:   python bench_spec.py run <bank dir> <out.npz> <agent> <rowmode: first|row> <n workers>   (same windows as bench.py run)
score: python bench_spec.py score <dir with bs_*.npz> <bench results dir> <out dir>
"""
import sys, json, numpy as np
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
FS = 100
COLS = ('OMEGA', 'MIR')


def one(x):
    x = x - x.mean(0); T, M = x.shape; iu = np.triu_indices(M, 1)
    lam = np.clip(np.linalg.eigvalsh(np.corrcoef(x.T)), 0, None); p = lam[lam > 0] / lam.sum(); omega = np.exp(-np.sum(p * np.log(p)))
    n = FS; hw = np.hanning(n)[:, None]
    X = np.stack([np.fft.rfft((x[s:s + n] - x[s:s + n].mean(0)) * hw, axis=0) for s in range(0, T - n + 1, n // 2)]); fr = np.fft.rfftfreq(n, 1 / FS)
    Xb = X[:, (fr >= 1) & (fr <= 40)]; S = np.einsum('sfi,sfj->fij', Xb, Xb.conj()) / len(X); d = np.real(np.einsum('fii->fi', S))
    coh = np.minimum(np.abs(S[:, iu[0], iu[1]]) ** 2 / (d[:, iu[0]] * d[:, iu[1]]), 1 - 1e-12)
    mir = (-np.log1p(-coh).sum(0) * (fr[1] - fr[0]) / FS).mean()
    return np.array([omega, mir])


def score(d, bench, outd):
    import pandas as pd
    from bench import score_frame
    fr = []
    for p in sorted(Path(d).glob('bs_*.npz')):
        with np.load(p) as a:
            f = pd.DataFrame(a['X'], columns=COLS); f['id'] = a['id']; fr.append(f)
    b = pd.concat(fr, ignore_index=True).drop_duplicates('id')
    W = pd.read_csv(Path(bench) / 'bench-windows.csv.gz')
    df = W[['id', 'unit', 'state', 'animal', 'group', 'DZ', 'sw_raw']].rename(columns={'sw_raw': 'SW'}).merge(b, on='id', how='left', validate='1:1')
    assert df[list(COLS)].notna().all().all(), 'windows without a score'
    print('raw means by group:'); print(df.groupby('group')[list(COLS)].mean().round(4).to_string())
    return score_frame(df, ('DZ',) + COLS, outd, 'spec')


if __name__ == '__main__':
    if sys.argv[1] == 'score':
        score(*sys.argv[2:5]); sys.exit()
    from multiprocessing import Pool
    from edges import STATES, sub32, meta
    _, _, d, out, agent, rowmode, nw = sys.argv
    man = json.load(open(f'{d}/manifest.json')); W = np.load(f'{d}/windows.npz')
    rows = [r for r in man['rows'] if r['state'] in STATES and r['agent'] in agent.split(',')]
    S0 = sub32(rows[0]['M']); sub = lambda r: S0 if rowmode == 'first' else sub32(r['M'])
    with Pool(int(nw)) as p: res = p.map(one, [W[r['id']].astype(float)[:, sub(r)] for r in rows], chunksize=4)
    m, _ = meta(rows, man); np.savez(out, X=np.array(res), **m); print('done', out, flush=True)
