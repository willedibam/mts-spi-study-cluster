"""Post hoc diagnostic of the route-3 stage-1 G1 failure (route3-result.md). Synthetic only, no real windows.

A 2x2 on pure route-3 worlds (independent sources, x = A s):
- unmixing: oracle (the generating A, after standardisation) against an ICA refit (route3.ica on the session);
- sources: bursty (Gaussian AR(1) times an independent slow log-normal gain per source) against scrambled
  (each bursty source replaced by its own univariate IAAFT draw: same marginal and spectrum, no burst timing).
Readout per window: dz_raw = atanh z_real - mean_b atanh z_draw for S_m (channel basis) and I_m (source basis, both
unmixings). A null that contains route 3 should give I_m dz_raw near 0 while S_m is negative.

python route3_diag.py <n workers> [n eval windows] [B]
"""
import sys, numpy as np
from pathlib import Path
sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parent.parent)]
from route3 import standardise, ica, draw
M, T, NWIN, SIG, LAM = 32, 1000, 30, 0.4, 4.


def sources(rng):
    from scipy.ndimage import gaussian_filter1d
    from scipy.signal import lfilter
    n = lfilter([1.], [1., -.9], rng.standard_normal((T, M)), axis=0)
    u = gaussian_filter1d(rng.standard_normal((T, M)), 25, axis=0, mode='wrap'); u /= u.std(0)
    return n * np.exp(SIG * u)


def scramble(s, rng):
    from mtsspi.surrogates import multivariate_iaaft
    return np.stack([multivariate_iaaft(s[:, [j]], rng, final='marginal')[0][:, 0] for j in range(M)], 1)


def task(a):
    from edges import edge_mi, ns
    x, arm, A, Wm, seed = a
    c = x if arm == 'real' else draw(x, arm, A, Wm, seed)[0]
    g, k = edge_mi(ns(c)); return np.arctanh(np.corrcoef(g, k)[0, 1])


def main(nw, neval=6, B=6):
    from multiprocessing import Pool
    from scipy.stats import kurtosis
    rng = np.random.default_rng(20261129); i = np.arange(M)
    A = np.exp(-np.abs(i[:, None] - i[None, :]) / LAM) + .3 * rng.standard_normal((M, M)) / np.sqrt(M)
    S = {'bursty': [sources(rng) for _ in range(NWIN)]}; S['scrambled'] = [scramble(s, rng) for s in S['bursty']]
    jobs, keys = [], []
    for cond, ss in S.items():
        print(cond, 'mean source excess kurtosis', round(float(np.mean([kurtosis(s, axis=0).mean() for s in ss])), 2), flush=True)
        raw = [s @ A.T for s in ss]; xs = standardise(raw)
        sd = np.sqrt(np.mean(np.concatenate([r - r.mean(0) for r in raw]) ** 2, 0)); Ao = A / sd[:, None]; Wo = np.linalg.inv(Ao)
        Ar, Wr, d = ica(xs, 0); print(cond, 'refit', d, flush=True)
        P = np.abs(Wr @ Ao); P = P / P.max(1, keepdims=True); print(cond, 'refit vs oracle: mean second-largest |W_refit A_oracle| per row (0 = perfect)', round(float(np.sort(P, 1)[:, -2].mean()), 3), flush=True)
        for w in range(neval):
            x = xs[w]; jobs.append((x, 'real', None, None, None)); keys.append((cond, w, 'real', -1))
            for arm, Am, Wm in (('S_m', None, None), ('I_m', Ao, Wo), ('I_m', Ar, Wr)):
                lab = arm if arm == 'S_m' else ('I_m oracle' if Am is Ao else 'I_m refit')
                for b in range(B): jobs.append((x, arm, Am, Wm, [w, b, 7, 0])); keys.append((cond, w, lab, b))
    with Pool(nw) as p: zs = p.map(task, jobs, chunksize=1)
    res = {}
    for k_, z in zip(keys, zs): res.setdefault(k_[:3], []).append(z)
    print('\ncondition  arm          dz_raw mean over windows [min, max]   ratio to S_m')
    for cond in S:
        d = {lab: np.array([res[(cond, w, 'real')][0] - np.mean(res[(cond, w, lab)]) for w in range(neval)]) for lab in ('S_m', 'I_m oracle', 'I_m refit')}
        for lab, v in d.items(): print(f'{cond:10s} {lab:12s} {v.mean():+.4f} [{v.min():+.4f}, {v.max():+.4f}]   {v.mean() / d["S_m"].mean():+.2f}')


if __name__ == '__main__':
    a = sys.argv[1:]; main(int(a[0]), *(int(v) for v in a[1:3]))
