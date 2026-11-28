"""Python port of openibis (Connor 2022, Anesth Analg 135:855-64, Table 1), an open approximation of the BIS A-2000 depth-of-anaesthesia algorithm.

Input: one channel at 128 Hz, in µV (only the ±5 µV suppression test and the sawtooth detector's variance > 10 gate depend on scale).
`openibis(eeg)` follows the paper's listing line by line (one score per 0.5-s epoch, 30-s trailing averages, 63-s trailing BSR).
`epochs` + `components` + `mixer` expose the same steps for scoring over a chosen set of epochs (bis.py).
Checked against the paper's MATLAB listing under Octave by `openibis_check.py`; not validated against a monitor.

MATLAB conventions kept: 1-based epoch n, segment(from) = eeg[from*nStride : from*nStride + number*nStride] (0-based),
prctile = Hazen rule, trimmean(x, 50) drops round(n/4) from each end after removing NaN, movmean/movvar shrink at the edges,
std/movvar with weight 1 are population moments, `filter` is causal.
"""
import warnings
import numpy as np
from scipy.signal import butter, lfilter

FS, STRIDE = 128, 0.5
NS = int(FS * STRIDE)                                                    # samples per stride (64)
SUPP = (np.interp(np.arange(0, 64, .5), [0, 3, 6], [0, .25, 1])) ** 2    # suppressionFilter, 128 bins of 0.5 Hz
B_HP, A_HP = butter(2, 0.65 / (FS / 2), 'high')


def band(lo, hi):
    """bandRange(lo, hi, 0.5), as 0-based bin indices."""
    return np.arange(int(round(lo / .5)), int(round(hi / .5)) + 1)


def baseline(x):
    v = np.column_stack([np.arange(1, len(x) + 1), np.ones(len(x))])
    return v @ np.linalg.lstsq(v, x, rcond=None)[0]


def psd(x):
    w = np.blackman(len(x)); f = np.fft.fft(w * (x - baseline(x)))
    return 2 * np.abs(f[:len(x) // 2]) ** 2 / (len(x) * np.sum(w ** 2))


def movvar_fwd(x, k):
    """movvar(x, [0 k-1], 1): population variance over x[i:i+k], shrinking at the end."""
    c1, c2 = np.concatenate([[0], np.cumsum(x)]), np.concatenate([[0], np.cumsum(x * x)])
    i = np.arange(len(x)); j = np.minimum(i + k, len(x)); n = j - i
    m = (c1[j] - c1[i]) / n
    return np.maximum((c2[j] - c2[i]) / n - m * m, 0)


SAW = np.concatenate([np.zeros(NS - 5), np.arange(1, 6)]).astype(float); SAW = (SAW - SAW.mean()) / SAW.std()


def sawtooth(x):
    r = np.arange(len(x) - len(SAW)); v = movvar_fwd(x, len(SAW))[r]
    m1 = (np.convolve(x, SAW[::-1], 'valid') / len(SAW)) ** 2; m2 = (np.convolve(x, SAW, 'valid') / len(SAW)) ** 2
    with np.errstate(invalid='ignore', divide='ignore'):
        q = np.concatenate([(v > 10) * m1[r] / v, (v > 10) * m2[r] / v])
    return bool(np.nanmax(q) > .63) if np.isfinite(q).any() else False


def seg(x, start, number):
    a = int(round(start * NS)); return x[a:a + number * NS]


def epochs(eeg, n_max=None):
    """Per epoch n = 1..N: BSRmap, PSD (NaN where suppressed or n < 4) and sawtooth flag. N defaults to the largest n whose segments fit."""
    eeg = np.asarray(eeg, float)
    N = int((len(eeg) - 8.5 * NS) // NS) if n_max is None else n_max
    bsr = np.array([np.all(np.abs((x := seg(eeg, n + 6.5, 2)) - baseline(x)) <= 5) for n in range(1, N + 1)], float)
    hp = lfilter(B_HP, A_HP, eeg)
    P, saw = np.full((N, 4 * NS // 2), np.nan), np.zeros(N, bool)
    for n in range(1, N + 1):
        if not (n < 4 or bsr[n - 4:n].any()):                           # isNotBurstSuppressed(BSRmap, n, 4)
            P[n - 1] = psd(seg(hp, n + 4, 4))
            if sawtooth(seg(eeg, n + 4, 4)):
                P[n - 1] *= SUPP; saw[n - 1] = True
    return bsr, P, saw


def prctmean(x, lo, hi):
    v = np.nanpercentile(x, [lo, hi], method='hazen'); return np.mean(x[(x >= v[0]) & (x <= v[1])])


def trimmean50(x):
    x = np.sort(x[~np.isnan(x)]); k = int(np.floor(len(x) * .25 + .5))  # MATLAB round(n*50/200), half away from zero
    return np.mean(x[k:len(x) - k]) if len(x) - 2 * k > 0 else np.nan


def mbp(P, lo, hi):
    v = P[:, band(lo, hi)]; v = v[~np.isnan(v)]
    with np.errstate(divide='ignore'):
        return np.mean(10 * np.log10(v)) if v.size else np.nan


def components(P):
    """The three log-power-ratio components from the PSD rows of the averaging window (rows may be NaN)."""
    with np.errstate(divide='ignore', invalid='ignore'), warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        vh = np.sqrt(np.mean(P[:, band(39.5, 46.5)] * P[:, band(40, 47)], axis=1))
        wh = np.sqrt(np.mean(P[:, band(.5, 46.5)] * P[:, band(1, 47)], axis=1))
        mid = 10 * np.log10(P[:, band(11, 20)]); mid = np.nanmean(mid, axis=0)
        mid = prctmean(mid, 50, 100) if np.isfinite(mid).any() else np.nan
        return np.array([mbp(P, 30, 47) - mid, trimmean50(10 * np.log10(vh / wh)), mbp(P, .5, 4) - mid])


def piecewise(x, xp, yp):
    """interp1 after bound(); MATLAB's min/max ignore NaN, so bound(NaN) = lower bound."""
    return np.interp(np.fmin(np.fmax(x, xp[0]), xp[-1]), xp, yp)


def scurve(x, e0, emax, x50, xw):
    return e0 - emax / (1 + np.exp((x - x50) / xw))


def mixer(c, bsr, raw=False):
    """c: (n, 3) components, bsr: (n,) BSR in %. raw=True also returns the mixer input x before the final compression."""
    c = np.atleast_2d(c); bsr = np.atleast_1d(np.asarray(bsr, float))
    sed = scurve(c[:, 0], 104.4, 49.4, -13.9, 5.29)
    gen = piecewise(c[:, 1], [-60.89, -30], [-40, 43.1]) + scurve(c[:, 1], 61.3, 72.6, -24.0, 3.55) * (c[:, 1] >= -30)
    bsrs = piecewise(bsr, [0, 100], [50, 0])
    gw = piecewise(c[:, 2], [0, 5], [.5, 1]) * (gen < sed)
    bw = piecewise(bsr, [10, 50], [0, 1])
    x = sed * (1 - gw) + gen * gw
    y = piecewise(x, [-40, 10, 97, 110], [0, 10, 97, 100]) * (1 - bw) + bsrs * bw
    return (y, x) if raw else y


def openibis(eeg):
    """The paper's openibis: one depth-of-anaesthesia score per epoch n = 1..N, N = floor((len - Fs)/nStride) - 10."""
    N = int((len(eeg) - FS) // NS) - 10
    bsrmap, P, _ = epochs(eeg, N)
    bsr = np.array([100 * bsrmap[max(0, n - int(63 / STRIDE) + 1):n + 1].mean() for n in range(N)])
    C = np.array([components(P[max(0, n - int(30 / STRIDE) + 1):n + 1]) for n in range(N)])
    return mixer(C, bsr)
