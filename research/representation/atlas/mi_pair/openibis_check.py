"""Check openibis.py against the paper's MATLAB listing (Connor 2022, Table 1) run under Octave.

make:    python openibis_check.py make <dir>     fetches the listing from NCBI (PMC9481655, efetch XML; not stored in the repo),
                                                 writes test signals and an Octave driver with shims for butter, trimmean, nanmean, mean([])
run:     cd <dir> && octave --no-gui -q driver.m  (Gadi: module load octave/7.3.0)
compare: python openibis_check.py compare <dir>  Python port on the same signals, max |difference| and branch coverage

The shims are not independent of the port: butter returns scipy's coefficients (checked here against the analytic bilinear design),
trimmean and nanmean follow MATLAB's documented behaviour as read for the port, and mean of an empty array is NaN as in MATLAB
(Octave 7 returns an empty array). Everything else runs as core Octave.
"""
import sys, re, html, json, urllib.request
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import openibis as oi

URL = 'https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?db=pmc&id=9481655&retmode=xml'


def listing():
    t = urllib.request.urlopen(URL, timeout=60).read().decode('utf8')
    i = t.rfind('<table-wrap', 0, t.find('function depthOfAnesthesia')); s = t[i:t.find('</table-wrap>', i)]
    s = re.sub(r'<break\s*/>', '\n', s); s = re.sub(r'</(tr|p)>', '\n', s); s = html.unescape(re.sub(r'<[^>]+>', '', s))
    s = s.replace('−', '-').replace('∥', '||').replace('…', '...')
    lines = [l.rstrip() for l in s.split('\n') if l.strip()]
    code = lines[next(k for k, l in enumerate(lines) if l.startswith('function depthOfAnesthesia')):]
    assert '43.1' in ''.join(code) and len(code) >= 60, 'listing not found or changed'
    out = []
    for l in code:                                                          # Octave scripts need explicit function ends
        if l.startswith('function') and out: out.append('end')
        out.append(re.sub(r'\s+%.*$', '', l) if not l.lstrip().startswith('%') else '')
    return '\n'.join(out + ['end']) + '\n'


def signals():
    """Test inputs at 128 Hz (µV) chosen to hit every branch: spectral slopes either side of component 2 = -30,
    suppressed stretches (BSR > 10%), inserted sawtooth K-complexes, and both orders of general vs sedation score."""
    rng, n, out = np.random.default_rng(7), 128 * 150, {}
    f = np.fft.rfftfreq(n, 1 / 128)
    for k, slope in enumerate([0, .5, 1, 1.5, 2, 2.5]):
        z = np.fft.irfft(np.fft.rfft(rng.standard_normal(n)) / np.maximum(f, .5) ** (slope / 2), n); z *= 40 / z.std()
        out[f'slope{slope}'] = z
        if k in (1, 4):
            s = z.copy(); s[128 * 50:128 * 110] *= .02; out[f'supp{slope}'] = s          # ~1 µV for 60 s
        if k in (2, 4):
            s = z.copy(); t = np.arange(128 * 2)
            for c in range(10 * 128, n - 3 * 128, 7 * 128): s[c:c + len(t)] += 150 * (t / len(t)) ** 3 * (t < len(t) - 8)   # slow rise, sharp fall
            out[f'saw{slope}'] = s
    from scipy.signal import butter, sosfiltfilt
    for fc in (20, 30, 38):                                                 # weak 40-47 Hz: component 2 below -30
        out[f'lp{fc}'] = sosfiltfilt(butter(8, fc, fs=128, output='sos'), out['slope1']) + .01 * rng.standard_normal(n)
    g = np.sin(2 * np.pi * 43 * np.arange(n) / 128) * 25; out['gamma'] = out['slope1.5'] + g
    out['mix'] = np.concatenate([out['slope2.5'][:n // 3], out['slope0.5'][:n // 3], out['slope1.5'][:n - 2 * (n // 3)]])
    return out


def make(d):
    d = Path(d); d.mkdir(parents=True, exist_ok=True)
    from scipy.signal import butter
    B, A = butter(2, .65 / 64, 'high')
    K = np.tan(np.pi * .65 / 128)                                           # analytic 2nd-order Butterworth high-pass, bilinear with prewarp
    a0 = 1 + np.sqrt(2) * K + K * K
    assert np.allclose(B, np.array([1, -2, 1]) / a0) and np.allclose(A, [1, 2 * (K * K - 1) / a0, (1 - np.sqrt(2) * K + K * K) / a0])
    sig = signals(); json.dump(list(sig), open(d / 'names.json', 'w'))
    for k, v in sig.items(): np.savetxt(d / f'{k}.txt', v, fmt='%.10f')
    shims = f"""function [B,A] = butter(n, wn, kind), B = [{', '.join(f'{x:.17g}' for x in B)}]; A = [{', '.join(f'{x:.17g}' for x in A)}]; end
function y = mean(x, varargin), if isempty(x), y = NaN; else y = builtin('mean', x, varargin{{:}}); end, end
function y = nanmean(x, dim), m = ~isnan(x); x(~m) = 0; y = sum(x, dim) ./ sum(m, dim); end
function y = trimmean(x, p), x = sort(x(~isnan(x))); k = round(numel(x) * p / 200); if numel(x) - 2*k > 0, y = mean(x(k+1:end-k)); else y = NaN; end, end
"""
    names = '{' + ','.join(f"'{k}'" for k in sig) + '}'
    driver = f"""1;
{shims}
{listing()}
names = {names};
for i = 1:numel(names)
  x = load([names{{i}} '.txt']); y = openibis(x(:)); dlmwrite([names{{i}} '.out'], y(:), 'precision', '%.12g');
end
disp('ALLDONE')
"""
    (d / 'driver.m').write_text(driver); print('wrote', d)


def compare(d):
    d = Path(d); worst, cov = 0, dict(c2_ge_m30=0, c2_lt_m30=0, gen_lt_sed=0, bsr_gt10=0, saw=0, n=0)
    for k in json.load(open(d / 'names.json')):
        x = np.loadtxt(d / f'{k}.txt'); ym = np.loadtxt(d / f'{k}.out'); yp = oi.openibis(x)
        dm = np.nanmax(np.abs(ym - yp)); worst = max(worst, dm)
        N = int((len(x) - 128) // 64) - 10; bm, P, saw = oi.epochs(x, N)
        C = np.array([oi.components(P[max(0, n - 59):n + 1]) for n in range(N)]); b = np.array([100 * bm[max(0, n - 125):n + 1].mean() for n in range(N)])
        sed = oi.scurve(C[:, 0], 104.4, 49.4, -13.9, 5.29); gen = oi.piecewise(C[:, 1], [-60.89, -30], [-40, 43.1]) + oi.scurve(C[:, 1], 61.3, 72.6, -24.0, 3.55) * (C[:, 1] >= -30)
        cov['c2_ge_m30'] += int(np.sum(C[:, 1] >= -30)); cov['c2_lt_m30'] += int(np.sum(C[:, 1] < -30)); cov['gen_lt_sed'] += int(np.sum(gen < sed))
        cov['bsr_gt10'] += int(np.sum(b > 10)); cov['saw'] += int(saw.sum()); cov['n'] += N
        print(f'{k:10s} n={N} max|octave - python| = {dm:.2e}  BIS range {np.nanmin(yp):.1f}-{np.nanmax(yp):.1f}')
    print('coverage (epochs):', cov); print('WORST', f'{worst:.2e}')


if __name__ == '__main__':
    {'make': make, 'compare': compare}[sys.argv[1]](sys.argv[2])
