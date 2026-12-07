"""Causal slow-wave phase estimators. Phase convention: analytic-signal angle,
0 = positive peak (up-state), +-pi = trough, -pi/2 = rising zero crossing."""
import numpy as np
from numba import njit
from scipy import signal

BAND = (0.5, 2.0)


def truth_phase(x, fs):
    """Offline ground truth: zero-phase 0.5-2 Hz Butterworth + Hilbert on the whole night."""
    sos = signal.butter(2, BAND, btype="band", fs=fs, output="sos")
    return np.angle(signal.hilbert(signal.sosfiltfilt(sos, x)))


def causal_bp(x, fs, order=2):
    sos = signal.butter(order, BAND, btype="band", fs=fs, output="sos")
    return signal.sosfilt(sos, x)


@njit(cache=True)
def pll(xbp, fs, f0=1.0, fn=0.3, zeta=0.707, tau_env=2.0):
    """Second-order PLL on a causally band-passed, envelope-normalised signal."""
    n = xbp.size
    dt = 1.0 / fs
    kd = 0.5
    wn = 2 * np.pi * fn
    kp = 2 * zeta * wn / kd
    ki = wn * wn / kd
    a = dt / tau_env
    env = 20.0
    th = 0.0
    integ = 0.0
    w0 = 2 * np.pi * f0
    wmin, wmax = 2 * np.pi * 0.4, 2 * np.pi * 2.5
    out = np.empty(n)
    for i in range(n):
        env += a * (abs(xbp[i]) - env)
        xn = xbp[i] / (env * 1.5708 + 1e-6)  # mean|A cos| = 2A/pi
        if xn > 2.0:
            xn = 2.0
        elif xn < -2.0:
            xn = -2.0
        e = -xn * np.sin(th)
        integ += ki * e * dt
        w = w0 + integ
        if w < wmin:
            w = wmin; integ = wmin - w0
        elif w > wmax:
            w = wmax; integ = wmax - w0
        th += (w + kp * e) * dt
        th = (th + np.pi) % (2 * np.pi) - np.pi
        out[i] = th
    return out


class ECHT:
    """Endpoint-corrected Hilbert transform (Schreglmann et al. 2021) on a sliding window."""

    def __init__(self, fs, n_win=100, order=2, band=BAND):
        self.n = n_win
        f = np.fft.fftfreq(n_win, 1 / fs)
        b, a = signal.butter(order, band, btype="band", fs=fs)
        _, h = signal.freqz(b, a, worN=np.abs(f), fs=fs)
        mask = np.zeros(n_win)
        mask[0] = 1
        mask[1:(n_win + 1) // 2] = 2
        if n_win % 2 == 0:
            mask[n_win // 2] = 1
        self.filt = mask * h

    def phase_windows(self, W):
        """W: (k, n_win) windows ending at the current sample -> phase at the last sample."""
        W = W - W.mean(axis=1, keepdims=True)
        y = np.fft.ifft(np.fft.fft(W, axis=1) * self.filt, axis=1)
        return np.angle(y[:, -1])


def ar_next_peak(win, fs, order=20, edge=0.25, horizon=1.5):
    """Zrenner-style: zero-phase filter the past window, drop the edge, AR-forecast forward,
    return seconds from 'now' (window end) to the first forecast peak (>0), or nan."""
    sos = signal.butter(2, BAND, btype="band", fs=fs, output="sos")
    y = signal.sosfiltfilt(sos, win - win.mean())
    ne = int(edge * fs)
    y = y[: y.size - ne]
    # least-squares AR fit on decimated signal (25 Hz) for stability
    dec = 4
    yd = y[::-1][::dec][::-1]
    p = min(order, yd.size // 3)
    X = np.column_stack([yd[p - k - 1: yd.size - k - 1] for k in range(p)])
    coef, *_ = np.linalg.lstsq(X, yd[p:], rcond=None)
    nf = int((edge + horizon) * fs / dec) + 1
    buf = list(yd[-p:])
    fc = np.empty(nf)
    for i in range(nf):
        v = float(np.dot(coef, buf[::-1][:p]))
        fc[i] = v
        buf.append(v); buf.pop(0)
    # time axis of forecast samples relative to 'now'
    t = (np.arange(1, nf + 1) * dec - ne) / fs
    full = np.concatenate([yd[-3:], fc])
    for i in range(1, nf - 1):
        j = i + 3
        if full[j] > full[j - 1] and full[j] >= full[j + 1] and full[j] > 0 and t[i] > 0:
            return t[i]
    return np.nan
