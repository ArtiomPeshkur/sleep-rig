"""Endpoint-corrected Hilbert transform (Schreglmann et al. 2021, Nat Commun 12:363)."""
import numpy as np
from scipy import signal


class ECHT:
    """Phase at the last sample of a window. 0 = positive peak, +-pi = trough, -pi/2 = rising."""

    def __init__(self, fs: float, n_win: int = 100, band=(0.5, 2.0), order: int = 2):
        self.n = int(n_win)
        f = np.fft.fftfreq(self.n, 1 / fs)
        b, a = signal.butter(order, band, btype="band", fs=fs)
        _, h = signal.freqz(b, a, worN=np.abs(f), fs=fs)
        mask = np.zeros(self.n)
        mask[0] = 1
        mask[1:(self.n + 1) // 2] = 2
        if self.n % 2 == 0:
            mask[self.n // 2] = 1
        self.filt = mask * h

    def phase(self, window: np.ndarray) -> np.ndarray:
        """window: (..., n_win) raw samples ending now -> phase (rad) at the last sample."""
        w = np.asarray(window, float)
        w = w - w.mean(axis=-1, keepdims=True)
        y = np.fft.ifft(np.fft.fft(w, axis=-1) * self.filt, axis=-1)
        return np.angle(y[..., -1])
