"""Exercise (artiom): write a one-oscillator Kalman phase tracker from scratch.

Fill in the three TODOs, then run:   python -m pytest -q learn
Done = both tests pass WITHOUT looking at slowphase/kalman.py. Read learn/kalman.md first.
"""
import numpy as np


def rotation(f_hz, fs, a=1.0):
    """2x2 matrix that rotates a point by one sample of an f_hz oscillation and scales it by a."""
    # TODO 1: w = 2*pi*f/fs ; return a * [[cos w, -sin w], [sin w, cos w]]
    raise NotImplementedError


def track(y, fs, f_hz=1.0, a=0.995, q=0.02, r=0.3):
    """Kalman-filter a 1-D signal y (already scaled to ~unit amplitude).
    Returns the estimated phase (rad) at every sample, 0 = peak."""
    F = rotation(f_hz, fs, a)
    Q = q * np.eye(2)
    H = np.array([1.0, 0.0])
    x = np.zeros(2)
    P = np.eye(2)
    out = np.empty(len(y))
    for t, yt in enumerate(y):
        # TODO 2: predict  -> x = F x ;  P = F P F^T + Q
        # TODO 3: update   -> innovation = yt - H x ; S = H P H^T + r ; K = P H^T / S
        #                     x = x + K * innovation ; P = P - outer(K, H P)
        out[t] = np.arctan2(x[1], x[0])
    return out


def phase_ahead(x_phase, f_hz, seconds):
    """Phase `seconds` in the future if the oscillator keeps rotating at f_hz."""
    return (x_phase + 2 * np.pi * f_hz * seconds + np.pi) % (2 * np.pi) - np.pi
