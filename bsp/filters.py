"""Filters and envelope detectors from the course.

Lecture 04 (noise filtering): Butterworth band-pass, IIR notch, adaptive (NLMS) filtering.
Lecture 05 (event detection): local-energy envelope with a Hanning window, Hilbert envelope.
"""
import numpy as np
from scipy.signal import butter, hilbert, iirnotch, sosfiltfilt, filtfilt, tf2sos


def butter_bandpass(x, fs, band, order=4, axis=0):
    """Zero-phase Butterworth band-pass (forward-backward, so no phase delay)."""
    sos = butter(order, band, btype="bandpass", fs=fs, output="sos")
    return sosfiltfilt(sos, x, axis=axis)


def butter_lowpass(x, fs, cutoff, order=4, axis=0):
    sos = butter(order, cutoff, btype="lowpass", fs=fs, output="sos")
    return sosfiltfilt(sos, x, axis=axis)


def notch(x, fs, f0, q):
    """Second-order IIR notch at the power-line frequency."""
    b, a = iirnotch(f0, q, fs=fs)
    return filtfilt(b, a, x)


def local_energy_envelope(x, fs, window_s, out_hz=None):
    """Local-energy envelope: sqrt of the Hanning-weighted moving average of x^2 (L05)."""
    n = max(3, int(round(window_s * fs)))
    w = np.hanning(n)
    w /= w.sum()
    env = np.sqrt(np.maximum(np.convolve(x ** 2, w, mode="same"), 0))
    if out_hz:
        step = int(round(fs / out_hz))
        env = env[step // 2::step]
    return env


def hilbert_envelope(x, fs, smooth_s=0.25, out_hz=None):
    """Complex square-law (Hilbert) envelope, smoothed with the same Hanning window (L05)."""
    env = np.abs(hilbert(x))
    n = max(3, int(round(smooth_s * fs)))
    w = np.hanning(n)
    w /= w.sum()
    env = np.convolve(env, w, mode="same")
    if out_hz:
        step = int(round(fs / out_hz))
        env = env[step // 2::step]
    return env


def nlms(desired, reference, order=10, mu=0.01, eps=1e-6):
    """Normalised LMS adaptive noise canceller (L04, adaptive filtering).

    desired: signal + noise (PPG); reference: channels correlated with the noise only
    (accelerometer axes). Returns the error signal = cleaned estimate.
    """
    reference = np.atleast_2d(reference.T).T
    n, k = reference.shape
    w = np.zeros(order * k)
    buf = np.zeros((order, k))
    out = np.empty(n)
    for i in range(n):
        buf[1:] = buf[:-1]
        buf[0] = reference[i]
        u = buf.ravel()
        e = desired[i] - w @ u
        w += mu * e * u / (eps + u @ u)
        out[i] = e
    return out
