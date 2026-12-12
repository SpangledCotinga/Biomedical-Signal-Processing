"""EMG: preprocessing, activity detection (L05) and features (L06, L08).

References: BSP Lectures 04 (Butterworth, notch), 05 (local-energy envelope, hysteresis
thresholding), 06 (Welch periodogram, median frequency) and 08 (discrete wavelet transform).
SciPy (Virtanen et al., 2020) for filtering and Welch; PyWavelets (Lee et al., 2019, Journal of
Open Source Software 4(36):1237) for the DWT.
"""
import numpy as np
import pywt
from scipy.ndimage import percentile_filter
from scipy.signal import welch

from . import config as C
from .filters import butter_bandpass, local_energy_envelope, notch


def preprocess(raw):
    """20-450 Hz Butterworth band-pass and 50 Hz notch (L04)."""
    x = butter_bandpass(raw - raw.mean(), C.EMG_HZ, C.EMG_BAND_HZ, C.EMG_FILTER_ORDER)
    return notch(x, C.EMG_HZ, C.POWERLINE_HZ, C.NOTCH_Q)


def envelope(x):
    """Local-energy envelope in mV, sampled at ENVELOPE_HZ (L05)."""
    return local_energy_envelope(x, C.EMG_HZ, C.ENVELOPE_WINDOW_S, out_hz=C.ENVELOPE_HZ)


def _runs(mask):
    """Start/stop indices of consecutive True runs."""
    d = np.diff(np.r_[0, mask.astype(int), 0])
    return np.flatnonzero(d == 1), np.flatnonzero(d == -1)


def detect_activity(env, excluded=()):
    """Double-threshold (hysteresis) detector with an adaptive background (L05 decision rules).

    The background is the larger of the quiet-start level and a running 20th percentile,
    so slow changes in resting tone (e.g. B2) do not create false episodes.
    Returns a boolean activity mask at ENVELOPE_HZ and a dict of the thresholds.
    """
    fs = C.ENVELOPE_HZ
    q0, q1 = (int(t * fs) for t in C.QUIET_SEGMENT_S)
    quiet = np.median(env[q0:q1])
    local = percentile_filter(env, 20, size=int(C.LOCAL_BACKGROUND_S * fs), mode="nearest")
    background = np.maximum(quiet, local)
    on, off = C.ON_FACTOR * background, C.OFF_FACTOR * background

    active = np.zeros(len(env), bool)
    state = False
    for i, value in enumerate(env):           # hysteresis: on above `on`, off below `off`
        state = value > on[i] if not state else value > off[i]
        active[i] = state
    for start, stop in excluded:               # samples documented as unusable
        active[int(start * fs):int(stop * fs)] = False

    starts, stops = _runs(active)              # merge short gaps, drop short bursts
    for a, b in zip(stops[:-1], starts[1:]):
        if (b - a) / fs < C.MERGE_GAP_S:
            active[a:b] = True
    starts, stops = _runs(active)
    for a, b in zip(starts, stops):
        if (b - a) / fs < C.MIN_ACTIVE_S:
            active[a:b] = False
    return active, dict(quiet_mV=quiet, on=on, off=off)


def episodes(active):
    """List of (onset_s, offset_s) for each detected activity episode."""
    starts, stops = _runs(active)
    return [(a / C.ENVELOPE_HZ, b / C.ENVELOPE_HZ) for a, b in zip(starts, stops)]


def features(x, rest_rms):
    """Four EMG features for one analysis window of filtered EMG.

    log_rms_ratio      amplitude relative to the local pre-block rest (L05 envelope level)
    envelope_cv        variation of the local-energy envelope: dynamic vs static work (L05)
    median_freq_hz     median frequency of the Welch periodogram (L06)
    dwt_low_high       log energy ratio of DWT details D4+D5 (31-125 Hz) to D2+D3 (125-500 Hz) (L08)
    """
    rms = np.sqrt(np.mean(x ** 2))
    env = local_energy_envelope(x, C.EMG_HZ, C.ENVELOPE_WINDOW_S, out_hz=C.ENVELOPE_HZ)
    env = env[5:-5]                                       # drop convolution edges
    f, p = welch(x, fs=C.EMG_HZ, nperseg=C.WELCH_SEGMENT)
    cum = np.cumsum(p)
    mdf = f[np.searchsorted(cum, cum[-1] / 2)]
    coeffs = pywt.wavedec(x, C.DWT_WAVELET, level=C.DWT_LEVEL)
    # coeffs = [A5, D5, D4, D3, D2, D1]
    energy = {name: np.sum(c ** 2) for name, c in zip(["A5", "D5", "D4", "D3", "D2", "D1"], coeffs)}
    low = energy["D5"] + energy["D4"]
    high = energy["D3"] + energy["D2"]
    return dict(emg_log_rms_ratio=np.log(rms / rest_rms),
                emg_envelope_cv=env.std() / env.mean(),
                emg_median_freq_hz=mdf,
                emg_dwt_low_high=np.log(low / high))
