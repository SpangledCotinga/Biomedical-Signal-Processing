"""PPG beat detection and quality with the pyPPG toolbox (Lab 05) and phone motion.

pyPPG: Goda, Charlton & Behar (2024), Physiological Measurement 45(4),
doi:10.1088/1361-6579/ad33a2. Beat detector: improved algorithm of Aboy et al. (2005),
IEEE TBME 52(10):1662-1670, doi:10.1109/TBME.2005.855725. SQI: beat-template correlation as
implemented in pyPPG, i.e. synchronised averaging (L04) used as a quality score.
"""
import numpy as np
import pandas as pd

if not hasattr(np, "NaN"):          # pyPPG 1.0.x still calls np.NaN, removed in NumPy 2.0
    np.NaN = np.nan

from dotmap import DotMap            # noqa: E402
from pyPPG import PPG                # noqa: E402
import pyPPG.fiducials as FP         # noqa: E402
import pyPPG.ppg_sqi as SQI          # noqa: E402
import pyPPG.preproc as PP           # noqa: E402

from . import config as C            # noqa: E402
from .filters import butter_bandpass, butter_lowpass, nlms  # noqa: E402


def optical_signal(phone):
    """Camera PPG: more blood -> less light, so invert to make systolic peaks maxima."""
    return -phone[C.PPG_CHANNEL].to_numpy(dtype=float)


def detect_beats(signal, fs=C.PHONE_HZ):
    """Run pyPPG preprocessing (Chebyshev II 0.5-12 Hz + moving average), beat detection and SQI."""
    s = DotMap(v=signal, fs=fs, name="ppg", start=0, end=len(signal))
    s.filt_sig, s.filt_d1, s.filt_d2, s.filt_d3 = PP.Preprocessing(s, filtering=True)
    ppg = PPG(s)
    peaks, onsets = FP.FpCollection(ppg).get_peak_onset("PPGdet")
    peaks, onsets = np.asarray(peaks, int), np.asarray(onsets, int)
    sqi = SQI.get_ppgSQI(ppg.filt_sig, fs, peaks)          # one value per beat except the last
    sqi = np.r_[sqi, np.nan]
    rows = []
    for i, pk in enumerate(peaks):
        before = onsets[onsets < pk]
        if not len(before):
            continue
        on = before[-1]
        rows.append(dict(peak=pk, onset=on, time_s=pk / fs,
                         amplitude=ppg.filt_sig[pk] - ppg.filt_sig[on], sqi=sqi[i]))
    beats = pd.DataFrame(rows)
    beats["ibi_s"] = np.r_[np.nan, np.diff(beats.peak) / fs]
    return beats, ppg.filt_sig


def dc_level(signal, fs=C.PHONE_HZ):
    """Slow optical level (below 0.5 Hz): blood volume and contact pressure."""
    return butter_lowpass(signal, fs, 0.5, order=2)


def motion(phone, fs=C.PHONE_HZ):
    """Accelerometer magnitude of the 0.3-10 Hz component (movement, not gravity)."""
    acc = phone[["accX", "accY", "accZ"]].to_numpy(dtype=float)
    return np.linalg.norm(butter_bandpass(acc, fs, (0.3, 10.0), order=2, axis=0), axis=1)


def nlms_cleaned(signal, phone, order, mu, fs=C.PHONE_HZ):
    """Adaptive noise cancellation of the PPG with the accelerometer as reference (L04)."""
    d = butter_bandpass(signal, fs, (0.5, 8.0))
    acc = butter_bandpass(phone[["accX", "accY", "accZ"]].to_numpy(dtype=float), fs, (0.5, 8.0), axis=0)
    scale = d.std()
    return nlms(d / scale, acc / acc.std(axis=0), order=order, mu=mu) * scale


def window_beats(beats, start_s, stop_s, strict=False):
    """Beats with peaks in [start, stop).

    Default: good-SQI beats when there are at least MIN_BEATS of them, otherwise all beats
    (keeps every window). strict=True: good-SQI beats only; too few -> no beats (missing).
    """
    inside = beats[(beats.time_s >= start_s) & (beats.time_s < stop_s)]
    good = inside[inside.sqi >= C.SQI_GOOD]
    if len(good) >= C.MIN_BEATS:
        return good, len(good)
    return (inside.iloc[:0] if strict else inside), len(good)
