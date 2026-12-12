"""Offset between the BIOPAC and phone clocks (no shared trigger was recorded).

Same idea as the group's earlier model-refinement step: cross-correlate the EMG activity
envelope with the accelerometer movement envelope at 10 Hz and take the lag with the
highest correlation between -5 and +5 s. Labels are not used. clock_check() verifies the
result against the wall-clock start times stored by both devices.

References: SciPy (Virtanen et al., 2020, Nature Methods 17:261-272) for smoothing filters;
NumPy (Harris et al., 2020, Nature 585:357-362).
"""
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d, uniform_filter1d

from .filters import local_energy_envelope
from . import config as C


def estimate_lag(emg_filtered, phone):
    emg_env = local_energy_envelope(emg_filtered, C.EMG_HZ, 0.1, out_hz=10)
    emg_act = gaussian_filter1d(np.log1p(emg_env / np.median(emg_env)), 2.5)
    acc = phone[["accX", "accY", "accZ"]].to_numpy(dtype=float)
    frames = len(acc) // 10
    acc10 = acc[:frames * 10].reshape(frames, 10, 3).mean(axis=1)
    mean = uniform_filter1d(acc10, 11, axis=0)
    var = uniform_filter1d(acc10 ** 2, 11, axis=0) - mean ** 2
    phone_act = gaussian_filter1d(np.log1p(10 * np.sqrt(np.maximum(var.sum(axis=1), 0))), 2.5)
    lags = np.arange(-50, 51)
    idx = np.arange(100, min(len(emg_act), len(phone_act)) - 60)
    early, late = np.array_split(idx, 2)

    def curve(ix):
        return np.array([np.corrcoef(emg_act[ix], phone_act[ix + lag])[0, 1] for lag in lags])

    full = curve(idx)
    best = int(full.argmax())
    return dict(lag_s=lags[best] / 10, lag_early_s=lags[curve(early).argmax()] / 10,
                lag_late_s=lags[curve(late).argmax()] / 10, r_at_zero=full[50], r_at_lag=full[best])


def clock_check(recs, folder):
    """Independent check of the estimated lags with the device clocks.

    The BIOPAC file stores the computer's start time and the phone export stores its own clock
    time. The two clocks were not synchronised, but their offset should be the same in every
    recording. If the signal-based lag is right, (BIOPAC start - phone start) - lag is constant.
    """
    from .loading import biopac_start_time, phone_start_time
    rows = []
    for name, rec in recs.items():
        bio = biopac_start_time(folder, name)
        phone = phone_start_time(rec["phone"])
        diff = (bio - phone).total_seconds()
        rows.append(dict(recording=name, biopac_start=bio.strftime("%H:%M:%S.%f")[:-3],
                         phone_start=phone.strftime("%H:%M:%S.%f")[:-3], start_difference_s=diff,
                         signal_lag_s=rec["lag_s"], implied_clock_offset_s=diff - rec["lag_s"]))
    table = pd.DataFrame(rows)
    table["deviation_from_median_s"] = table.implied_clock_offset_s - table.implied_clock_offset_s.median()
    return table
