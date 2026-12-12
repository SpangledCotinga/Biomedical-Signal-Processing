"""Window features. EMG and PPG are expressed relative to the rest just before the block.

Why the local baseline: every run used the same task order, so anything that drifts
during a recording (finger temperature, phone contact pressure, electrode settling) also
changes with the task label. Comparing each window with the rest seconds before the
same block removes slow drift and keeps the response to the task.

References: features follow BSP Lectures 05, 06, 08 (EMG) and Lab 05 / pyPPG (PPG).
"""
import numpy as np

from . import config as C
from . import emg as E
from . import ppg as P

EMG_FEATURES = ["emg_log_rms_ratio", "emg_envelope_cv", "emg_median_freq_hz", "emg_dwt_low_high"]
PPG_FEATURES = ["ppg_log_amp_ratio", "ppg_rate_change_bpm", "ppg_log_dc_ratio"]
# Same features computed from good-quality beats only (missing when < MIN_BEATS good beats)
PPG_STRICT_FEATURES = ["ppg_strict_log_amp_ratio", "ppg_strict_rate_change_bpm", "ppg_log_dc_ratio"]
ACC_FEATURES = ["acc_mean_x", "acc_mean_y", "acc_mean_z", "acc_motion"]


def _seg(x, fs, start_s, stop_s):
    a, b = int(round(start_s * fs)), int(round(stop_s * fs))
    if a < 0 or b > len(x) or b <= a:
        raise ValueError(f"segment {start_s:.1f}-{stop_s:.1f} s outside the recording")
    return x[a:b]


def ppg_summary(beats, start_s, stop_s, strict=False):
    chosen, n_good = P.window_beats(beats, start_s, stop_s, strict)
    ibi = chosen.ibi_s[(chosen.ibi_s > 0.33) & (chosen.ibi_s < 2.0)]   # 30-180 bpm
    return dict(amp=chosen.amplitude.median() if len(chosen) else np.nan,
                rate=60 / ibi.median() if len(ibi) else np.nan,
                n_beats=len(chosen), n_good=n_good,
                sqi=chosen.sqi.median() if len(chosen) else np.nan)


def window_features(rec, window, rest):
    """rec: dict with emg (filtered), beats, dc, motion, acc, lag_s. Times are on the EMG clock."""
    lag = rec["lag_s"]
    x = _seg(rec["emg"], C.EMG_HZ, window[0], window[1])
    rest_rms = np.sqrt(np.mean(_seg(rec["emg"], C.EMG_HZ, rest[0], rest[1]) ** 2))
    out = E.features(x, rest_rms)

    w = ppg_summary(rec["beats"], window[0] + lag, window[1] + lag)
    r = ppg_summary(rec["beats"], rest[0] + lag, rest[1] + lag)
    dc_w = _seg(rec["dc"], C.PHONE_HZ, window[0] + lag, window[1] + lag).mean()
    dc_r = _seg(rec["dc"], C.PHONE_HZ, rest[0] + lag, rest[1] + lag).mean()
    ws = ppg_summary(rec["beats"], window[0] + lag, window[1] + lag, strict=True)
    rs = ppg_summary(rec["beats"], rest[0] + lag, rest[1] + lag, strict=True)

    def log_ratio(a, b):
        return np.log(a / b) if a > 0 and b > 0 else np.nan     # NaN-safe: NaN > 0 is False

    out.update(ppg_log_amp_ratio=log_ratio(w["amp"], r["amp"]),
               ppg_rate_change_bpm=w["rate"] - r["rate"],
               ppg_strict_log_amp_ratio=log_ratio(ws["amp"], rs["amp"]),
               ppg_strict_rate_change_bpm=ws["rate"] - rs["rate"],
               ppg_log_dc_ratio=np.log(dc_w / dc_r),
               ppg_beats=w["n_beats"], ppg_good_beats=w["n_good"], ppg_sqi=w["sqi"],
               ppg_rest_sqi=r["sqi"])

    acc = _seg(rec["acc"], C.PHONE_HZ, window[0] + lag, window[1] + lag)
    out.update(acc_mean_x=acc[:, 0].mean(), acc_mean_y=acc[:, 1].mean(), acc_mean_z=acc[:, 2].mean(),
               acc_motion=_seg(rec["motion"], C.PHONE_HZ, window[0] + lag, window[1] + lag).mean())
    return out
