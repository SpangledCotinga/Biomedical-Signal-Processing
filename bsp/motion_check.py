"""Check: does adaptive noise cancellation (NLMS, L04) with the accelerometer as the noise
reference improve PPG beat quality? Beat SQI is compared before and after cleaning in
rest windows, static holds and moving-task windows. Settings are fixed in config.

References: BSP Lecture 04 (adaptive filtering); pyPPG for beat detection and SQI.
"""
import numpy as np
import pandas as pd

from . import config as C
from . import ppg as P


def _median_sqi(beats, intervals, lag):
    keep = np.zeros(len(beats), bool)
    for a, b in intervals:
        keep |= (beats.time_s >= a + lag).to_numpy() & (beats.time_s < b + lag).to_numpy()
    return beats.sqi[keep].median()


def run(recs, trials):
    rows = []
    for name, rec in recs.items():
        tr = trials[trials.recording == name]
        groups = {"rest": list(zip(rec["rests"].rest_start_s, rec["rests"].rest_stop_s)),
                  "static hold": list(zip(tr[tr.task == "HD"].window_start_s, tr[tr.task == "HD"].window_stop_s)),
                  "moving tasks": list(zip(tr[tr.task != "HD"].window_start_s, tr[tr.task != "HD"].window_stop_s))}
        original = rec["beats"]
        for order, mu in C.NLMS_SETTINGS:
            cleaned, _ = P.detect_beats(P.nlms_cleaned(rec["optical"], rec["phone"], order, mu))
            for g, iv in groups.items():
                rows.append(dict(recording=name, taps=order, step=mu, period=g,
                                 sqi_original=_median_sqi(original, iv, rec["lag_s"]),
                                 sqi_nlms=_median_sqi(cleaned, iv, rec["lag_s"])))
    out = pd.DataFrame(rows)
    out["change"] = out.sqi_nlms - out.sqi_original
    return out
