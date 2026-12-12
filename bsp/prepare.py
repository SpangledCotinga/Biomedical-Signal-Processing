"""Step 1: preprocess every recording, detect activity, align clocks, annotate, extract features.

Combines loading.py, emg.py, ppg.py, alignment.py, annotation.py and features.py; see those
modules for the methods and references.
"""
import numpy as np
import pandas as pd

from . import config as C
from . import emg as E
from . import ppg as P
from .alignment import estimate_lag
from .annotation import block_rest_windows, load_reference, locate_trials, null_windows
from .features import window_features
from .loading import load_emg, load_phone


def process_recording(folder, recording, reference, excluded):
    raw = load_emg(folder, recording)
    x = E.preprocess(raw)
    env = E.envelope(x)
    exc = excluded[excluded.recording == recording]
    active, thresholds = E.detect_activity(env, [(e.start_s, e.end_s) for e in exc.itertuples()])
    phone = load_phone(folder, recording)
    optical = P.optical_signal(phone)
    beats, ppg_filtered = P.detect_beats(optical)
    lag = estimate_lag(x, phone)
    rec = dict(recording=recording, emg=x, env=env, active=active, thresholds=thresholds,
               phone=phone, optical=optical, ppg_filtered=ppg_filtered, beats=beats,
               dc=P.dc_level(phone[C.PPG_CHANNEL].to_numpy(dtype=float)),
               motion=P.motion(phone), acc=phone[["accX", "accY", "accZ"]].to_numpy(dtype=float),
               lag_s=lag["lag_s"], lag=lag, excluded=exc)
    ref = reference[reference.recording == recording]
    rec["trials"] = locate_trials(recording, active, ref, exc)
    rec["rests"] = block_rest_windows(rec["trials"], active, exc)
    rec["nulls"] = null_windows(rec["trials"], active, exc, len(x) / C.EMG_HZ)
    return rec


def summary_row(rec):
    b = rec["beats"]
    first = b[b.time_s < C.QUIET_SEGMENT_S[1] + rec["lag_s"]]
    ibi = b.ibi_s[(b.ibi_s > 0.33) & (b.ibi_s < 2.0)]
    return dict(recording=rec["recording"], emg_s=len(rec["emg"]) / C.EMG_HZ,
                phone_s=len(rec["phone"]) / C.PHONE_HZ, lag_s=rec["lag_s"],
                lag_early_s=rec["lag"]["lag_early_s"], lag_late_s=rec["lag"]["lag_late_s"],
                lag_r=rec["lag"]["r_at_lag"], quiet_envelope_mV=rec["thresholds"]["quiet_mV"],
                episodes_detected=len(E.episodes(rec["active"])),
                beats=len(b), median_pulse_bpm=60 / ibi.median(),
                beat_sqi_median=b.sqi.median(), rest_sqi_median=first.sqi.median(),
                share_beats_sqi_good=(b.sqi >= C.SQI_GOOD).mean())


def build(folder):
    reference, excluded = load_reference()
    recs = {r: process_recording(folder, r, reference, excluded) for r in C.RECORDINGS}
    trial_rows, null_rows = [], []
    for name, rec in recs.items():
        rests = rec["rests"].set_index("task")
        for t in rec["trials"].itertuples(index=False):
            rest = rests.loc[t.task]
            f = window_features(rec, (t.window_start_s, t.window_stop_s), (rest.rest_start_s, rest.rest_stop_s))
            trial_rows.append({**t._asdict(), "rest_start_s": rest.rest_start_s,
                               "rest_stop_s": rest.rest_stop_s, **f})
        for n in rec["nulls"].itertuples(index=False):
            f = window_features(rec, (n.window_start_s, n.window_stop_s), (n.rest_start_s, n.rest_stop_s))
            null_rows.append({**n._asdict(), "subject": name[0], "run": int(name[1]), **f})
    trials = pd.DataFrame(trial_rows)
    trials["position"] = trials.groupby("recording").onset_s.rank().astype(int)
    trials["recording_beat_sqi"] = trials.recording.map({n: r["beats"].sqi.median() for n, r in recs.items()})
    summary = pd.DataFrame([summary_row(r) for r in recs.values()])
    return recs, trials, pd.DataFrame(null_rows), summary
