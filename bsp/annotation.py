"""Trial timing from the EMG (L05) and rest windows for baseline correction.

The task order is known; reference_centres.csv gives an approximate time for each
repetition. Here the EMG detector finds the actual activity episode near each reference,
and the rest before every task block is located for local baseline correction.

References: BSP Lecture 05 (event detection, decision rules); pandas for tables.
"""
import numpy as np
import pandas as pd

from . import config as C
from .emg import episodes


def load_reference():
    ref = pd.read_csv(C.ANNOTATIONS / "reference_centres.csv", dtype={"recording": str})
    exc = pd.read_csv(C.ANNOTATIONS / "excluded_intervals.csv", dtype={"recording": str})
    return ref, exc


def locate_trials(recording, active, reference, excluded):
    """Match every reference repetition to its EMG activity.

    Each detected fragment is assigned to the nearest reference repetition (so two
    repetitions can never share an episode). Within a repetition, fragments separated by
    less than CLUSTER_GAP_S are joined (weak, fragmented EMG, e.g. person B's palm-down
    curls); remaining fragments of at least 1 s are reported as competing activity.
    """
    frags = episodes(active)
    centres = reference.reference_centre_s.to_numpy()
    owner = [int(np.argmin(np.abs(centres - (a + b) / 2))) for a, b in frags]
    rows = []
    for k, r in enumerate(reference.itertuples(index=False)):
        c = r.reference_centre_s
        mine = [f for f, o in zip(frags, owner) if o == k
                and f[1] > c - C.SEARCH_HALF_WIDTH_S and f[0] < c + C.SEARCH_HALF_WIDTH_S]
        flag = ""
        if not mine:
            onset, offset, flag = c - C.WINDOW_S / 2, c + C.WINDOW_S / 2, "no episode found"
        else:
            containing = [f for f in mine if f[0] <= c <= f[1]]
            onset, offset = containing[0] if containing else min(mine, key=lambda f: abs((f[0] + f[1]) / 2 - c))
            grown = True
            while grown:
                grown = False
                for a, b in mine:
                    if (a < onset and onset - b < C.CLUSTER_GAP_S) or (b > offset and a - offset < C.CLUSTER_GAP_S):
                        onset, offset, grown = min(onset, a), max(offset, b), True
            competing = [f for f in mine if (f[1] < onset or f[0] > offset) and f[1] - f[0] >= 1.0]
            if competing:
                flag = f"{len(competing)} competing episode(s)"
            elif offset - onset < C.MIN_TRIAL_S:
                flag = "weak activity"
        if r.uncertain and not flag:
            flag = "flagged in manual review"
        mid = (onset + offset) / 2
        rows.append(dict(recording=recording, subject=recording[0], run=int(recording[1]), task=r.task,
                         rep=r.repetition, reference_s=c, onset_s=onset, offset_s=offset,
                         duration_s=offset - onset, window_start_s=mid - C.WINDOW_S / 2,
                         window_stop_s=mid + C.WINDOW_S / 2, flag=flag, note=r.note if isinstance(r.note, str) else ""))
    return pd.DataFrame(rows)


def busy_intervals(active, excluded):
    """Detected episodes plus documented exclusions, as (start, stop) in seconds."""
    busy = list(episodes(active)) + [(e.start_s, e.end_s) for e in excluded.itertuples()]
    return sorted(busy)


def block_rest_windows(trials, active, excluded):
    """Rest baseline immediately before each task block (ends REST_GAP_S before the first onset).

    It starts no earlier than REST_GAP_S after the previous block (or excluded interval).
    The share of EMG-active samples inside it is reported so contaminated baselines are visible.
    """
    rows = []
    for k, task in enumerate(C.TASKS):
        first_onset = trials[trials.task == task].onset_s.min()
        previous_end = C.QUIET_SEGMENT_S[0] - C.REST_GAP_S
        if k:
            previous_end = trials[trials.task == C.TASKS[k - 1]].offset_s.max()
        for e in excluded.itertuples():
            if previous_end < e.end_s < first_onset:
                previous_end = e.end_s
        stop = first_onset - C.REST_GAP_S
        start = max(previous_end + C.REST_GAP_S, stop - C.REST_MAX_S)
        a, b = int(start * C.ENVELOPE_HZ), int(stop * C.ENVELOPE_HZ)
        share = active[a:b].mean() if b > a else np.nan
        rows.append(dict(recording=trials.recording.iat[0], task=task, rest_start_s=start, rest_stop_s=stop,
                         rest_length_s=stop - start, rest_active_share=share,
                         flag=("short" if stop - start < C.REST_MIN_S else "")
                         + (" active" if share > C.REST_MAX_ACTIVE else "")))
    return pd.DataFrame(rows)


def null_windows(trials, active, excluded, recording_length_s):
    """Windows inside the long rests between blocks, for the drift control.

    Each gap is split into a 6 s baseline followed by 8 s 'null' windows. They are
    processed exactly like task windows, but no task is performed in them.
    """
    busy = busy_intervals(active, excluded)
    rows = []
    for before, after in zip(C.TASKS[:-1], C.TASKS[1:]):
        g0 = trials[trials.task == before].offset_s.max() + C.REST_GAP_S
        g1 = trials[trials.task == after].onset_s.min() - C.REST_GAP_S
        g0 = max([g0] + [b + C.REST_GAP_S for a, b in busy if g0 - C.REST_GAP_S <= b <= g1])
        base_stop = g0 + C.REST_MIN_S
        start = base_stop
        while start + C.WINDOW_S <= g1:
            rows.append(dict(recording=trials.recording.iat[0], before=before, after=after,
                             rest_start_s=g0, rest_stop_s=base_stop,
                             window_start_s=start, window_stop_s=start + C.WINDOW_S))
            start += C.WINDOW_S
    return pd.DataFrame(rows)
