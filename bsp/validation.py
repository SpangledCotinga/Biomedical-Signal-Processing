"""Step 2: does the PPG show muscle contraction? EMG is the reference.

Unlike task classification, this analysis compares contraction and rest periods that are
interleaved throughout each recording, so the fixed task order cannot explain the result.

(a) Event-related averages (synchronised averaging, L04) of PPG pulse amplitude and pulse
    rate around EMG-detected onsets, with EMG envelope and phone motion for context.
(b) Per-repetition response relative to the rest before the block, separately DURING the
    detected EMG activity (onset -> offset) and AFTER it (offset -> offset + 8 s, ending
    before the next repetition). Wilcoxon signed-rank tests and Spearman correlation with
    EMG level. Exploratory: repetitions of the same person are not independent (n = 3).
(c) Epoch-level detection: ROC / AUC (L11) for separating EMG-defined contraction epochs
    from rest epochs using PPG amplitude change vs. phone motion.

References: BSP Lectures 04 (synchronised averaging) and 11 (ROC/AUC); SciPy (Virtanen et al.,
2020) for Wilcoxon and Spearman; scikit-learn (Pedregosa et al., 2011) for ROC/AUC.
"""
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, wilcoxon
from sklearn.metrics import roc_auc_score, roc_curve

from . import config as C


def beat_series(rec, value, t_grid):
    """Interpolate a beat-wise quantity (good-SQI beats) onto a time grid on the phone clock.

    Grid points inside a gap of more than BEAT_MAX_GAP_S between good beats (or beyond the
    first/last good beat) are set to NaN instead of being filled by interpolation.
    """
    b = rec["beats"]
    b = b[(b.sqi >= C.SQI_GOOD)]
    if value == "rate":
        b = b[(b.ibi_s > 0.33) & (b.ibi_s < 2.0)]
        y = 60 / b.ibi_s.to_numpy()
    else:
        y = b.amplitude.to_numpy()
    t = b.time_s.to_numpy()
    out = np.interp(t_grid, t, y)
    k = np.clip(np.searchsorted(t, t_grid), 1, len(t) - 1)
    gap = t[k] - t[k - 1]
    outside = (t_grid < t[0]) | (t_grid > t[-1])
    out[(gap > C.BEAT_MAX_GAP_S) | outside] = np.nan
    return out


def _mean_on(series_t, series, start, stop):
    m = (series_t >= start) & (series_t < stop)
    return np.nanmean(series[m]) if m.any() else np.nan


def _nanlog(x):
    return np.log(x) if np.isfinite(x) and x > 0 else np.nan


def event_table(recs, trials):
    """One row per repetition: responses during and after the detected EMG activity,
    relative to the rest before the block. Also returns event-related average curves."""
    rows, curves = [], []
    lo, hi = C.ERP_WINDOW_S
    rel_t = np.arange(lo, hi, 1 / C.ERP_HZ)
    onsets = trials.sort_values(["recording", "onset_s"])
    for t in trials.itertuples(index=False):
        rec = recs[t.recording]
        lag = rec["lag_s"]
        rest_grid = np.arange(t.rest_start_s, t.rest_stop_s, 1 / C.ERP_HZ)
        rest_amp = np.nanmean(beat_series(rec, "amp", rest_grid + lag))
        rest_rate = np.nanmean(beat_series(rec, "rate", rest_grid + lag))
        env_t = np.arange(len(rec["env"])) / C.ENVELOPE_HZ
        rest_env = _mean_on(env_t, rec["env"], t.rest_start_s, t.rest_stop_s)
        mot_t = np.arange(len(rec["motion"])) / C.PHONE_HZ

        later = onsets[(onsets.recording == t.recording) & (onsets.onset_s > t.offset_s)].onset_s
        post_stop = t.offset_s + C.POST_WINDOW_S
        if len(later):
            post_stop = min(post_stop, later.iat[0] - C.REST_GAP_S)
        windows = {"during": (t.onset_s, t.offset_s), "after": (t.offset_s, post_stop)}
        row = dict(recording=t.recording, subject=t.subject, task=t.task, rep=t.rep, flag=t.flag,
                   activity_s=t.offset_s - t.onset_s, after_s=max(0.0, post_stop - t.offset_s),
                   rest_sqi=t.ppg_rest_sqi)
        for name, (a, b) in windows.items():
            if b - a < 1.0:
                row.update({f"{name}_amp_log_ratio": np.nan, f"{name}_rate_change_bpm": np.nan,
                            f"{name}_emg_log_ratio": np.nan, f"{name}_motion": np.nan})
                continue
            grid = np.arange(a, b, 1 / C.ERP_HZ)
            row[f"{name}_amp_log_ratio"] = _nanlog(np.nanmean(beat_series(rec, "amp", grid + lag)) / rest_amp)
            row[f"{name}_rate_change_bpm"] = np.nanmean(beat_series(rec, "rate", grid + lag)) - rest_rate
            row[f"{name}_emg_log_ratio"] = _nanlog(_mean_on(env_t, rec["env"], a, b) / rest_env)
            row[f"{name}_motion"] = np.interp(grid + lag, mot_t, rec["motion"]).mean()
        rows.append(row)

        grid = t.onset_s + rel_t
        curves.append(pd.DataFrame(dict(
            recording=t.recording, subject=t.subject, task=t.task, rep=t.rep, t_s=rel_t,
            activity_s=t.offset_s - t.onset_s,
            amp_ratio=beat_series(rec, "amp", grid + lag) / rest_amp,
            rate_change=beat_series(rec, "rate", grid + lag) - rest_rate,
            emg_ratio=np.interp(grid, env_t, rec["env"]) / rest_env,
            motion=np.interp(grid + lag, mot_t, rec["motion"]))))
    return pd.DataFrame(rows), pd.concat(curves, ignore_index=True)


def event_tests(events):
    rows = []
    groups = [("Static hold (HD)", events[events.task == "HD"]),
              ("Moving tasks (UP, HM, DN, RT)", events[events.task != "HD"])]
    for group, frame in groups:
        for period in ["during", "after"]:
            for measure in ["amp_log_ratio", "rate_change_bpm"]:
                col = f"{period}_{measure}"
                x = frame[col].dropna()
                p = wilcoxon(x).pvalue if len(x) >= 6 else np.nan
                per_person = frame.groupby("subject")[col].median()
                rows.append(dict(events=group, period=period, measure=measure, n=len(x),
                                 median=x.median(), share_negative=(x < 0).mean(), wilcoxon_p=p,
                                 **{f"median_{s}": v for s, v in per_person.items()}))
            pair = frame[[f"{period}_emg_log_ratio", f"{period}_amp_log_ratio"]].dropna()
            rho = spearmanr(pair.iloc[:, 0], pair.iloc[:, 1])
            rows.append(dict(events=group, period=period, measure="Spearman rho: EMG level vs PPG amplitude",
                             n=len(pair), median=rho.statistic, wilcoxon_p=rho.pvalue))
    return pd.DataFrame(rows)


def epoch_table(recs, trials):
    """2 s epochs labelled by the EMG detector: contraction (>= 50 % active) or rest (never active)."""
    rows = []
    for name, rec in recs.items():
        lag = rec["lag_s"]
        fs = C.ENVELOPE_HZ
        act = rec["active"]
        rest_epochs = []
        tr = trials[trials.recording == name]
        phone_len = len(rec["phone"]) / C.PHONE_HZ
        starts = np.arange(C.QUIET_SEGMENT_S[0], len(act) / fs - C.EPOCH_S, C.EPOCH_S)
        for s in starts:
            e = s + C.EPOCH_S
            if s + lag < 0 or e + lag > phone_len:
                continue
            if any((s < x.end_s) and (e > x.start_s) for x in rec["excluded"].itertuples()):
                continue
            share = act[int(s * fs):int(e * fs)].mean()
            near = act[max(0, int((s - C.REST_GAP_S) * fs)):int((e + C.REST_GAP_S) * fs)].any()
            in_trial = ((tr.window_start_s.clip(upper=tr.onset_s) - C.REST_GAP_S < e)
                        & (tr.window_stop_s.clip(lower=tr.offset_s) + C.REST_GAP_S > s)).any()
            if share >= C.ACTIVE_FRACTION:
                label = "contraction"
            elif not near and not in_trial:
                label = "rest"
            else:
                continue
            inside = tr[(tr.onset_s <= (s + e) / 2) & (tr.offset_s >= (s + e) / 2)]
            task = inside.task.iat[0] if len(inside) else ("rest" if label == "rest" else "other")
            grid = np.arange(s, e, 1 / C.ERP_HZ) + lag
            mot_t = np.arange(len(rec["motion"])) / C.PHONE_HZ
            rows.append(dict(recording=name, subject=name[0], start_s=s, label=label, task=task,
                             amp=np.nanmean(beat_series(rec, "amp", grid)),
                             motion=np.interp(grid, mot_t, rec["motion"]).mean()))
    ep = pd.DataFrame(rows)
    rest_med = ep[ep.label == "rest"].groupby("recording").amp.median()
    ep["amp_log_ratio"] = np.log(ep.amp / ep.recording.map(rest_med))
    return ep.dropna(subset=["amp_log_ratio"])     # epochs without good beats are left out


def detection_auc(epochs):
    """AUC of PPG and motion scores for EMG-defined contraction vs rest, per recording and pooled."""
    comparisons = {
        "static hold vs rest": epochs[(epochs.task == "HD") | (epochs.label == "rest")],
        "moving tasks vs rest": epochs[epochs.task.isin(["UP", "HM", "DN", "RT"]) | (epochs.label == "rest")],
    }
    scores = {"PPG amplitude decrease": lambda f: -f.amp_log_ratio,
              "PPG amplitude change (either direction)": lambda f: f.amp_log_ratio.abs(),
              "Phone motion": lambda f: f.motion}
    rows, curves = [], []
    for comp, frame in comparisons.items():
        y = (frame.label == "contraction").to_numpy()
        for sname, fn in scores.items():
            s = fn(frame).to_numpy()
            row = dict(comparison=comp, score=sname, n_contraction=int(y.sum()), n_rest=int((~y).sum()),
                       auc_pooled=roc_auc_score(y, s))
            for rec, g in frame.groupby("recording"):
                yy = (g.label == "contraction").to_numpy()
                row[f"auc_{rec}"] = roc_auc_score(yy, fn(g)) if 0 < yy.sum() < len(yy) else np.nan
            rows.append(row)
            fpr, tpr, _ = roc_curve(y, s)
            curves.append(pd.DataFrame(dict(comparison=comp, score=sname, fpr=fpr, tpr=tpr)))
    return pd.DataFrame(rows), pd.concat(curves, ignore_index=True)
