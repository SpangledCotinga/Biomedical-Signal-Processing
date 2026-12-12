"""Run the whole BSP EMG + PPG analysis.

    python run_all.py --data <folder with EMG_A1.acq ... and PPG_A1.zip ...>

Steps (BSP flow chart: filtering -> event detection -> feature extraction -> classification)
  1. preprocessing, EMG activity detection, clock alignment, trial annotation, features
  2. contraction validation: does PPG reflect EMG-defined contraction?
  3. task classification with leakage-safe validation, statistics and controls
  4. check of adaptive (NLMS) motion cancellation for the PPG
All tables go to outputs/tables, figures to outputs/figures, and a short summary to
outputs/results_summary.md.
"""
import argparse
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import kruskal

from bsp import config as C
from bsp import evaluation as EV
from bsp import figures as F
from bsp import motion_check
from bsp import validation as V
from bsp.features import ACC_FEATURES, EMG_FEATURES, PPG_FEATURES
from bsp.alignment import clock_check
from bsp.prepare import build

warnings.filterwarnings("ignore", category=RuntimeWarning)


def fmt(frame, digits=3):
    return frame.round(digits).to_markdown(index=False)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--skip-nlms", action="store_true", help="skip the slow adaptive-filter check")
    args = ap.parse_args()
    tables, figs = C.OUTPUTS / "tables", C.OUTPUTS / "figures"
    tables.mkdir(parents=True, exist_ok=True)
    figs.mkdir(parents=True, exist_ok=True)

    print("1/4 preprocessing, detection, annotation, features")
    recs, trials, nulls, summary = build(args.data)
    rests = pd.concat([r["rests"] for r in recs.values()], ignore_index=True)
    clocks = clock_check(recs, args.data)
    clocks.to_csv(tables / "clock_check.csv", index=False)
    summary.to_csv(tables / "recording_summary.csv", index=False)
    trials.to_csv(tables / "trial_features.csv", index=False)
    nulls.to_csv(tables / "rest_window_features.csv", index=False)
    rests.to_csv(tables / "block_rest_baselines.csv", index=False)
    kw = pd.DataFrame([dict(feature=c, kruskal_H=kruskal(*[g[c].dropna() for _, g in trials.groupby("task")]).statistic,
                            p_value=kruskal(*[g[c].dropna() for _, g in trials.groupby("task")]).pvalue,
                            **trials.groupby("task")[c].median().reindex(C.TASKS).add_prefix("median_").to_dict())
                       for c in EMG_FEATURES + PPG_FEATURES + ACC_FEATURES])
    kw.to_csv(tables / "feature_exploration.csv", index=False)
    detection = trials.assign(detected=~trials.flag.str.contains("no episode|weak"))
    det = detection.groupby(["subject", "task"]).detected.sum().unstack().reindex(columns=C.TASKS)
    det["total"] = det.sum(axis=1)
    det.loc["total"] = det.sum()
    det.to_csv(tables / "emg_detected_repetitions.csv")
    ppg_cov = trials.groupby("recording").agg(
        beat_sqi_median=("recording_beat_sqi", "first"),
        windows=("task", "size"),
        windows_with_3_good_beats=("ppg_good_beats", lambda x: int((x >= C.MIN_BEATS).sum())),
        strict_amp_missing=("ppg_strict_log_amp_ratio", lambda x: int(x.isna().sum()))).reset_index()
    ppg_cov.to_csv(tables / "ppg_window_quality.csv", index=False)

    print("2/4 contraction validation")
    events, curves = V.event_table(recs, trials)
    event_stats = V.event_tests(events)
    epochs = V.epoch_table(recs, trials)
    auc, roc_curves = V.detection_auc(epochs)
    events.to_csv(tables / "event_responses.csv", index=False)
    event_stats.to_csv(tables / "event_response_tests.csv", index=False)
    auc.to_csv(tables / "contraction_detection_auc.csv", index=False)

    print("3/4 classification")
    scores, predictions, tests = EV.run(trials, nulls)
    control = EV.null_window_control(trials, nulls)
    scores.to_csv(tables / "classification_scores.csv", index=False)
    predictions.to_csv(tables / "classification_predictions.csv", index=False)
    tests.to_csv(tables / "mcnemar_tests.csv", index=False)
    control.to_csv(tables / "rest_window_drift_control.csv", index=False)

    nlms = None
    if not args.skip_nlms:
        print("4/4 adaptive motion-cancellation check (slow)")
        nlms = motion_check.run(recs, trials)
        nlms.to_csv(tables / "nlms_check.csv", index=False)

    print("figures")
    F.emg_detection(recs, trials, figs / "emg_activity_detection.png")
    F.ppg_quality(recs, figs / "ppg_beat_quality.png")
    F.event_averages(curves, figs / "event_related_averages.png")
    F.roc(roc_curves, auc, figs / "contraction_detection_roc.png")
    F.confusion(predictions, ["EMG", "EMG + PPG", "ACC (orientation reference)"], figs / "confusion_matrices.png")
    F.pca_scatter(trials, figs / "pca_emg_ppg_features.png").to_csv(tables / "pca_loadings.csv")

    cols = ["split", "inputs", "correct", "n", "accuracy", "ci_low", "ci_high", "macro_f1"]
    main_scores = scores[(scores.subset == "all windows")][cols + ["permutation_p"]]
    sens = scores[(scores.subset != "all windows") & (scores.split == C.PRIMARY_SPLIT)][["subset"] + cols]
    n_flag = int((trials.flag.fillna("") != "").sum())
    n_det = int(det.loc["total", "total"])
    lines = ["# Results summary (generated by run_all.py)", "",
             "## Recordings", fmt(summary), "",
             "## Clock check: signal-based lag vs device clock timestamps "
             f"(implied offset spread {np.ptp(clocks.implied_clock_offset_s):.2f} s)", fmt(clocks, 2), "",
             f"## EMG-detected repetitions per person and task (of 6): {n_det}/90 detected, "
             f"{90 - n_det} missing or weak, {n_flag} flagged in total", det.to_markdown(), "",
             "## PPG beat quality per analysis window", fmt(ppg_cov), "",
             "## Contraction validation (exploratory): during / after EMG activity vs pre-block rest",
             fmt(event_stats), "",
             "## Contraction detection (EMG = reference), AUC", fmt(auc, 2), "",
             "## Task classification (all windows; permutation p = block permutation, exploratory)",
             fmt(main_scores), "",
             "## Sensitivity analyses (leave-one-person-out)", fmt(sens), "",
             "## Paired comparison (exact McNemar)", fmt(tests), "",
             "## Drift control on rest windows", fmt(control), ""]
    if nlms is not None:
        lines += ["## NLMS adaptive filtering check (median beat SQI)",
                  fmt(nlms.groupby(["taps", "step", "period"])[["sqi_original", "sqi_nlms", "change"]].mean().reset_index()), ""]
    (C.OUTPUTS / "results_summary.md").write_text("\n".join(lines))
    print("done ->", C.OUTPUTS)


if __name__ == "__main__":
    main()
