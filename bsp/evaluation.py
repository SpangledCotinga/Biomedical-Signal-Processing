"""Step 3: classification with leakage-safe validation and statistics (Lecture 11).

Model: median imputation -> standardisation -> linear SVM (C fixed in config, no tuning).
Every transform is fitted on the training recordings only (no data leakage).

References: BSP Lecture 11 (SVM, validation, confusion matrix, sensitivity/specificity);
scikit-learn (Pedregosa et al., 2011, JMLR 12:2825-2830); SciPy (Virtanen et al., 2020) for the
exact binomial and McNemar tests.
"""
import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.impute import SimpleImputer
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from . import config as C
from .features import ACC_FEATURES, EMG_FEATURES, PPG_FEATURES, PPG_STRICT_FEATURES

INPUTS = {
    "EMG": EMG_FEATURES,
    "PPG": PPG_FEATURES,
    "EMG + PPG": EMG_FEATURES + PPG_FEATURES,
    "PPG (good beats only)": PPG_STRICT_FEATURES,
    "EMG + PPG (good beats only)": EMG_FEATURES + PPG_STRICT_FEATURES,
    "ACC (orientation reference)": ACC_FEATURES,
    "EMG + ACC": EMG_FEATURES + ACC_FEATURES,
    "Time only (control)": ["position"],
}
SPLITS = ["leave_one_person_out", "run_1_to_2", "run_2_to_1"]


def model():
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), SVC(kernel="linear", C=C.SVM_C))


def folds(frame, split):
    if split == "leave_one_person_out":
        for s in sorted(frame.subject.unique()):
            yield (frame.subject != s).to_numpy(), (frame.subject == s).to_numpy()
    elif split == "run_1_to_2":
        yield (frame.run == 1).to_numpy(), (frame.run == 2).to_numpy()
    elif split == "run_2_to_1":
        yield (frame.run == 2).to_numpy(), (frame.run == 1).to_numpy()


def predict(frame, columns, split, labels=None):
    labels = frame.task.to_numpy() if labels is None else labels
    pred = np.empty(len(frame), dtype=object)
    for train, test in folds(frame, split):
        assert not set(frame.recording[train]) & set(frame.recording[test])
        m = model().fit(frame.loc[train, columns], labels[train])
        pred[test] = m.predict(frame.loc[test, columns])
    return pred


def scores(y, p):
    mask = p != None  # noqa: E711  (rows without a prediction are not in any test fold)
    y, p = y[mask], p[mask]
    cm = confusion_matrix(y, p, labels=C.TASKS)
    tp = np.diag(cm)
    sens = tp / cm.sum(axis=1)
    spec = (cm.sum() - cm.sum(axis=0) - cm.sum(axis=1) + tp) / (cm.sum() - cm.sum(axis=1))
    correct = int(tp.sum())
    ci = binomtest(correct, len(y)).proportion_ci(method="exact")
    out = dict(n=len(y), correct=correct, accuracy=correct / len(y), ci_low=ci.low, ci_high=ci.high,
               balanced_accuracy=sens.mean(), macro_f1=f1_score(y, p, labels=C.TASKS, average="macro"))
    out.update({f"sens_{t}": s for t, s in zip(C.TASKS, sens)})
    out.update({f"spec_{t}": s for t, s in zip(C.TASKS, spec)})
    return out


def mcnemar(y, p_a, p_b):
    """Exact McNemar test on paired predictions of two models on the same windows."""
    a, b = p_a == y, p_b == y
    only_a, only_b = int((a & ~b).sum()), int((~a & b).sum())
    p = binomtest(min(only_a, only_b), only_a + only_b, 0.5).pvalue if only_a + only_b else 1.0
    return dict(only_first_correct=only_a, only_second_correct=only_b, p_value=p)


def permutation_p(frame, columns, observed, rng):
    """Block permutation test: within each recording, the five task names are reassigned
    to the five task blocks at random (all repetitions of a block keep one label).

    This keeps the temporal block structure of the experiment. It asks whether the true
    labelling is easier to learn across people than a random block labelling. It cannot
    separate task from position in the recording: the time-only control also passes it.
    Exploratory: repetitions within a person are not independent.
    """
    hits = 0
    recs = frame.recording.to_numpy()
    for _ in range(C.N_PERMUTATIONS):
        labels = frame.task.to_numpy().copy()
        for rec in np.unique(recs):
            idx = recs == rec
            mapping = dict(zip(C.TASKS, rng.permutation(C.TASKS)))
            labels[idx] = [mapping[t] for t in frame.task.to_numpy()[idx]]
        acc = np.mean(predict(frame, columns, C.PRIMARY_SPLIT, labels) == labels)
        hits += acc >= observed
    return (hits + 1) / (C.N_PERMUTATIONS + 1)


def quality_recordings(trials):
    """Recordings whose median beat SQI is at least GOOD_PPG_RECORDING_SQI (decided from the
    PPG alone, before classification). Both runs of a person must qualify, so that
    leave-one-person-out still holds out whole people."""
    sqi = trials.groupby("recording").recording_beat_sqi.first()
    ok = set(sqi[sqi >= C.GOOD_PPG_RECORDING_SQI].index)
    return sorted(r for r in ok if {r[0] + "1", r[0] + "2"} <= ok)


def run(trials, nulls):
    rng = np.random.default_rng(C.RANDOM_SEED)
    good_ppg = quality_recordings(trials)
    subsets = {"all windows": trials, "flagged windows removed": trials[trials.flag.fillna("") == ""],
               "recordings with acceptable PPG": trials[trials.recording.isin(good_ppg)]}
    pred_rows, score_rows, test_rows = [], [], []
    for subset, frame in subsets.items():
        frame = frame.reset_index(drop=True)
        y = frame.task.to_numpy()
        for split in SPLITS:
            preds = {name: predict(frame, cols, split) for name, cols in INPUTS.items()}
            for name, p in preds.items():
                s = scores(y, p)
                if subset == "all windows" and split == C.PRIMARY_SPLIT:
                    s["permutation_p"] = permutation_p(frame, INPUTS[name], s["accuracy"], rng)
                score_rows.append(dict(subset=subset, split=split, inputs=name, **s))
                pred_rows.append(frame[["recording", "subject", "run", "task", "rep", "flag"]]
                                 .assign(subset=subset, split=split, inputs=name, prediction=p))
            for first, second in [("EMG", "EMG + PPG"), ("EMG", "EMG + PPG (good beats only)"),
                                  ("EMG", "EMG + ACC")]:
                test_rows.append(dict(subset=subset, split=split, comparison=f"{first} vs {second}",
                                      **mcnemar(y, preds[first], preds[second])))
    return pd.DataFrame(score_rows), pd.concat(pred_rows, ignore_index=True), pd.DataFrame(test_rows)


def null_window_control(trials, nulls):
    """Apply models trained on task windows to rest windows that contain no task.

    If a model relied on slow drift that follows the fixed task order, it would label the
    rest between two blocks with one of those blocks' tasks more often than its own
    prediction frequencies imply.
    """
    rows = []
    for name, cols in INPUTS.items():
        if name == "Time only (control)":
            continue
        preds = np.empty(len(nulls), dtype=object)
        for s in sorted(trials.subject.unique()):
            m = model().fit(trials.loc[trials.subject != s, cols], trials.task[trials.subject != s])
            idx = (nulls.subject == s).to_numpy()
            preds[idx] = m.predict(nulls.loc[idx, cols])
        adjacent = np.array([p in (b, a) for p, b, a in zip(preds, nulls.before, nulls.after)])
        freq = pd.Series(preds).value_counts(normalize=True)
        expected = np.mean([freq.get(b, 0) + freq.get(a, 0) for b, a in zip(nulls.before, nulls.after)])
        test = binomtest(int(adjacent.sum()), len(adjacent), expected, alternative="greater")
        rows.append(dict(inputs=name, n_rest_windows=len(nulls), adjacent_block_share=adjacent.mean(),
                         expected_from_prediction_mix=expected, p_value=test.pvalue,
                         most_common_prediction=freq.index[0], its_share=freq.iloc[0]))
    return pd.DataFrame(rows)
