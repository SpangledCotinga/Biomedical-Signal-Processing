"""Report figures. Colours: validated categorical palette, fixed order.

References: Matplotlib (Hunter, 2007, Computing in Science & Engineering 9(3):90-95);
scikit-learn PCA (Pedregosa et al., 2011) as in BSP Lecture 10; ROC/confusion matrix as in L11.
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.decomposition import PCA  # noqa: E402
from sklearn.impute import SimpleImputer  # noqa: E402
from sklearn.metrics import confusion_matrix  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

from . import config as C  # noqa: E402
from .features import EMG_FEATURES, PPG_FEATURES  # noqa: E402

SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]
TASK_COLOUR = dict(zip(C.TASKS, SERIES))
PERSON_COLOUR = {"A": SERIES[0], "B": SERIES[1], "C": SERIES[2]}
PERSON_MARKER = {"A": "o", "B": "s", "C": "^"}
INK, MUTED, GRID = "#1f1f1f", "#6b6b6b", "#e7e7e7"

plt.rcParams.update({
    "font.family": "serif", "font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "legend.frameon": False,
    "savefig.dpi": 300, "savefig.bbox": "tight", "lines.linewidth": 2,
})


def emg_detection(recs, trials, path):
    fig, axes = plt.subplots(len(recs), 1, figsize=(7.2, 1.35 * len(recs)), sharex=False)
    for ax, (name, rec) in zip(axes, recs.items()):
        t = np.arange(len(rec["env"])) / C.ENVELOPE_HZ
        ax.plot(t, rec["env"] * 1000, color=INK, lw=0.6)
        ax.plot(t, rec["thresholds"]["on"] * 1000, color=MUTED, lw=0.8, ls="--")
        tr = trials[trials.recording == name]
        for r in tr.itertuples():
            ax.axvspan(r.onset_s, r.offset_s, color=TASK_COLOUR[r.task], alpha=0.35 if not r.flag else 0.12,
                       lw=0, hatch=None if not r.flag else "////")
        for e in rec["excluded"].itertuples():
            ax.axvspan(e.start_s, e.end_s, color="#bdbdbd", alpha=0.5, lw=0)
        for task in C.TASKS:
            first = tr[tr.task == task].onset_s.min()
            ax.text(first, ax.get_ylim()[1] * 0.92, task, fontsize=7, color=INK, va="top")
        ax.set_ylabel(f"{name}\nµV", rotation=0, ha="right", va="center")
        ax.set_xlim(0, t[-1])
        ax.grid(False)
    axes[-1].set_xlabel("BIOPAC time (s)")
    handles = [plt.Rectangle((0, 0), 1, 1, color=TASK_COLOUR[k], alpha=0.5) for k in C.TASKS]
    handles += [plt.Line2D([], [], color=MUTED, ls="--", lw=0.8),
                plt.Rectangle((0, 0), 1, 1, facecolor="white", edgecolor=MUTED, hatch="////"),
                plt.Rectangle((0, 0), 1, 1, color="#bdbdbd")]
    fig.legend(handles, [C.TASK_NAMES[k] for k in C.TASKS] + ["On-threshold", "Flagged", "Excluded"],
               ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.04), fontsize=7)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def ppg_quality(recs, path):
    fig, ax = plt.subplots(figsize=(4.2, 2.4))
    data = [rec["beats"].sqi.dropna() for rec in recs.values()]
    bp = ax.boxplot(data, tick_labels=list(recs), widths=0.5, patch_artist=True, showfliers=False)
    for patch, name in zip(bp["boxes"], recs):
        patch.set_facecolor(PERSON_COLOUR[name[0]])
        patch.set_alpha(0.6)
    for med in bp["medians"]:
        med.set_color(INK)
    ax.axhline(C.SQI_GOOD, color=MUTED, ls="--", lw=0.8)
    ax.text(6.45, C.SQI_GOOD + 0.02, "SQI threshold", fontsize=7, color=MUTED, ha="right")
    ax.set_ylabel("Beat SQI (template correlation)")
    ax.set_ylim(0, 1)
    fig.savefig(path)
    plt.close(fig)


def event_averages(curves, path):
    groups = {"Static hold": curves[curves.task == "HD"], "Moving tasks": curves[curves.task != "HD"]}
    rows = [("emg_ratio", "EMG envelope\n(× pre-block rest)"), ("amp_ratio", "PPG pulse amplitude\n(× pre-block rest)"),
            ("rate_change", "Pulse rate change\n(bpm)"), ("motion", "Phone motion\n(g)")]
    fig, axes = plt.subplots(len(rows), 2, figsize=(7.0, 7.2), sharex=True)
    for j, (title, g) in enumerate(groups.items()):
        median_activity = g.groupby(["recording", "task", "rep"]).activity_s.first().median()
        for i, (col, label) in enumerate(rows):
            ax = axes[i, j]
            for person, pg in g.groupby("subject"):
                m = pg.groupby("t_s")[col].mean()
                ax.plot(m.index, m.values, color=PERSON_COLOUR[person], label=f"Person {person}")
            ax.axvline(0, color=MUTED, lw=0.8)
            ax.axvspan(0, median_activity, color="#f0f0f0", zorder=0, lw=0)
            if col in ("emg_ratio", "amp_ratio"):
                ax.axhline(1, color=MUTED, lw=0.6, ls=":")
                ax.set_yscale("log")
                ax.yaxis.set_major_locator(matplotlib.ticker.LogLocator(base=10, subs=(1, 2, 5)))
                ax.yaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%g"))
                ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
            if col == "rate_change":
                ax.axhline(0, color=MUTED, lw=0.6, ls=":")
            if j == 0:
                ax.set_ylabel(label)
            if i == 0:
                n = g.groupby(["recording", "task", "rep"]).ngroups
                ax.set_title(f"{title} ({n} repetitions)\nshaded: median EMG activity, {median_activity:.1f} s",
                             fontsize=9, color=INK)
        axes[-1, j].set_xlabel("Time from EMG onset (s)")
    axes[0, 0].legend(fontsize=7, loc="upper left")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def roc(roc_curves, auc, path):
    comps = roc_curves.comparison.unique()
    fig, axes = plt.subplots(1, len(comps), figsize=(7.0, 3.6))
    colours = dict(zip(roc_curves.score.unique(), [SERIES[0], SERIES[1], SERIES[2]]))
    for ax, comp in zip(axes, comps):
        for score, g in roc_curves[roc_curves.comparison == comp].groupby("score", sort=False):
            a = auc[(auc.comparison == comp) & (auc.score == score)].auc_pooled.iat[0]
            ax.plot(g.fpr, g.tpr, color=colours[score], label=score)
            ax.text(0.98, 0.04 + 0.08 * list(colours).index(score), f"AUC {a:.2f}", color=INK, fontsize=7,
                    ha="right", transform=ax.transAxes)
            ax.plot([0.70], [0.06 + 0.08 * list(colours).index(score)], marker="s", ms=5,
                    color=colours[score], transform=ax.transAxes)
        ax.plot([0, 1], [0, 1], color=MUTED, lw=0.8, ls=":")
        ax.set_title(comp.capitalize(), fontsize=9)
        ax.set_xlabel("False positive rate")
        ax.set_aspect("equal")
    axes[0].set_ylabel("True positive rate")
    handles = [plt.Line2D([], [], color=c) for c in colours.values()]
    fig.legend(handles, list(colours), ncol=3, loc="lower center", fontsize=7, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(path)
    plt.close(fig)


def confusion(predictions, inputs, path, split=C.PRIMARY_SPLIT, subset="all windows"):
    fig, axes = plt.subplots(1, len(inputs), figsize=(2.5 * len(inputs), 2.7))
    for ax, name in zip(axes, inputs):
        p = predictions[(predictions.split == split) & (predictions.subset == subset) & (predictions.inputs == name)]
        cm = confusion_matrix(p.task, p.prediction, labels=C.TASKS)
        ax.imshow(cm, cmap="Blues", vmin=0, vmax=cm.sum(axis=1).max())
        for (i, j), v in np.ndenumerate(cm):
            ax.text(j, i, v, ha="center", va="center", fontsize=8,
                    color="white" if v > 0.6 * cm.sum(axis=1).max() else INK)
        ax.set_xticks(range(5), C.TASKS)
        ax.set_yticks(range(5), C.TASKS)
        ax.set_title(f"{name}\n{np.trace(cm)}/{cm.sum()} correct", fontsize=8)
        ax.set_xlabel("Predicted")
        ax.grid(False)
    axes[0].set_ylabel("Recorded")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def pca_scatter(trials, path):
    cols = EMG_FEATURES + PPG_FEATURES
    z = StandardScaler().fit_transform(SimpleImputer(strategy="median").fit_transform(trials[cols]))
    pca = PCA(n_components=2).fit(z)
    xy = pca.transform(z)
    fig, ax = plt.subplots(figsize=(4.6, 3.6))
    for task in C.TASKS:
        for person in "ABC":
            m = ((trials.task == task) & (trials.subject == person)).to_numpy()
            ax.scatter(xy[m, 0], xy[m, 1], s=22, color=TASK_COLOUR[task], marker=PERSON_MARKER[person],
                       edgecolor="white", linewidth=0.6)
    ev = pca.explained_variance_ratio_ * 100
    ax.set_xlabel(f"PC1 ({ev[0]:.0f}% of variance)")
    ax.set_ylabel(f"PC2 ({ev[1]:.0f}% of variance)")
    task_h = [plt.Line2D([], [], marker="o", ls="", color=TASK_COLOUR[t], label=C.TASK_NAMES[t]) for t in C.TASKS]
    pers_h = [plt.Line2D([], [], marker=PERSON_MARKER[p], ls="", color=MUTED, label=f"Person {p}") for p in "ABC"]
    ax.legend(handles=task_h + pers_h, fontsize=6.5, loc="center left", bbox_to_anchor=(1.0, 0.5))
    fig.savefig(path)
    plt.close(fig)
    loadings = pd.DataFrame(pca.components_.T, index=cols, columns=["PC1", "PC2"])
    return loadings
