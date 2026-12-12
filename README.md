# BSP project: biceps EMG + fingertip PPG

Analysis of six paired recordings (persons A, B, C, two runs each). Each recording has BIOPAC
biceps EMG and an iPhone camera PPG with accelerometer (OpenPPG). The phone was held in the working
(right) hand with the index fingertip on the camera, and it was the only load (no dumbbell).
Planned rests: 1 min at the start, 10 s between repetitions, 1 min between task types; measured
rests between task types were about 1 min in A1 and about 30 s in the other recordings. Every run used the same task
order: palm-up curl (UP), hammer curl (HM), palm-down curl (DN), static hold (HD), forearm
rotation (RT), with three repetitions each.

The pipeline follows the course's BSP flow chart (filtering → event detection → feature
extraction → classification) and only uses methods from the lectures and labs.

## Run it

Requires **Python 3.11 or newer** (tested with Python 3.13). A virtual environment is recommended:

```sh
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt
python run_all.py --data <folder with EMG_A1.acq … EMG_C2.acq and PPG_A1.zip … PPG_C2.zip>
```

### Libraries

`requirements.txt` pins the exact versions below. A clean install from that file was tested and
reproduced every result exactly.

| Library | Version | Used for |
|---|---|---|
| bioread | 2025.5.2 | reading BIOPAC `.acq` files |
| numpy | 2.5.3 | arrays |
| pandas | 3.0.5 | tables, reading the phone CSV exports |
| scipy | 1.18.1 | Butterworth/notch filters, Welch, Hilbert, statistical tests |
| scikit-learn | 1.9.1 | linear SVM, PCA, metrics |
| matplotlib | 3.11.2 | figures |
| PyWavelets | 1.10.0 | discrete wavelet transform (`import pywt`) |
| pyPPG | 1.0.14 | PPG beat detection and SQI (installs `mne` 1.13.2 as its dependency) |
| dotmap | 1.3.30 | required by pyPPG, but pyPPG does not declare it, so it is listed separately |
| tabulate | 0.10.0 | markdown tables in `outputs/results_summary.md` |

Notes on pyPPG 1.0.14: it calls `np.NaN`, which NumPy 2 removed; `bsp/ppg.py` adds a one-line
alias before importing it. Its plotting/file-dialog module needs `tkinter`, but this pipeline
does not import that module, so `tkinter` is not required.

Use the **original** `EMG_A1.acq`, not `EMG_A1_updated.acq`. The phone alignment needs the
original BIOPAC clock, and the mistaken curl is excluded through
`annotations/excluded_intervals.csv`. A full run takes about 1.5 minutes;
`--skip-nlms` skips the slowest check. Outputs:

- `outputs/results_summary.md`: all main tables in one file
- `outputs/tables/*.csv`: every number in the report
- `outputs/figures/*.png`: report figures

## Repository layout

```
run_all.py                     runs the whole analysis
bsp/config.py                  every analysis setting, fixed before scoring
bsp/loading.py                 BIOPAC .acq and OpenPPG export loaders
bsp/filters.py                 Butterworth, notch, envelopes, NLMS
bsp/emg.py                     EMG preprocessing, contraction detection, EMG features
bsp/ppg.py                     pyPPG beat detection and quality, phone motion
bsp/alignment.py               BIOPAC-phone clock offset and its timestamp check
bsp/annotation.py              repetition timing and rest baselines
bsp/features.py, prepare.py    window features for every repetition
bsp/validation.py              contraction validation (PPG vs EMG reference)
bsp/evaluation.py              classification, statistics, controls
bsp/motion_check.py            NLMS motion-cancellation check
bsp/figures.py                 report figures
annotations/                   task-order reference times and the excluded A1 interval
outputs/                       generated tables, figures and results_summary.md
data/README.md                 which raw files are needed (raw data are not in the repository)
```

## What the analysis does, and where each method comes from

| Step | Method | Course source | Code |
|---|---|---|---|
| Load data | bioread for .acq, base/gain already applied by BIOPAC (mV) | Lab 01 | `bsp/loading.py` |
| EMG filtering | 4th-order Butterworth band-pass 20–450 Hz (zero-phase), 50 Hz IIR notch | L04 | `bsp/filters.py`, `bsp/emg.py` |
| EMG envelope | Local energy with 250 ms Hanning window; Hilbert envelope also available | L05 | `bsp/filters.py` |
| Contraction detection | Double threshold (hysteresis) on the envelope; background = max(quiet start, running 20th percentile); join gaps < 0.9 s, drop bursts < 0.6 s | L05 (decision rules, adaptive thresholds) | `bsp/emg.py` |
| Trial timing | Each detected fragment is assigned to its nearest reference repetition; fragments < 4.5 s apart are joined; competing or weak activity is flagged | L05 | `bsp/annotation.py` |
| Clock alignment | Cross-correlation of EMG activity and phone movement envelopes (−5…+5 s); checked against the wall-clock start times stored by both devices (implied clock offset 238.4–238.8 s in all six recordings) | L05/L06 | `bsp/alignment.py` |
| PPG beats and quality | pyPPG: Chebyshev II prefilter, improved Aboy beat detector, template-correlation SQI; beat values are never interpolated across gaps > 3 s | Lab 03, Lab 05 | `bsp/ppg.py`, `bsp/validation.py` |
| PPG motion cleaning (check) | NLMS adaptive noise canceller with the accelerometer as reference | L04 (adaptive filtering) | `bsp/motion_check.py` |
| EMG features | log RMS vs pre-block rest; envelope variation; Welch median frequency; DWT (db4) low/high detail-energy ratio | L05, L06, L08 | `bsp/emg.py` |
| PPG features | log pulse amplitude vs rest; pulse-rate change; log DC (slow optical level) vs rest. Two versions: default (falls back to all beats when < 3 good beats) and strict (good beats only, otherwise missing) | Lab 05 | `bsp/features.py` |
| Contraction validation | Event-related (synchronised) averages around EMG onsets; responses **during** the detected EMG activity and **after** it (offset → +8 s, before the next repetition); Wilcoxon, Spearman; ROC/AUC with EMG as reference | L04, L11 | `bsp/validation.py` |
| Exploration | Kruskal–Wallis per feature; PCA scatter | L10, L11 | `run_all.py`, `bsp/figures.py` |
| Classification | Median imputation → standardisation → linear SVM (C = 1, not tuned), fitted on training recordings only | L11 | `bsp/evaluation.py` |
| Statistics (exploratory) | Exact binomial CI, macro F1, per-class sensitivity/specificity, confusion matrices, exact McNemar, block permutation test (task names reassigned to whole blocks within each recording) | L11 | `bsp/evaluation.py` |

All settings are fixed in `bsp/config.py` before anything is scored. No setting was chosen by
looking at test accuracy.

## Main changes from the earlier model-refinement code

1. **A labelling error is fixed.** In A1, the burst at about 150 s is the mistaken palm-down
   curl, but `lab_windows.csv` labelled it as the third hammer curl. The real third hammer curl
   is at 165.1–169.2 s. See `annotations/reference_centres.csv`, column `note`.
2. **Trial times come from the EMG detector** (L05) instead of hand-picked centres. 86 of 90
   repetitions are detected (95.6 %). The 4 missing or weak ones are all person B's: B1 palm-down
   rep 3, B2 hammer rep 2, B2 palm-down rep 2 and B2 rotation rep 2. Six trials are flagged in
   total; the other two are B2 palm-down reps 1 and 3 (competing activity, earlier manual flag).
   Low biceps EMG in these grips fits the physiology: they load brachioradialis/brachialis more
   than biceps.
3. **Local baseline correction.** EMG and PPG features are expressed relative to the rest
   seconds before the same block. This removes slow drift that, with a fixed task order,
   would otherwise look like task information. The rest-window drift test checks that this
   worked (see below).
4. **pyPPG beat detection and SQI** replace the band-power optical features. Beats with
   SQI ≥ 0.5 are used when a window has at least 3 of them.
5. **One pre-declared pipeline** instead of sweeping phone shifts and feature versions on the
   test runs. Leave-one-person-out is the primary validation; the run-to-run splits are
   secondary.
6. **New validation analysis**, which fits the topic ("validation of muscle contraction")
   better than task classification alone.
7. **Controls:** a time-only classifier and a rest-window drift test.
8. **Sensitivity analyses** (added after an external review): strict PPG quality (19 of 90
   windows have fewer than 3 good beats and become missing), and a subset with only the
   recordings whose median beat SQI ≥ 0.5 (persons A and B; C1 and C2 fall below).

## Limitations to state in the report

- **Fixed task order.** A classifier that only knows each window's position in the recording
  is 100 % correct. Classification accuracy can therefore never by itself prove that a
  sensor measures the task. The baseline correction and the rest-window test reduce this
  problem but cannot remove it. The contraction-validation analysis is less affected, because
  rest and contraction alternate throughout every recording.
- **Small sample, exploratory statistics.** Three people, and windows from the same person are
  not independent. Confidence intervals, McNemar, Wilcoxon and permutation p-values treat
  repetitions as independent, so they are optimistic; report them as exploratory, not as
  evidence about a population. The block permutation test keeps the block structure, but it
  cannot separate task from position in the recording: the time-only control passes it too
  (p = 0.001).
- **The EMG + PPG gain is not robust.** Leave-one-person-out: EMG 28/90, EMG + PPG 33/90
  (McNemar p = 0.30). With strict PPG quality the gain shrinks to 31/90 (p = 0.61), PPG alone
  falls to chance (20/90), and on the recordings with acceptable PPG (A, B) adding PPG lowers
  accuracy (EMG 20/60, EMG + PPG 15/60). The small gain on all windows seems to come from
  low-quality windows where the "pulse amplitude" mostly reflects movement.
- **During vs after contraction.** During moving tasks the measured pulse amplitude is
  about 2.9× rest, mostly motion artifact (phone motion ≈ 40× rest). In the 8 s after the
  movement it is still about 1.8× rest in all three people (Wilcoxon p < 0.001), and larger after
  stronger EMG activity (Spearman ρ = 0.31, p = 0.016). This fits post-exercise hyperaemia,
  but phone motion in that window is still about 4× the resting level, so residual motion
  cannot be ruled out. During the static hold the amplitude falls in B and C and rises in A
  (p = 0.90 overall).
- **The accelerometer is not a fair fusion partner.** The phone sits on the working hand, and
  the five tasks are defined by forearm orientation, so the gravity components nearly
  encode the label. Report ACC as an orientation reference, not as evidence for sensor fusion.
  The 0.3–10 Hz motion signal also detects static holds (AUC 0.89), probably through small tremor
  while holding the phone still.
- **Weak contractions and grip pressure.** The phone was the only load, so contractions were weak,
  and the PPG finger also held the phone; grip pressure on the camera cannot be separated from
  blood-volume changes.
- **PPG quality differs by person.** Beat SQI is good for A2 and B1, medium for A1 and B2, and
  poor for C1 and C2 (`outputs/figures/ppg_beat_quality.png`).
- **The NLMS motion canceller lowered beat SQI** in every setting tried, including at rest.
  The accelerometer is not a good linear model of the optical artifact here. This is
  reported as a negative result.

## References for tools and methods (cite in the report and code)

- Goda MÁ, Charlton PH, Behar JA (2024). pyPPG: a Python toolbox for comprehensive
  photoplethysmography signal analysis. *Physiological Measurement* 45(4):045001.
  doi:10.1088/1361-6579/ad33a2
- Aboy M et al. (2005). An automatic beat detection algorithm for pressure signals.
  *IEEE Trans Biomed Eng* 52:1662–1670. doi:10.1109/TBME.2005.855725 (beat detector in pyPPG)
- Li Q, Clifford GD (2012). Dynamic time warping and machine learning for signal quality
  assessment of pulsatile signals. *Physiological Measurement* 33:1491. (template SQI in pyPPG)
- Soliński M et al. (2025). OpenPPG: research mobile app for PPG waveform acquisition using
  smartphone camera with raw data access. *Computing in Cardiology* 52. doi:10.22489/CinC.2025.407
- bioread, https://github.com/uwmadison-chm/bioread
- Virtanen P et al. (2020). SciPy 1.0. *Nature Methods* 17:261–272 (filters, Welch, Hilbert, tests)
- Harris CR et al. (2020). Array programming with NumPy. *Nature* 585:357–362
- Pedregosa F et al. (2011). Scikit-learn: machine learning in Python. *JMLR* 12:2825–2830
- Lee GR et al. (2019). PyWavelets. *Journal of Open Source Software* 4(36):1237
- Hunter JD (2007). Matplotlib. *Computing in Science & Engineering* 9(3):90–95
- Course: Hatvani J (2026), BSP lectures L04 (filtering), L05 (event detection), L06 (spectral
  estimation), L08 (wavelets), L10 (PCA), L11 (classification); Goda MÁ (2026), Labs 01, 03, 05.

## Use of tools

Parts of the code and documentation were written with the help of an AI assistant
(Claude, Anthropic); the analysis choices and results were reviewed by the group.
