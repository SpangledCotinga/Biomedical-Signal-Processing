# Raw data (not included in the repository)

Put the twelve raw files of the lab visit on 27 November 2026 in one folder, for example this
`data/` folder, and run `python run_all.py --data data`.

| File | Content |
|---|---|
| `EMG_A1.acq` … `EMG_C2.acq` | BIOPAC MP36, channel 1: biceps brachii surface EMG, 2,000 Hz, mV. Use the **original** `EMG_A1.acq`, not `EMG_A1_updated.acq`. |
| `PPG_A1.zip` … `PPG_C2.zip` | OpenPPG (iOS) export: sample-by-sample CSV with brightness, RGB, accelerometer and quality at 100 Hz, plus metadata and the app's peak file. |

Recording details: persons A, B and C, two runs each, dominant right arm. The phone was held in the
working hand with the index fingertip on the camera and was the only load (no dumbbell). Task order
in every run: palm-up curl, hammer curl, palm-down curl, static hold, forearm rotation, three
repetitions each. Planned rests: 1 min at the start, 10 s between repetitions, 1 min between task
types (measured rests are reported in the report).
