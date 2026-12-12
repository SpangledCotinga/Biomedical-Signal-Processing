"""Loading the BIOPAC EMG files and the OpenPPG phone exports (Lab 01 / Lab 03).

bioread: https://github.com/uwmadison-chm/bioread (Python reader for BIOPAC .acq files)
OpenPPG: Solinski et al. (2025), Computing in Cardiology 52, doi:10.22489/CinC.2025.407
"""
import re
from datetime import datetime
from functools import lru_cache
from pathlib import Path
from zipfile import ZipFile

import bioread
import numpy as np
import pandas as pd

from . import config as C


def find_file(folder: Path, recording: str, kind: str) -> Path:
    """Return EMG_<rec>.acq or PPG_<rec>.zip/folder inside the data folder."""
    if kind == "emg":
        path = folder / f"EMG_{recording}.acq"
        if path.exists():
            return path
    else:
        for path in (folder / f"PPG_{recording}.zip", folder / f"PPG_{recording}"):
            if path.exists():
                return path
    raise FileNotFoundError(f"No {kind} file for {recording} in {folder}")


@lru_cache(maxsize=None)
def load_emg(folder: Path, recording: str) -> np.ndarray:
    """Biceps EMG from BIOPAC channel 1 in mV, on the original BIOPAC clock."""
    channel = bioread.read_file(str(find_file(folder, recording, "emg"))).channels[0]
    if channel.samples_per_second != C.EMG_HZ or channel.units != "mV":
        raise ValueError(f"{recording}: expected CH1 at {C.EMG_HZ} Hz in mV, got "
                         f"{channel.samples_per_second} Hz in {channel.units}")
    return np.asarray(channel.data, dtype=float)


@lru_cache(maxsize=None)
def load_phone(folder: Path, recording: str) -> pd.DataFrame:
    """OpenPPG sample-by-sample export (brightness, RGB, accelerometer) at 100 Hz."""
    path = find_file(folder, recording, "ppg")
    if path.suffix == ".zip":
        with ZipFile(path) as archive:
            names = [n for n in archive.namelist() if n.endswith(".csv")
                     and not n.endswith("_PeaksAndRR.csv") and not n.startswith("__MACOSX")]
            if len(names) != 1:
                raise ValueError(f"{path.name}: expected one waveform CSV, found {names}")
            frame = pd.read_csv(archive.open(names[0]))
    else:
        names = [p for p in path.glob("*.csv") if not p.name.endswith("_PeaksAndRR.csv")]
        frame = pd.read_csv(names[0])
    if not np.allclose(frame.time.to_numpy(), np.arange(len(frame)) / C.PHONE_HZ, atol=1e-6):
        raise ValueError(f"{recording}: phone export is not on a regular 100 Hz grid")
    return frame


def biopac_start_time(folder: Path, recording: str) -> datetime:
    """Wall-clock start of the BIOPAC recording, from the first segment marker text
    (e.g. 'Segment 1 P nov. 27 2026 16:29:51.571, ...'). Only the time of day is parsed."""
    text = bioread.read_file(str(find_file(folder, recording, "emg"))).event_markers[0].text
    clock = re.search(r"(\d\d:\d\d:\d\d\.\d+)", text)
    if clock is None:
        raise ValueError(f"{recording}: no start time in the first BIOPAC marker: {text!r}")
    return datetime.strptime(clock.group(1), "%H:%M:%S.%f")


def phone_start_time(phone: pd.DataFrame) -> datetime:
    """Wall-clock time of the first phone sample (OpenPPG 'date and time' column), time of day only."""
    stamp = phone["date and time"].iloc[0]
    return datetime.strptime(stamp.split(" ")[1], "%H:%M:%S.%f")
