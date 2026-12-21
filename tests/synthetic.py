"""Synthetic recordings used by the unit tests (no real data needed).

write_edf() writes a minimal EDF file with the same layout as the PhysioNet files: 124 EEG channels labelled
'EEG<name>CPz', 4 unipolar EOG channels (or 2 bipolar ones), 500 Hz, physical unit mV.
"""
from pathlib import Path

import numpy as np

FS = 500
FRONTAL = ["Fp1", "Fpz", "Fp2", "AF3", "AFz", "F7", "F5", "F3", "F1", "Fz", "F2", "F4"]
PARIETAL = ["P7", "P5", "P3", "P1", "Pz", "P2", "P4", "P6", "P8", "PO7", "PO3", "PO4", "PO8"]
EXCLUDED = ["F8", "POz", "AF4", "AF8", "F6", "FC3", "M1", "M2"] # the 8 channels removed in the paper
FLAT = ["P1", "P3", "Pz", "P5"] # near-flat channels (close to the reference in real files)
EOG4 = ["HEOGR", "HEOGL", "VEOGU", "VEOGL"]
EOG2 = ["HEOGLHEOGR", "VEOGUVEOGL"]


def channel_names(n_eeg=124):
    base = FRONTAL + PARIETAL + EXCLUDED
    fillers = [f"X{i:03d}" for i in range(n_eeg - len(base))]
    return base + fillers


def make_signals(duration_s=40, seed=0, burst_window=None, labels=None):
    """Signals in microvolts. Frontal channels: 6 Hz (theta); parietal channels: 10 Hz (alpha); others: noise."""
    rng = np.random.default_rng(seed)
    n = int(duration_s * FS)
    t = np.arange(n) / FS
    names = labels or channel_names()
    sig = rng.normal(0, 5, (len(names), n))
    for i, name in enumerate(names):
        if name in FRONTAL:
            sig[i] += 20 * np.sin(2 * np.pi * 6 * t + rng.uniform(0, 6.28))
        elif name in PARIETAL:
            sig[i] += 20 * np.sin(2 * np.pi * 10 * t + rng.uniform(0, 6.28))
        if name in FLAT:
            sig[i] = rng.normal(0, 0.01, n)
    if burst_window is not None: # large artefact in one 5 s window of all channels except the flat ones
        a, b = burst_window * 5 * FS, (burst_window + 1) * 5 * FS
        for i, name in enumerate(names):
            if name not in FLAT:
                sig[i, a:b] += rng.normal(0, 200, b - a)
    return sig


def write_edf(path, signals_uv, labels, fs=FS, phys_dim="mV", record_s=1):
    """Write signals (microvolts) as EDF; values are stored in `phys_dim` (mV)."""
    path = Path(path)
    ns, n = signals_uv.shape
    n_rec = n // (fs * record_s)
    scale = 1e-3 if phys_dim == "mV" else 1.0
    data = signals_uv[:, : n_rec * fs * record_s] * scale
    pmax = 1.0
    dig = np.clip(np.round(data / pmax * 32767), -32768, 32767).astype("<i2")

    def f(text, width):
        return str(text).ljust(width)[:width].encode("ascii")

    header = b"".join([f("0", 8), f("synthetic", 80), f("synthetic", 80), f("01.01.01", 8), f("00.00.00", 8),
                       f(256 * (ns + 1), 8), f("", 44), f(n_rec, 8), f(record_s, 8), f(ns, 4)])
    per = [[f(l, 16) for l in labels], [f("", 80)] * ns, [f(phys_dim, 8)] * ns, [f(-pmax, 8)] * ns, [f(pmax, 8)] * ns,
           [f(-32768, 8)] * ns, [f(32767, 8)] * ns, [f("", 80)] * ns, [f(fs * record_s, 8)] * ns, [f("", 32)] * ns]
    header += b"".join(b"".join(x) for x in per)
    body = bytearray()
    for r in range(n_rec):
        for c in range(ns):
            body += dig[c, r * fs * record_s:(r + 1) * fs * record_s].tobytes()
    path.write_bytes(header + bytes(body))
    return path


def make_edf(path, duration_s=40, bipolar_eog=False, burst_window=None, seed=0):
    names = channel_names()
    eog = EOG2 if bipolar_eog else EOG4
    labels = [f"EEG{c}CPz" for c in names] + [f"EEG{c}CPz" for c in eog]
    # real files have no EEG on the EOG channels' scale issue: give them a plain noise signal
    sig = np.vstack([make_signals(duration_s, seed, burst_window, names),
                     np.random.default_rng(seed + 1).normal(0, 50, (len(eog), int(duration_s * FS)))])
    return write_edf(path, sig, labels)


EYE_COLUMNS = 20


def make_eye_df(n=500, invalid_at=(), codes=None, seed=0):
    """Eye-gaze table in the 20-column layout. codes: optional array with eye_movement_type per sample."""
    import pandas as pd
    from src.eye_preprocessing import EYE_COLUMNS as COLS
    rng = np.random.default_rng(seed)
    df = pd.DataFrame(rng.normal(0, 1, (n, EYE_COLUMNS)), columns=COLS)
    df["pupil_diam_l"] = 5.0 + rng.normal(0, 0.1, n)
    df["pupil_diam_r"] = 5.2 + rng.normal(0, 0.1, n)
    df["eye_movement_type"] = 1 if codes is None else codes
    for i in invalid_at:
        df.loc[i, "eye_movement_type"] = 3
    return df
