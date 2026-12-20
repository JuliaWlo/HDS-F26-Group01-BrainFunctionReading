"""
Preprocessed (Tobii Pro Glasses, 50 Hz, 20 columns, already smoothed by Tobii)
``eye_movement_type``: 0 = unknown, 1 = fixation, 2 = saccade, 3 = eyes not found (blink / tracking loss)
    -> 0 and 3 are "invalid"/"NaN"
"""
import warnings

from pathlib import Path
import numpy as np
import pandas as pd

EYE_FS_HZ = 50.0
INVALID_GAZE_CODES = (0, 3)
FIXATION, SACCADE = 1, 2
EYE_COLUMNS = [
    "gaze_x", "gaze_y", "gaze3d_x", "gaze3d_y", "gaze3d_z",
    "gaze_dir_l_x", "gaze_dir_l_y", "gaze_dir_l_z",
    "gaze_dir_r_x", "gaze_dir_r_y", "gaze_dir_r_z",
    "pupil_pos_l_x", "pupil_pos_l_y", "pupil_pos_l_z",
    "pupil_pos_r_x", "pupil_pos_r_y", "pupil_pos_r_z",
    "pupil_diam_l", "pupil_diam_r", "eye_movement_type",
]

def load_eye_csv(eye_csv_path) -> pd.DataFrame:
    """Read an eye-gaze CSV (with or without header) and name its 20 columns."""
    path = Path(eye_csv_path)
    if not path.exists() or path.stat().st_size == 0:
        raise FileNotFoundError(f"Eye CSV file not found or empty: {path}")
    with open(path) as handle:
        has_header = any(ch.isalpha() for ch in handle.readline())
    df = pd.read_csv(path, header=0 if has_header else None)
    if df.shape[1] != len(EYE_COLUMNS):
        raise ValueError(f"{path.name}: expected {len(EYE_COLUMNS)} columns, got {df.shape[1]}")
    df.columns = EYE_COLUMNS
    return df.apply(pd.to_numeric, errors="coerce")

def preprocess_eye_df(df: pd.DataFrame, fs: float = EYE_FS_HZ, eeg_duration_s: float | None = None) -> dict:
    """Mask invalid samples, align the duration with the EEG recording and return clean signals.

    Returns a dict with ``pupil`` (n,), ``xyz`` (n, 3), ``code`` (n,) (invalid samples = 0), ``valid`` (n,)
    plus durations. Nothing is interpolated: invalid samples stay NaN.
    """
    raw_duration_s = len(df) / fs
    work = df
    if eeg_duration_s is not None and eeg_duration_s > 0:
        # eye and EEG are not sample-aligned (no sync information); the eye log is only cut when longer
        work = df.iloc[: int(round(eeg_duration_s * fs))]
    n = len(work)
    duration_diff_s = (eeg_duration_s - raw_duration_s) if eeg_duration_s else np.nan  # >0: eye shorter than EEG

    if n == 0:
        return {"n_samples": 0, "duration_s": 0.0, "raw_duration_s": raw_duration_s, "duration_diff_s": duration_diff_s,
                "missing_pct": 100.0, "pupil": np.empty(0), "xyz": np.empty((0, 3)),
                "code": np.empty(0, dtype=int), "valid": np.empty(0, dtype=bool)}

    code = work["eye_movement_type"].to_numpy(dtype=float)
    invalid = np.isnan(code) | np.isin(code, INVALID_GAZE_CODES)

    pupils = work[["pupil_diam_l", "pupil_diam_r"]].to_numpy(dtype=float, copy=True)
    pupils[pupils <= 0] = np.nan
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        pupil = np.nanmean(pupils, axis=1)  # mean of both eyes, falls back to one eye; NaN if both missing
    xyz = work[["gaze3d_x", "gaze3d_y", "gaze3d_z"]].to_numpy(dtype=float, copy=True)

    invalid |= np.isnan(xyz).any(axis=1)  # a sample without a 3D gaze point is unusable for gaze features
    pupil = np.where(invalid, np.nan, pupil)
    xyz = np.where(invalid[:, None], np.nan, xyz)
    code_clean = np.where(invalid, 0, code).astype(int)

    return {"n_samples": n, "duration_s": n / fs, "raw_duration_s": raw_duration_s,
            "duration_diff_s": duration_diff_s, "missing_pct": round(100.0 * invalid.mean(), 2),
            "pupil": pupil, "xyz": xyz, "code": code_clean, "valid": ~invalid}

def preprocess_eye(eye_csv_path, fs: float = EYE_FS_HZ, eeg_duration_s: float | None = None) -> dict:
    return preprocess_eye_df(load_eye_csv(eye_csv_path), fs=fs, eeg_duration_s=eeg_duration_s)