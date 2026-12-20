from pathlib import Path
import numpy as np
import pandas as pd


from src.eye_preprocessing import EYE_FS_HZ, FIXATION, SACCADE, preprocess_eye, preprocess_eye_df

MIN_VALID_SAMPLES = 10  # below this the features are returned as NaN

FEATURE_COLUMNS = ["eye_duration_s", "eye_raw_duration_s", "eeg_eye_duration_diff_s", "n_eye_samples",
                   "pupil_mean", "pupil_std", "fixation_rate_hz", "saccade_rate_hz",
                   "gaze_dispersion_3d", "eye_missing_pct"]


def _count_events(code: np.ndarray, target: int) -> int:
    """Number of runs of ``target`` (invalid samples are 0, so they break a run)."""
    is_target = (code == target).astype(int)
    return int(np.sum(np.diff(is_target, prepend=0) == 1))


def extract_eye_trial_features_from_preprocessed(prep: dict) -> dict:
    out = {"eye_duration_s": prep["duration_s"], "eye_raw_duration_s": prep["raw_duration_s"],
           "eeg_eye_duration_diff_s": prep["duration_diff_s"], "n_eye_samples": prep["n_samples"],
           "pupil_mean": np.nan, "pupil_std": np.nan, "fixation_rate_hz": np.nan,
           "saccade_rate_hz": np.nan, "gaze_dispersion_3d": np.nan, "eye_missing_pct": prep["missing_pct"]}
    if prep["n_samples"] == 0 or prep["valid"].sum() < MIN_VALID_SAMPLES:
        return out

    pupil = prep["pupil"][~np.isnan(prep["pupil"])]
    if len(pupil) > 1:
        out["pupil_mean"] = float(pupil.mean())
        out["pupil_std"] = float(pupil.std(ddof=1))

    xyz = prep["xyz"][prep["valid"]]
    out["gaze_dispersion_3d"] = float(np.linalg.norm(xyz - xyz.mean(axis=0), axis=1).mean())

    # event rates per second of recording (events from Tobii's own classification)
    out["fixation_rate_hz"] = _count_events(prep["code"], FIXATION) / prep["duration_s"]
    out["saccade_rate_hz"] = _count_events(prep["code"], SACCADE) / prep["duration_s"]
    return out


def extract_eye_trial_features(df: pd.DataFrame, fs: float = EYE_FS_HZ, eeg_duration_s: float | None = None) -> dict:
    return extract_eye_trial_features_from_preprocessed(preprocess_eye_df(df, fs=fs, eeg_duration_s=eeg_duration_s))


def load_and_extract_eye_features(eye_csv_path, fs: float = EYE_FS_HZ, eeg_duration_s: float | None = None) -> dict:
    return extract_eye_trial_features_from_preprocessed(preprocess_eye(eye_csv_path, fs=fs, eeg_duration_s=eeg_duration_s))