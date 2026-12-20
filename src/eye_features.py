from pathlib import Path
import numpy as np
import pandas as pd


from src.eye_preprocessing import preprocess_eye, preprocess_eye_df

def extract_eye_trial_features_from_preprocessed(prep: dict, fs: float) -> dict:
    duration_s = float(prep.get("duration_s", 0.0))
    n_samples = int(prep.get("n_samples", 0))
    missing_pct = float(prep.get("missing_pct", 100.0))
    valid_pupil = prep.get("valid_pupil", np.empty(0, dtype=float))
    valid_xyz = prep.get("valid_xyz", np.empty((0, 3), dtype=float))

    if n_samples == 0 or duration_s <= 0:
        return {
            "eye_duration_s": 0.0,
            "n_eye_samples": 0,
            "pupil_mean": np.nan,
            "pupil_std": np.nan,
            "fixed_rate_hz": np.nan,
            "saccade_rate_hz": np.nan,
            "gaze_dispersion_3d": np.nan,
            "eye_missing_pct": missing_pct,
        }

    if len(valid_pupil) > 0:
        pupil_mean = float(np.mean(valid_pupil))
        pupil_std = float(np.nanstd(valid_pupil, ddof=1)) if len(valid_pupil) > 1 else 0.0
    else:
        pupil_mean = np.nan
        pupil_std = np.nan

    if valid_xyz.ndim == 2 and valid_xyz.shape[1] == 3 and len(valid_xyz) > 1:
        centroid = np.mean(valid_xyz, axis=0)
        distances = np.linalg.norm(valid_xyz - centroid, axis=1)
        gaze_dispersion_3d = float(np.nanmean(distances))

        step_dist = np.linalg.norm(np.diff(valid_xyz, axis=0), axis=1)
        velocity = step_dist * fs
        vel_thresg = float(np.nanpercentile(velocity, 85)) if len(velocity) > 0 else np.inf
        is_saccade = velocity > vel_thresg if np.isfinite(vel_thresg) else np.zeros_like(velocity, dtype=bool)

        saccade_onsets = int(np.sum(np.diff(is_saccade.astype(int)) == 1))
        fixation_onsets = int(np.sum(np.diff((~is_saccade).astype(int), prepend=0) == -1))

        saccade_rate_hz = float(saccade_onsets / duration_s)
        fixation_rate_hz = float(fixation_onsets / duration_s)
    else:
        gaze_dispersion_3d = np.nan
        saccade_rate_hz = np.nan
        fixation_rate_hz = np.nan

    return {
        "eye_duration_s": duration_s,
        "n_eye_samples": n_samples,
        "pupil_mean": pupil_mean,
        "pupil_std": pupil_std,
        "fixation_rate_hz": fixation_rate_hz,
        "saccade_rate_hz": saccade_rate_hz,
        "gaze_dispersion_3d": gaze_dispersion_3d,
        "eye_missing_pct": missing_pct,
    }

def extract_eye_trial_features(
    df: pd.DataFrame,
    fs: float = 120.0,
    eeg_duration_s: float | None = None,
) -> dict:
    prep = preprocess_eye_df(df=df, fs=fs, eeg_duration_s=eeg_duration_s)
    return extract_eye_trial_features_from_preprocessed(prep=prep, fs=fs)

def load_and_extract_eye_features(
    eye_csv_path: Path,
    fs: float = 120.0,
    eeg_duration_s: float | None = None,
) -> dict:
    """Load an eye-gaze CSV and extract features."""
    prep = preprocess_eye(eye_csv_path=eye_csv_path, fs=fs, eeg_duration_s=eeg_duration_s)
    return extract_eye_trial_features_from_preprocessed(prep=prep, fs=fs)