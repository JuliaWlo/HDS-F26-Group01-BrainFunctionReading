from pathlib import Path
import numpy as np
import pandas as pd


def _find_column(df: pd.DataFrame, candidates: list[str]) -> str | None:
    lower_map = {col.lower(): col for col in df.columns}
    for cand in candidates:
        if cand.lower() in lower_map:
            return lower_map[cand.lower()]
    return None


def _compute_duration_s(df: pd.DataFrame, time_col: str | None, fs: float) -> float:
    if time_col is not None and len(df) > 1:
        t = pd.to_numeric(df[time_col], errors="coerce").dropna()
        if len(t) > 1:
            span = float(t.iloc[-1] - t.iloc[0])
            # Convert milliseconds to seconds if timestamps look like ms
            if span > 1e4 and t.diff().median() > 1.0:
                span = span / 1000.0
            if span > 0:
                return span
    return max(len(df) / fs, 1e-6)


def _trim_to_eeg_duration(
    df: pd.DataFrame, time_col: str | None, eeg_duration_s: float | None, fs: float
) -> pd.DataFrame:
    if eeg_duration_s is None or eeg_duration_s <= 0 or df.empty:
        return df

    if time_col is not None:
        t = pd.to_numeric(df[time_col], errors="coerce")
        valid_t = t.dropna()
        if not valid_t.empty:
            t0 = float(valid_t.iloc[0])
            rel_t = t - t0
            # Handle timestamps in ms if span exceeds eeg_duration_s by ~100x
            if float(valid_t.iloc[-1] - t0) > eeg_duration_s * 50:
                rel_t = rel_t / 1000.0
            trimmed = df.loc[rel_t <= eeg_duration_s]
            if not trimmed.empty:
                return trimmed

    max_samples = int(eeg_duration_s * fs)
    return df.iloc[:max_samples] if max_samples > 0 else df


def extract_eye_trial_features(
    df: pd.DataFrame,
    fs: float = 120.0,
    eeg_duration_s: float | None = None,
) -> dict:
    """Clean one eye-gaze recording and extract summary oculomotor features."""
    if df is None or df.empty:
        return {
            "eye_duration_s": 0.0,
            "n_eye_samples": 0,
            "pupil_mean": np.nan,
            "pupil_sd": np.nan,
            "fixation_rate_hz": np.nan,
            "saccade_rate_hz": np.nan,
            "gaze_dispersion_3d": np.nan,
            "eye_missing_pct": 100.0,
        }

    time_col = _find_column(df, ["timestamp_s", "time_s", "timestamp", "time", "t"])
    code_col = _find_column(df, ["gaze_code", "validity", "status", "eye_validity", "code"])
    pupil_col = _find_column(df, ["pupil_diameter", "pupil", "pupil_mm", "diameter"])
    gx_col = _find_column(df, ["gaze_x", "x", "gaze_3d_x", "por_x"])
    gy_col = _find_column(df, ["gaze_y", "y", "gaze_3d_y", "por_y"])
    gz_col = _find_column(df, ["gaze_z", "z", "gaze_3d_z", "por_z"])

    work = _trim_to_eeg_duration(df.copy(), time_col=time_col, eeg_duration_s=eeg_duration_s, fs=fs)
    n_total = len(work)
    if n_total == 0:
        return {
            "eye_duration_s": 0.0,
            "n_eye_samples": 0,
            "pupil_mean": np.nan,
            "pupil_sd": np.nan,
            "fixation_rate_hz": np.nan,
            "saccade_rate_hz": np.nan,
            "gaze_dispersion_3d": np.nan,
            "eye_missing_pct": 100.0,
        }

    duration_s = _compute_duration_s(work, time_col=time_col, fs=fs)

    # Mark invalid gaze codes (0 and 3), missing pupil/blinks (<= 0 or NaN)
    invalid = pd.Series(False, index=work.index)
    if code_col is not None:
        codes = pd.to_numeric(work[code_col], errors="coerce")
        invalid |= codes.isin([0, 3]) | codes.isna()

    pupil_series = None
    if pupil_col is not None:
        pupil_series = pd.to_numeric(work[pupil_col], errors="coerce")
        invalid |= pupil_series.isna() | (pupil_series <= 0)

    xyz_cols = [c for c in (gx_col, gy_col, gz_col) if c is not None]
    xyz_df = None
    if len(xyz_cols) == 3:
        xyz_df = work[xyz_cols].apply(pd.to_numeric, errors="coerce")
        invalid |= xyz_df.isna().any(axis=1)

    missing_pct = round(float(100.0 * invalid.mean()), 2)
    valid_mask = ~invalid

    if pupil_series is not None and valid_mask.any():
        valid_pupil = pupil_series.loc[valid_mask].to_numpy(dtype=float)
        pupil_mean = float(np.nanmean(valid_pupil))
        pupil_sd = float(np.nanstd(valid_pupil, ddof=1)) if len(valid_pupil) > 1 else 0.0
    else:
        pupil_mean = np.nan
        pupil_sd = np.nan

    if xyz_df is not None and valid_mask.sum() > 1:
        pts = xyz_df.loc[valid_mask].to_numpy(dtype=float)
        centroid = np.nanmean(pts, axis=0)
        distances = np.linalg.norm(pts - centroid, axis=1)
        gaze_dispersion_3d = float(np.nanmean(distances))

        step_dist = np.linalg.norm(np.diff(pts, axis=0), axis=1)
        angular_or_lin_vel = step_dist * fs
        vel_thresh = float(np.nanpercentile(angular_or_lin_vel, 85)) if len(angular_or_lin_vel) > 0 else np.inf
        is_saccade = angular_or_lin_vel > vel_thresh if np.isfinite(vel_thresh) else np.zeros_like(angular_or_lin_vel, dtype=bool)

        saccade_onsets = int(np.sum(np.diff(is_saccade.astype(int), prepend=0) == 1))
        is_fixation = ~is_saccade
        fixation_onsets = int(np.sum(np.diff(is_fixation.astype(int), prepend=0) == 1))

        saccade_rate_hz = float(saccade_onsets / duration_s)
        fixation_rate_hz = float(fixation_onsets / duration_s)
    else:
        gaze_dispersion_3d = np.nan
        fixation_rate_hz = np.nan
        saccade_rate_hz = np.nan

    return {
        "eye_duration_s": round(duration_s, 4),
        "n_eye_samples": int(n_total),
        "pupil_mean": pupil_mean,
        "pupil_sd": pupil_sd,
        "fixation_rate_hz": fixation_rate_hz,
        "saccade_rate_hz": saccade_rate_hz,
        "gaze_dispersion_3d": gaze_dispersion_3d,
        "eye_missing_pct": missing_pct,
    }


def load_and_extract_eye_features(
    eye_csv_path: Path,
    fs: float = 120.0,
    eeg_duration_s: float | None = None,
) -> dict:
    """Load an eye-gaze CSV and extract features."""
    eye_csv_path = Path(eye_csv_path)
    if not eye_csv_path.exists() or eye_csv_path.stat().st_size == 0:
        raise FileNotFoundError(f"Eye-gaze file missing or empty: {eye_csv_path}")

    df = pd.read_csv(eye_csv_path)
    return extract_eye_trial_features(df=df, fs=fs, eeg_duration_s=eeg_duration_s)