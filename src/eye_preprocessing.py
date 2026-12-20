from pathlib import Path
import numpy as np
import pandas as pd

INVALID_GAZE_CODES = (0, 3)

def find_column(df: pd.DataFrame, candidates: list[str]) -> str | None:
    lower_map = {col.lower(): col for col in df.columns}
    for cand in candidates:
        if cand.lower() in lower_map:
            return lower_map[cand.lower()]
    return None


def load_eye_csv(eye_csv_path: Path) -> pd.DataFrame:
    eye_csv_path = Path(eye_csv_path)
    if not eye_csv_path.exists() or eye_csv_path.stat().st_size == 0:
        raise FileNotFoundError(f"Eye CSV file not found: {eye_csv_path}")
    return pd.read_csv(eye_csv_path)


def compute_duration_s(df: pd.DataFrame, time_col: str | None, fs: float) -> float:
    if time_col is not None and len(df) > 1:
        t = pd.to_numeric(df[time_col], errors="coerce").dropna()
        if len(t) > 1:
            span = float(t.iloc[-1] - t.iloc[0])
            # Convert to seconds
            if span > 1e4 and t.diff().median() > 1.0:
                span = span / 1000.0
            if span > 0:
                return span
    return max(len(df) / fs, 1e-6)

def trim_to_eeg_duration(
        df: pd.DataFrame,
        time_col: str | None,
        eeg_duration_s: float | None,
        fs: float,
) -> pd.DataFrame:
    if eeg_duration_s is None or eeg_duration_s <= 0 or df.empty:
        return df

    if time_col is not None:
        t = pd.to_numeric(df[time_col], errors="coerce")
        valid_t = t.dropna()
        if not valid_t.empty:
            t0 = float(valid_t.iloc[0])
            rel_t = t - t0
            if float(valid_t.iloc[-1] - t0) > eeg_duration_s * 50:
                rel_t = rel_t / 1000.0
            trimmed = df.loc[rel_t <= eeg_duration_s]
            if not trimmed.empty:
                return trimmed

    max_samples = int(eeg_duration_s * fs)
    return df.iloc[:max_samples] if max_samples > 0 else df

def preprocess_eye_df(
        df: pd.DataFrame,
        fs: float,
        eeg_duration_s: float | None = None,
) -> pd.DataFrame:
    time_col = find_column(df, ["timestamp_s", "time_s", "timestamp", "time", "t"])
    code_col = find_column(df, ["gaze_code", "validity", "status", "eye_validity", "code"])
    pupil_col = find_column(df, ["pupil_diameter", "pupil", "pupil_mm", "diameter"])
    gx_col = find_column(df, ["gaze_x", "x", "gaze_3d_x", "por_x"])
    gy_col = find_column(df, ["gaze_y", "y", "gaze_3d_y", "por_y"])
    gz_col = find_column(df, ["gaze_z", "z", "gaze_3d_z", "por_z"])

    work = trim_to_eeg_duration(df.copy(), time_col=time_col, eeg_duration_s=eeg_duration_s, fs=fs)
    n_total = len(work)
    if n_total == 0:
        return {
            "duration_s": 0.0,
            "n_samples": 0,
            "missing_pct": 100.0,
            "valid_pupil": np.empty(0, dtype=float),
            "valid_xyz": np.empty((0, 3), dtype=float),
        }

    duration_s = compute_duration_s(work, time_col=time_col, fs=fs)
    invalid = pd.Series(False, index=work.index)
    if code_col is not None:
        codes = pd.to_numeric(work[code_col], errors="coerce")
        invalid |= codes.isin(INVALID_GAZE_CODES) | codes.isna()

    pupil_series = None
    if pupil_col is not None:
        pupil_series = pd.to_numeric(work[pupil_col], errors="coerce")
        invalid |= (pupil_series <= 0) | pupil_series.isna()

    xyz_cols = [c for c in(gx_col, gy_col, gz_col) if c is not None]
    xyz_df = None
    if len(xyz_cols) == 3:
        xyz_df = work[xyz_cols].apply(pd.to_numeric, errors="coerce")
        invalid |= xyz_df.isna().any(axis=1)

    missing_pct = round(float(100.0 * invalid.mean()), 2)
    valid_mask = ~invalid

    valid_pupil = (
        pupil_series.loc[valid_mask].to_numpy(dtype=float)
        if pupil_series is not None and valid_mask.any()
        else np.empty(0, dtype=float)
    )

    valid_xyz = (
        xyz_df.loc[valid_mask].to_numpy(dtype=float)
        if xyz_df is not None and valid_mask.any()
        else np.empty((0, 3), dtype=float)
    )

    return {
        "duration_s": duration_s,
        "n_samples": n_total,
        "missing_pct": missing_pct,
        "valid_pupil": valid_pupil,
        "valid_xyz": valid_xyz,
    }

def preprocess_eye(eye_csv_path: Path, fs: float, eeg_duration_s: float | None = None) -> dict:
    df = load_eye_csv(eye_csv_path)
    return preprocess_eye_df(df=df, fs=fs, eeg_duration_s=eeg_duration_s)