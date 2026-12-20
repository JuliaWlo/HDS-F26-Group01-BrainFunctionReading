"""
Multimodal fusion:
merge EEG and eye-gaze features
    age and performance score -> ONE ROW PER PARTICIPANT AND TASK LEVEL (age is not duplicated across trials

output: data/processed/multimodal_features.csv
"""

from pathlib import Path

import numpy as np
import pandas as pd

MAX_EYE_MISSING_PCT = 50.0
EEG_FEATURES = [
    "frontal_theta_parietal_alpha_rel", "frontal_theta_parietal_alpha_abs",
    "frontal_theta_rel", "parietal_alpha_rel", "global_theta_rel", "global_alpha_rel", "global_beta_rel",
    "pct_windows_rejected",
]
EYE_FEATURES = ["pupil_mean", "pupil_std", "fixation_rate_hz", "saccade_rate_hz", "gaze_dispersion_3d", "eye_missing_pct"]
KEYS = ["participant_id", "task_id"]


def build_multimodal_table(manifest: pd.DataFrame, eeg: pd.DataFrame, eye: pd.DataFrame,
                           max_eye_missing_pct: float = MAX_EYE_MISSING_PCT) -> pd.DataFrame:
    trials = manifest[["record_id", "participant_id", "age", "gender", "task_id", "score"]].copy()

    eeg_cols = [c for c in EEG_FEATURES if c in eeg.columns]
    eye_cols = [c for c in EYE_FEATURES if c in eye.columns]
    eeg = eeg[["record_id"] + eeg_cols]
    eye = eye[["record_id"] + eye_cols].copy()
    if "eye_missing_pct" in eye.columns:
        bad = eye["eye_missing_pct"] > max_eye_missing_pct
        eye.loc[bad, [c for c in eye_cols if c != "eye_missing_pct"]] = np.nan

    trials = trials.merge(eeg, on="record_id", how="left").merge(eye, on="record_id", how="left")
    trials["has_eeg"] = trials[eeg_cols[0]].notna() if eeg_cols else False
    trials["has_eye"] = trials["pupil_mean"].notna() if "pupil_mean" in trials else False

    agg = {"age": ("age", "first"), "gender": ("gender", "first"), "score": ("score", "mean"),
           "n_trials": ("record_id", "count"), "n_trials_eeg": ("has_eeg", "sum"), "n_trials_eye": ("has_eye", "sum")}
    agg.update({c: (c, "mean") for c in eeg_cols + eye_cols})
    table = trials.groupby(KEYS, as_index=False).agg(**agg)

    # age must be constant within a participant, and unique per row of the output
    assert table.groupby("participant_id")["age"].nunique().max() == 1
    assert not table.duplicated(KEYS).any()
    return table


def run(manifest_path="data/processed/manifest.csv", eeg_csv="data/processed/eeg_features.csv",
        eye_csv="data/processed/eye_features.csv", output_csv="data/processed/multimodal_features.csv"):
    table = build_multimodal_table(pd.read_csv(manifest_path), pd.read_csv(eeg_csv), pd.read_csv(eye_csv))
    Path(output_csv).parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(output_csv, index=False)
    print(f"Saved {len(table)} rows ({table['participant_id'].nunique()} participants) to {output_csv}")
    return table


if __name__ == "__main__":
    run()