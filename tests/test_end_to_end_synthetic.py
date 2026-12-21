"""End-to-end run on synthetic raw files: EDF + eye CSV -> features -> fusion -> correlations -> models -> subgroup analysis."""
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from tests.synthetic import make_edf, make_eye_df

ROOT = Path(__file__).resolve().parents[1]


def test_full_pipeline_on_synthetic_raw_data():
    rng = np.random.default_rng(0)
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        (tmp / "raw" / "EEG").mkdir(parents=True)
        (tmp / "raw" / "EYE").mkdir(parents=True)
        rows = []
        for pid in range(1, 11):
            age = 20 + 4 * pid
            for task in (5, 6):
                rid = f"{pid}_{task}_1"
                make_edf(tmp / "raw" / "EEG" / f"{rid}.edf", duration_s=30, bipolar_eog=(pid == 3), seed=pid * 10 + task)
                if pid != 7:                                              # one participant without eye-gaze files
                    make_eye_df(1400, seed=pid).to_csv(tmp / "raw" / "EYE" / f"{rid}.csv", index=False)
                rows.append({"record_id": rid, "participant_id": pid, "age": age, "gender": "F", "task_id": task,
                            "attempt": 1, "score": 85 - 0.3 * age - 8 * (task == 6) + rng.normal(0, 4), "n_eog": 4,
                            "fs_hz": 500.0, "eeg_duration_s": 30.0, "eye_duration_s": np.nan if pid == 7 else 28.0})
        manifest = tmp / "manifest.csv"
        pd.DataFrame(rows).to_csv(manifest, index=False)
        out = tmp / "out"
        feats = tmp / "processed"
        proc = subprocess.run([sys.executable, "run_project.py", "--manifest", str(manifest), "--edf-dir", str(tmp / "raw" / "EEG"),
                            "--eye-dir", str(tmp / "raw" / "EYE"), "--features-dir", str(feats), "--output-dir", str(out)],
                            cwd=ROOT, capture_output=True, text=True)
        assert proc.returncode == 0, proc.stdout[-1500:] + proc.stderr[-2500:]
        eeg = pd.read_csv(feats / "eeg_features.csv")
        eye = pd.read_csv(feats / "eye_features.csv")
        multi = pd.read_csv(out / "multimodal_features.csv")
        assert len(eeg) == 20 and len(eye) == 18 and len(multi) == 20
        assert (eeg["n_windows_total"] == 6).all()
        assert multi.loc[multi.participant_id == 7, "pupil_mean"].isna().all()
        for name in ["figures/eeg_qc_and_spectral_features.png", "figures/eye_qc_and_features.png", "primary_correlations.csv",
                    "model_comparison.csv", "error_by_age_group.csv", "model.joblib"]:
            assert (out / name).exists(), name
