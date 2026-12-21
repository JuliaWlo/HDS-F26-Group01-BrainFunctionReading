"""Reproduction test: the committed derived tables must regenerate the committed results (main result of the project)."""
import subprocess
import sys
import tempfile
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def _run(out):
    return subprocess.run([sys.executable, "run_project.py", "--from-features", "--output-dir", str(out)], cwd=ROOT, capture_output=True, text=True)


def test_run_project_from_features_creates_all_outputs_and_matches_committed_results():
    with tempfile.TemporaryDirectory() as tmp:
        proc = _run(tmp)
        assert proc.returncode == 0, proc.stderr[-2000:]
        for name in ["cohort_summary.csv", "multimodal_features.csv", "primary_correlations.csv", "paper_comparison.csv",
                        "scatter_plots.png", "fdr_heatmaps.png", "model_comparison.csv", "oof_predictions.csv",
                        "group_comparison.csv", "error_by_age_group.csv", "model.joblib", "model_test_features.csv"]:
            assert (Path(tmp) / name).exists(), name
        new = pd.read_csv(Path(tmp) / "paper_comparison.csv")
        assert new["our_pearson_r"].round(2).tolist() == [-0.39, -0.16]
        assert new["paper_r_inside_our_ci"].all()
        models = pd.read_csv(Path(tmp) / "model_comparison.csv").set_index(["model", "feature_set"])["mae"]
        assert round(models[("mean_baseline", "none")], 1) == 11.9
        assert round(models[("linear_regression", "age_only")], 1) == 9.9
        assert round(models[("linear_regression", "physiology_only")], 1) == 12.8
        committed = ROOT / "results" / "model_comparison.csv"
        if committed.exists():
            old = pd.read_csv(committed).set_index(["model", "feature_set"])["mae"]
            assert (old - models).abs().max() < 0.01


def test_default_eye_folder_matches_download_script():
    sys.path.insert(0, str(ROOT))
    import run_project
    old = sys.argv
    sys.argv = ["run_project.py"]
    try:
        assert run_project.parse_args().eye_dir == Path("data/raw/EYE")
    finally:
        sys.argv = old
    assert '("EYE", "csv"' in (ROOT / "src" / "download.py").read_text()


def test_dockerfile_copies_every_table_needed_by_from_features():
    dockerfile = ROOT / "Dockerfile"
    if not dockerfile.exists():
        return  # running inside the Docker image itself
    text = dockerfile.read_text()
    for needed in ("manifest.csv", "eeg_features.csv", "eye_features.csv", "run_project.py", "src/", "requirements.txt"):
        assert needed in text, needed
