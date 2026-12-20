import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

def run_cohort_audit(manifest_path="data/processed/manifest.csv", out_dir="outputs"):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(manifest_path)
    pid_col = "participant_id"
    age_col = "age"
    task_col = "task"

    n_participants = df[pid_col].nunique()
    trials_per_pid = df.groupby(pid_col).size()
    has_eeg = df["eeg_path"].notna() if "eeg_path" in df.columns else pd.Series(True, index=df.index)
    has_eye = df["eye_path"].notna() if "eye_path" in df.columns else pd.Series(True, index=df.index)

    summary = pd.DataFrame([{
        "n_participants": n_participants,
        "n_total_trials": len(df),
        "trials_per_participant_mean": trials_per_pid.mean(),
        "trials_per_participant_min": trials_per_pid.min(),
        "trials_per_participant_max": trials_per_pid.max(),
        "age_mean": df.drop_duplicates(pid_col)[age_col].mean() if age_col in df.columns else None,
        "age_std": df.drop_duplicates(pid_col)[age_col].std() if age_col in df.columns else None,
        "paired_eeg_and_eye": int((has_eeg & has_eye).sum()),
        "missing_eeg": int((~has_eeg).sum()),
        "missing_eye": int((~has_eye).sum()),      
    }])
    summary.to_csv(out / "cohort_summary.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    if age_col in df.columns:
        df.drop_duplicates(pid_col)[age_col].dropna().plot(
            kind="hist", bins=20, ax=axes[0], title="Age Distribution"
        )
        axes[0].set_xlabel("Age")
    trials_per_pid.plot(kind="bar", ax=axes[1], title="Trials per Participant")
    axes[1].set_xlabel("Participant ID")
    axes[1].set_ylabel("Number of Trials")
    plt.tight_layout()
    plt.savefig(out / "cohort_plots.png")
    plt.close()
    print(summary.to_string(index=False))

if __name__ == "__main__":
    run_cohort_audit()

