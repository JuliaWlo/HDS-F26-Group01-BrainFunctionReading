"""EEG feature extraction and diagnostic figures."""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from src.eeg_features import extract_trial_features
from src.eeg_preprocessing import preprocess_eeg


METADATA_COLUMNS = ("record_id", "participant_id", "age", "gender", "task_id", "attempt", "score", "n_eog")

from src.eye_features import load_and_extract_eye_features


def build_eeg_features(manifest_path, edf_dir, output_csv, participants, limit):
    """Preprocess EEG files from the manifest and save one feature row per recording."""
    manifest_path = Path(manifest_path)
    edf_dir = Path(edf_dir)
    output_csv = Path(output_csv)

    if not manifest_path.exists():
        raise FileNotFoundError(f"Manifest not found: {manifest_path}")

    manifest = pd.read_csv(manifest_path)

    required = {"record_id", "participant_id", "fs_hz"}
    missing_columns = required - set(manifest.columns)
    if missing_columns:
        raise ValueError(f"Manifest is missing columns: {sorted(missing_columns)}")

    eeg_manifest = manifest.loc[manifest["fs_hz"].notna()].copy()

    if participants:
        eeg_manifest = eeg_manifest[eeg_manifest["participant_id"].isin(participants)]

    if limit is not None:
        if limit < 1:
            raise ValueError("--limit must be at least 1")
        eeg_manifest = eeg_manifest.head(limit)

    if eeg_manifest.empty:
        raise ValueError("No EEG recordings selected from the manifest.")

    rows = []
    errors = []

    for position, (_, metadata) in enumerate(eeg_manifest.iterrows(), start=1):
        record_id = str(metadata["record_id"])
        edf_path = edf_dir / f"{record_id}.edf"

        print(f"Processing {position}/{len(eeg_manifest)}: {edf_path.name}", flush=True)

        if not edf_path.exists():
            errors.append({"record_id": record_id, "error": f"EDF file not found: {edf_path}"})
            continue

        try:
            data_uv, fs, ch_names, flat_channels = preprocess_eeg(edf_path)
            features = extract_trial_features(data_uv, fs, ch_names, flat_channels)

            row = {column: metadata[column] for column in METADATA_COLUMNS if column in metadata.index}
            row["filename"] = edf_path.name
            row["n_flat_channels"] = len(flat_channels)
            row.update(features)
            rows.append(row)

        except Exception as exc:
            errors.append({"record_id": record_id, "error": f"{type(exc).__name__}: {exc}"})

    output_csv.parent.mkdir(parents=True, exist_ok=True)

    if rows:
        result = pd.DataFrame(rows)
        result.to_csv(output_csv, index=False)
    else:
        result = pd.DataFrame()

    errors_path = output_csv.with_name("eeg_processing_errors.csv")
    pd.DataFrame(errors, columns=["record_id", "error"]).to_csv(errors_path, index=False)

    print(f"Saved {len(result)} feature rows to {output_csv}")
    print(f"Saved the processing log to {errors_path}")

    if errors:
        raise RuntimeError(f"{len(errors)} EEG recordings failed - {errors_path}")

    return result


def make_figures(features_df: pd.DataFrame, figures_dir: Path) -> None:
    """Save window-rejection and workload-index diagnostic figures."""
    figures_dir = Path(figures_dir)
    figures_dir.mkdir(parents=True, exist_ok=True)

    if features_df.empty:
        raise ValueError("Cannot create figures from an empty feature table.")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    rejected = features_df["pct_windows_rejected"].dropna()
    if not rejected.empty:
        axes[0].hist(rejected, bins=20, edgecolor="black")
    axes[0].set_title("Rejected 5-second windows per recording")
    axes[0].set_xlabel("Windows rejected (%)")
    axes[0].set_ylabel("Number of recordings")

    ratio = "frontal_theta_parietal_alpha_rel"
    valid = features_df.dropna(subset=[ratio])
    if not valid.empty:
        valid.boxplot(column=ratio, by="task_id", ax=axes[1])
        axes[1].set_title("Frontal theta / parietal alpha by task")
        axes[1].set_xlabel("Task ID")
        axes[1].set_ylabel("Relative-power ratio")
    else:
        axes[1].text(0.5, 0.5, "No valid regional ratios", ha="center")
        axes[1].set_axis_off()

    fig.suptitle("")
    fig.tight_layout()
    fig.savefig(figures_dir / "eeg_qc_and_spectral_features.png", dpi=150)
    plt.close(fig)


#Eye gaze reading


def _resolve_eye_csv_path(metadata: pd.Series, eye_dir: Path, record_id: str) -> Path | None:
    """Find the eye-gaze CSV path from manifest columns or fallback naming in eye_dir."""
    for col in ("eye_path", "eye_csv", "eye_file", "gaze_path", "gaze_csv"):
        if col in metadata.index and pd.notna(metadata[col]) and str(metadata[col]).strip():
            raw_val = Path(str(metadata[col]).strip())
            if raw_val.exists():
                return raw_val
            if (eye_dir / raw_val).exists():
                return eye_dir / raw_val
            if (eye_dir / raw_val.name).exists():
                return eye_dir / raw_val.name

    for candidate in (
        eye_dir / f"{record_id}.csv",
        eye_dir / f"{record_id}_eye.csv",
        eye_dir / f"{record_id}_gaze.csv",
    ):
        if candidate.exists():
            return candidate
    return None


def build_eye_features(
    manifest_path: Path,
    eye_dir: Path,
    output_csv: Path,
    participants: list[int] | None = None,
    limit: int | None = None,
    eeg_features_csv: Path | None = None,
    default_fs: float = 120.0,
) -> pd.DataFrame:
    """Extract eye-gaze features from recordings in the manifest and save one row per trial."""
    manifest_path = Path(manifest_path)
    eye_dir = Path(eye_dir)
    output_csv = Path(output_csv)

    if not manifest_path.exists():
        raise FileNotFoundError(f"Manifest not found: {manifest_path}")

    manifest = pd.read_csv(manifest_path)
    if "record_id" not in manifest.columns or "participant_id" not in manifest.columns:
        raise ValueError("Manifest is missing required columns: ['participant_id', 'record_id']")

    eye_manifest = manifest.copy()
    if participants:
        eye_manifest = eye_manifest[eye_manifest["participant_id"].isin(participants)]

    if limit is not None:
        if limit < 1:
            raise ValueError("--limit must be at least 1")
        eye_manifest = eye_manifest.head(limit)

    if eye_manifest.empty:
        raise ValueError("No eye-gaze recordings selected from the manifest.")

    # Optional lookup of EEG durations so eye-gaze duration mismatches can be aligned
    eeg_durations: dict[str, float] = {}
    if eeg_features_csv is not None and Path(eeg_features_csv).exists():
        eeg_df = pd.read_csv(eeg_features_csv)
        if "record_id" in eeg_df.columns:
            dur_col = next(
                (c for c in ("eeg_duration_s", "duration_s", "trial_duration_s") if c in eeg_df.columns),
                None,
            )
            if dur_col is not None:
                for _, erow in eeg_df.dropna(subset=["record_id", dur_col]).iterrows():
                    eeg_durations[str(erow["record_id"])] = float(erow[dur_col])
            elif "n_windows_total" in eeg_df.columns:
                for _, erow in eeg_df.dropna(subset=["record_id", "n_windows_total"]).iterrows():
                    eeg_durations[str(erow["record_id"])] = float(erow["n_windows_total"]) * 5.0

    rows = []
    errors = []

    for position, (_, metadata) in enumerate(eye_manifest.iterrows(), start=1):
        record_id = str(metadata["record_id"])
        eye_path = _resolve_eye_csv_path(metadata, eye_dir=eye_dir, record_id=record_id)

        print(f"Processing eye {position}/{len(eye_manifest)}: {record_id}", flush=True)

        if eye_path is None or not eye_path.exists():
            errors.append({"record_id": record_id, "error": f"Eye-gaze CSV not found in {eye_dir}"})
            continue

        try:
            fs_val = default_fs
            for fs_col in ("eye_fs_hz", "gaze_fs_hz", "fs_eye"):
                if fs_col in metadata.index and pd.notna(metadata[fs_col]):
                    fs_val = float(metadata[fs_col])
                    break

            eeg_dur = eeg_durations.get(record_id)
            if eeg_dur is None:
                for d_col in ("eeg_duration_s", "duration_s"):
                    if d_col in metadata.index and pd.notna(metadata[d_col]):
                        eeg_dur = float(metadata[d_col])
                        break

            features = load_and_extract_eye_features(
                eye_csv_path=eye_path,
                fs=fs_val,
                eeg_duration_s=eeg_dur,
            )

            row = {col: metadata[col] for col in METADATA_COLUMNS if col in metadata.index}
            row["record_id"] = record_id
            row["eye_filename"] = eye_path.name
            row.update(features)
            rows.append(row)

        except Exception as exc:
            errors.append({"record_id": record_id, "error": f"{type(exc).__name__}: {exc}"})

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    if rows:
        result = pd.DataFrame(rows)
        result.to_csv(output_csv, index=False)
    else:
        result = pd.DataFrame()

    errors_path = output_csv.with_name("eye_processing_errors.csv")
    pd.DataFrame(errors, columns=["record_id", "error"]).to_csv(errors_path, index=False)

    print(f"Saved {len(result)} eye feature rows to {output_csv}")
    print(f"Saved eye processing log to {errors_path}")

    if errors:
        raise RuntimeError(f"{len(errors)} eye-gaze recordings failed - {errors_path}")

    return result


def make_eye_figures(features_df: pd.DataFrame, figures_dir: Path) -> None:
    """Save missing-data and pupil-diameter diagnostic figures."""
    figures_dir = Path(figures_dir)
    figures_dir.mkdir(parents=True, exist_ok=True)

    if features_df.empty:
        raise ValueError("Cannot create eye figures from an empty feature table.")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    missing = features_df["eye_missing_pct"].dropna()
    if not missing.empty:
        axes[0].hist(missing, bins=20, edgecolor="black")
    axes[0].set_title("Invalid / missing eye-gaze samples per trial")
    axes[0].set_xlabel("Missing data (%)")
    axes[0].set_ylabel("Number of trials")

    if "pupil_mean" in features_df.columns and "task_id" in features_df.columns:
        valid = features_df.dropna(subset=["pupil_mean", "task_id"])
        if not valid.empty:
            valid.boxplot(column="pupil_mean", by="task_id", ax=axes[1])
            axes[1].set_title("Mean pupil diameter by task")
            axes[1].set_xlabel("Task ID")
            axes[1].set_ylabel("Pupil diameter")
        else:
            axes[1].text(0.5, 0.5, "No valid pupil values", ha="center")
            axes[1].set_axis_off()
    else:
        axes[1].set_axis_off()

    fig.suptitle("")
    fig.tight_layout()
    fig.savefig(figures_dir / "eye_qc_and_features.png", dpi=150)
    plt.close(fig)