"""One command to regenerate every table and figure of the project.

    python run_project.py --from-features --output-dir results   # from the derived tables in data/processed (no raw data needed)
    python run_project.py --output-dir results                   # from raw EDF / eye-gaze files (run src/download.py first)
"""

import argparse
from pathlib import Path
from src.pipeline import build_eeg_features, make_figures, build_eye_features, make_eye_figures
from src import subgroup_analysis, fusion, correlations, modeling, cohort_audit


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run end-to-end EEG preprocessing, feature extraction, and QC plotting."
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("data/processed/manifest.csv"),
        help="Path to the manifest CSV file (default: data/processed/manifest.csv).",
    )
    parser.add_argument(
        "--edf-dir",
        type=Path,
        default=Path("data/raw/EEG"),
        help="Directory containing raw .edf recordings (default: data/raw/EEG).",
    )
    parser.add_argument(
        "--eye-dir",
        type=Path,
        default=Path("data/raw/EYE"),
        help="Directory containing raw eye-gaze CSV recordings (default: data/raw/EYE).",
    )
    parser.add_argument(
        "--features-dir", 
        type=Path, 
        default=Path("data/processed"),
        help="With --from-features: folder holding eeg_features.csv and eye_features.csv (default: data/processed)."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results"),
        help="Directory where tables and figures are written (default: results).",
    )
    parser.add_argument(
        "--participants",
        type=int,
        nargs="+",
        default=None,
        help="Optional list of participant IDs to filter (e.g. --participants 10 11).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional maximum number of trials to process.",
    )
    parser.add_argument(
        "--from-features",
        action="store_true",
        help="Skip EEG extraction (no raw data needed) and reuse data/processed/eeg_features.csv.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    if args.from_features:
        feature_csv = args.features_dir / "eeg_features.csv"
        eye_feature_csv = args.features_dir / "eye_features.csv"
        for path in (args.manifest, feature_csv):
            if not path.exists():
                raise FileNotFoundError(f"{path} not found (needed with --from-features)")
    else:
        args.features_dir.mkdir(parents=True, exist_ok=True)
        feature_csv = args.features_dir / "eeg_features.csv"
        df_features = build_eeg_features(
            manifest_path=args.manifest, edf_dir=args.edf_dir, output_csv=feature_csv,
            participants=args.participants, limit=args.limit,
        )
        make_figures(features_df=df_features, figures_dir=args.output_dir / "figures")

        eye_feature_csv = args.features_dir / "eye_features.csv"
        if args.eye_dir.exists():
            df_eye = build_eye_features(
                manifest_path=args.manifest, eye_dir=args.eye_dir, output_csv=eye_feature_csv,
                participants=args.participants, limit=args.limit, eeg_features_csv=feature_csv,
            )
            if not df_eye.empty:
                make_eye_figures(features_df=df_eye, figures_dir=args.output_dir / "figures")
        else:
            print(f"Eye-gaze directory {args.eye_dir} not found: eye features, fusion and models will be skipped.")

    # subgroup analysis needs only the manifest and the feature table
    subgroup_analysis.run(args.manifest, feature_csv, args.output_dir)
    
    # cohort audit needs only the manifest
    cohort_audit.run_cohort_audit(args.manifest, args.output_dir)
    
    # fusion, correlations and leak-free models need the EEG and eye-gaze feature tables
    if eye_feature_csv.exists():
        multimodal_csv = args.output_dir / "multimodal_features.csv"
        fusion.run(args.manifest, feature_csv, eye_feature_csv, multimodal_csv)
        correlations.run(multimodal_csv, args.output_dir)
        modeling.run(multimodal_csv, args.output_dir)
        subgroup_analysis.run_errors(   args.output_dir / "oof_predictions.csv",
                                        args.output_dir / "participant_level_table.csv", 
                                        args.output_dir)
    else:
        print(f"Skipping fusion, correlations and models: {eye_feature_csv} not found.")


if __name__ == "__main__":
    main()
