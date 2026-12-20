# Data

Raw data are **not** stored in this repository (`data/raw/` is listed in `.gitignore`, together with `*.edf`, `*.part` and raw CSV files).
Only derived tables (no raw signals) are committed in `data/processed/`.

## Source

**Electroencephalogram and eye-gaze datasets for robot-assisted surgery performance evaluation** (PhysioNet, version 1.0.0, published 14 July 2023).

- Page: https://physionet.org/content/eeg-eye-gaze-data/1.0.0/
- DOI: https://doi.org/10.13026/qj5m-n649
- Access: open access, no login or credentialing needed.
- Licence: **Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International (CC BY-NC-SA 4.0)**. Derived tables in this repository are shared under the same licence; do not use them commercially.

## Download instructions

1. Create the folder `data/raw/` (it is git-ignored).
2. Download these two small files from the PhysioNet page ("Files" section, or the URLs below) into `data/raw/`:
   - `PerformanceScores.csv`: https://physionet.org/files/eeg-eye-gaze-data/1.0.0/PerformanceScores.csv
   - `Table1.csv`: https://physionet.org/files/eeg-eye-gaze-data/1.0.0/Table1.csv
3. Download the recordings of our subset (Match board 2 and 3, task IDs 5 and 6). The script reads `data/processed/manifest.csv`, writes every file through a `.part` file first and skips complete files:
   ```bash
   python src/download.py                  # everything (about 370 files, several GB)
   python src/download.py --participants 9 # small test
   ```
   Files end up in `data/raw/EEG/*.edf` (500 Hz) and `data/raw/EYE/*.csv` (50 Hz).
   The whole dataset can also be fetched with `wget -r -N -c -np https://physionet.org/files/eeg-eye-gaze-data/1.0.0/`, but it is much larger than our subset.

## Files used

| File | Content |
|---|---|
| `PerformanceScores.csv` | One row per trial: EEG and eye file names, subject ID, gender, age, dominant hand, task ID, try, performance score (0-100). No SURG-TLX ratings and no experience column. |
| `Table1.csv` | Task names and IDs (Match board 2 = 5, Match board 3 = 6). |
| `EEG/<subject>_<task>_<try>.edf` | 124 EEG channels (AntNeuro) plus 4 EOG channels, 500 Hz. |
| `EYE/<subject>_<task>_<try>.csv` | Tobii Pro Glasses, 50 Hz, 20 columns (gaze, 3D gaze, gaze directions, pupil positions, `pupil_diam_l/r`, `eye_movement_type`: 0 unknown, 1 fixation, 2 saccade, 3 eyes not found). |

## Derived tables (`data/processed/`)

| File | Produced by |
|---|---|
| `manifest.csv`, `download_log.csv` | notebook 02 / `src/download.py` |
| `eeg_features.csv` | `src/eeg_features.py` via `run_project.py` |
| `eye_features.csv` | `src/eye_features.py` via `run_project.py` |
| `multimodal_features.csv` | `src/fusion.py` (one row per participant and task) |

## Citations

- Shafiei, S. B., Shadpour, S., Mohler, J., Seilanian Toussi, M., Doherty, P., & Jing, Z. (2023). *Electroencephalogram and eye-gaze datasets for robot-assisted surgery performance evaluation* (version 1.0.0). PhysioNet. RRID:SCR_007345. https://doi.org/10.13026/qj5m-n649
- Shadpour, S., Shafqat, A., Toy, S., Jing, Z., Attwood, K., Moussavi, Z., & Shafiei, S. B. (2023). Developing cognitive workload and performance evaluation models using functional brain network analysis. *npj Aging*, 9, 22. https://doi.org/10.1038/s41514-023-00119-z
- Goldberger, A., et al. (2000). PhysioBank, PhysioToolkit, and PhysioNet. *Circulation*, 101(23), e215-e220. (standard PhysioNet citation requested by the data page)
