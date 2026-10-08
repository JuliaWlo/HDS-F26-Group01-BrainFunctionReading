# HDS-F26-Group01-BrainFunctionReading

## Group members
- Julia
- Mariana

## Project topic / Research question
To be decided

## Project status
Repository created in Lecture 1.

## Dataset overview

* **Title:** Electroencephalogram and eye-gaze datasets for robot-assisted surgery performance evaluation
* **Source / URL:** [PhysioNet (v1.0.0)](https://physionet.org/content/eeg-eye-gaze-data/1.0.0/)[cite: 4, 6]
* **Access type:** Open access (Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International)
* **Records:** 25 participants across 27 robotic surgery tasks (da Vinci simulator), comprising 1,636 EEG recordings and 1,559 eye-gaze tracking files.

### Modalities and signal specifications
* **EEG modalities:** 128-channel EEG acquired via AntNeuro headset (`.edf` format).
* **Eye-Gaze tracking:** Binocular gaze tracking collected with Tobii eyeglasses (`.csv` format).

### Annotations and labels
* **Performance scores:** Task performance score (scale: 0–100) per try/task, along with participant demographics (age, gender, dominant hand) in `PerformanceScores.csv`.
* **Task structure:** 27 tasks spanning 6 da Vinci Skills Simulator modules.
* **Eye movement categories:** Fixation (1), Saccade (2), Eye not found / unknown (0 or 3).
* **Experience levels:** Robot-assisted surgery (RAS) experience classified into novice (0h), <100h, ~500h, and expert (>1000h).
