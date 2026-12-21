import numpy as np
import mne
from pathlib import Path


EXCLUDED_CHANNELS = ["F8", "POZ", "AF4", "AF8", "F6", "FC3", "M1", "M2"]

def _extract_clean_name(raw_label):
    """Strip 'EEG' prefix and 'CPZ' suffix and return uppercase standard channel name."""
    lbl = raw_label.strip()
    if lbl.upper().startswith("EEG"):
        lbl = lbl[3:]
    if lbl.upper().endswith("CPZ"):
        lbl = lbl[:-3]
    return lbl.strip().upper()


def load_and_clean_channels(edf_path):
    """Load an EDF recording, remove EOG and documented noisy channels, and standardize names."""
    edf_path = Path(edf_path)
    if not edf_path.exists() or edf_path.stat().st_size < 1000:
        raise FileNotFoundError(
            f"EDF file missing or empty: {edf_path}. Run src/download.py first."
        )
    
    raw = mne.io.read_raw_edf(edf_path, preload=True, verbose=False)

    # Drop EOG channels to keep only the EEG channels
    eog_drop = [ch for ch in raw.ch_names if "EOG" in ch.upper()]
    if eog_drop:
        raw.drop_channels(eog_drop)

    # Drop the documented problematic channels from the original publication
    channels_to_drop = [ch for ch in raw.ch_names if _extract_clean_name(ch) in EXCLUDED_CHANNELS]
    if channels_to_drop:
        raw.drop_channels(channels_to_drop)

    # Standardize the remaining channel names
    rename_map = {ch: _extract_clean_name(ch) for ch in raw.ch_names}
    raw.rename_channels(rename_map)
    raw.set_channel_types({ch: "eeg" for ch in raw.ch_names})
    raw.reorder_channels(sorted(raw.ch_names))

    return raw


def detect_flat_channels(raw, win_s = 5):
    """Detect channels that are flat (<5% of global median std) in >50% of 5s windows."""
    raw_tmp = raw.copy().filter(l_freq=1.0, h_freq=40.0, verbose=False)
    data_qc = raw_tmp.get_data() * 1e6  # µV
    fs = float(raw_tmp.info["sfreq"])
    ch_names = raw_tmp.ch_names
    n_channels = len(ch_names)

    n_per_win = int(win_s * fs)
    n_win = data_qc.shape[1] // n_per_win
    win_std = data_qc[:, :n_win * n_per_win].reshape(n_channels, n_win, n_per_win).std(axis=2)

    flat = win_std < 0.05 * np.median(win_std)
    flat_channels = [ch for ch, row in zip(ch_names, flat) if row.mean() > 0.5]

    chan_med_std = np.median(win_std, axis=1)
    too_large = [ch for ch, s in zip(ch_names, chan_med_std) if s > 500]
    flat_channels = sorted(set(flat_channels) | set(too_large))
    return flat_channels


def filter_and_rereference(raw, flat_channels):
    """Apply notch filter, zero-phase bandpass and CAR."""
    raw_clean = raw.copy()
    raw_clean.info["bads"] = flat_channels # Exclude flat channels
    
    # Notch filter at 60 Hz and its harmonics
    raw_clean.notch_filter(freqs=[60, 120, 180, 240], picks="eeg", verbose=False)

    # Band-pass filter
    raw_clean.filter(
        l_freq=0.2,
        h_freq=249.0,
        method='iir',
        iir_params=dict(order=2, ftype='butter'),
        phase="zero",
        picks="eeg",
        verbose=False)

    # Common Average Reference (CAR)
    raw_clean.set_eeg_reference("average", projection=False, verbose=False)

    return raw_clean


def preprocess_eeg(edf_path):
    """Run the full EEG preprocessing pipeline on an EDF file and return cleaned data in µV."""
    raw = load_and_clean_channels(edf_path)
    flat_channels = detect_flat_channels(raw)
    raw_clean = filter_and_rereference(raw, flat_channels)

    data_uv = raw_clean.get_data() * 1e6 # Convert from volts to µV
    fs = float(raw_clean.info["sfreq"])
    ch_names = raw_clean.ch_names

    return data_uv, fs, ch_names, flat_channels