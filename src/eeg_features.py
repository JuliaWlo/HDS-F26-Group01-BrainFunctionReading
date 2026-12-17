import numpy as np
from scipy import signal

trapezoid = getattr(np, "trapezoid", None) or np.trapz # to avoid problems with certain versions of numpy

# Our heuristic thresholds for window rejection (the original paper uses visual inspection)
BURST_FACTOR = 3 # we consider that a channel-window is a burst if its std > 3 x that channel's median std
BURST_CHANNEL_FRACTION = 0.1 # a window is rejected if more than 10 % of active channels have a burst
MIN_ROI_CHANNELS = 3 # minimum valid channels needed to compute a regional average


def segment_and_reject(data_uv, fs, ch_names, flat_channels, window_s=5):
    """Segment active EEG channels into 5s windows and reject windows with amplitude bursts."""
    # Keep only active (non-flat) channels
    flat_set = set(flat_channels)
    active_idx = [i for i, ch in enumerate(ch_names) if ch not in flat_set]
    active_ch_names = [ch_names[i] for i in active_idx]
    data_active = data_uv[active_idx, :]

    n_active, n_samples = data_active.shape
    win_samples = int(window_s * fs)
    n_windows = n_samples // win_samples

    if n_windows == 0 or n_active == 0:
        qc_metrics = {
            "n_active_channels": int(n_active),
            "n_windows_total": 0,
            "n_windows_kept": 0,
            "n_windows_rejected": 0,
            "pct_windows_rejected": np.nan,
        }
        return np.empty((0, n_active, win_samples)), active_ch_names, qc_metrics

    # reshape into non-overlapping 5s windows
    windows = data_active[:, :n_windows * win_samples].reshape(n_active, n_windows, win_samples)
    win_std = windows.std(axis=2)

    # flag bursts (> 3x channel median std) and reject windows with bursts in >10% of active channels
    median_std = np.median(win_std, axis=1, keepdims=True)
    burst = (win_std >BURST_FACTOR * median_std)
    bad_window = burst.mean(axis=0) > BURST_CHANNEL_FRACTION

    # Keep clean windows
    clean_windows = windows[:, ~bad_window, :].transpose(1, 0, 2)
    n_kept = int(clean_windows.shape[0])
    n_rejected = int(n_windows - n_kept)
    qc_metrics = {
        "n_active_channels": int(n_active),
        "n_windows_total": int(n_windows),
        "n_windows_kept": n_kept,
        "n_windows_rejected": n_rejected,
        "pct_windows_rejected": round(100.0 * n_rejected / n_windows, 2),
    }

    return clean_windows, active_ch_names, qc_metrics

# Ranges obtained from the original paper
BANDS = {
    "theta": (4.0, 8.0),
    "alpha": (8.0, 12.0),
    "beta": (13.0, 35.0),
}
TOTAL_BAND = (4.0, 35.0)

def compute_band_powers(clean_windows, fs):
    """Compute mean absolute and relative band powers (Theta, Alpha, Beta) per active channel."""
    n_kept, n_active, _  = clean_windows.shape
    if n_kept == 0 or n_active == 0:
        return {}

    # We use scipy.signal.welch instead of nk.signal_psd(...) used in notebook 1
    # because it runs faster across all windows and channels without loops
    nperseg = int(2 * fs)
    freqs, psd = signal.welch(clean_windows, fs, nperseg=nperseg, axis=-1)

    mean_psd = psd.mean(axis=0)

    total_mask = (freqs >= TOTAL_BAND[0]) & (freqs <= TOTAL_BAND[1])
    total_power = np.trapezoid(mean_psd[:, total_mask], freqs[total_mask], axis=-1)
    total_power = np.where(total_power > 0, total_power, np.nan)

    band_powers = {}
    for band_name, (f_low, f_high) in BANDS.items():
        mask = (freqs >= f_low) & (freqs <= f_high)
        abs_pow = np.trapezoid(mean_psd[:, mask], freqs[mask], axis=-1)
        rel_pow = abs_pow / total_power
        band_powers[f"{band_name}_abs"] = abs_pow
        band_powers[f"{band_name}_rel"] = rel_pow

    return band_powers



FRONTAL_CHS = [
    "FP1", "FPZ", "FP2",
    "AF3", "AFZ",
    "F7", "F5", "F3", "F1", "FZ", "F2", "F4",]

PARIETAL_CHS = [
    "P7", "P5", "P3", "P1", "PZ", "P2", "P4", "P6", "P8",
    "PO7", "PO3", "PO4", "PO8",
]


def extract_trial_features(data_uv, fs, ch_names, flat_channels, window_s=5) -> dict:
    """Run windowing/QC and spectral extraction for one preprocessed EEG trial."""
    clean_windows, active_ch_names, qc_metrics = segment_and_reject(
        data_uv, fs, ch_names, flat_channels, window_s=window_s
    )
    band_powers = compute_band_powers(clean_windows, fs)

    frontal_idx = [i for i, ch in enumerate(active_ch_names) if ch in FRONTAL_CHS]
    parietal_idx = [i for i, ch in enumerate(active_ch_names) if ch in PARIETAL_CHS]

    if len(frontal_idx) < MIN_ROI_CHANNELS:
            frontal_idx = []
    if len(parietal_idx) < MIN_ROI_CHANNELS:
        parietal_idx = []

    features = {
        **qc_metrics,
        "n_frontal_valid": len(frontal_idx),
        "n_parietal_valid": len(parietal_idx),
    }

    # Return NaN if there are no clean windows
    if not band_powers:
        for band in BANDS:
            for kind in ("abs", "rel"):
                features[f"global_{band}_{kind}"] = np.nan
                features[f"frontal_{band}_{kind}"] = np.nan
                features[f"parietal_{band}_{kind}"] = np.nan
        features["frontal_theta_parietal_alpha_rel"] = np.nan
        features["frontal_theta_parietal_alpha_abs"] = np.nan
        return features

    # Global and relative band power averages
    for band in BANDS:
        for kind in ("abs", "rel"):
            arr = band_powers[f"{band}_{kind}"]
            features[f"global_{band}_{kind}"] = float(np.nanmean(arr))
            features[f"frontal_{band}_{kind}"] = (
                float(np.nanmean(arr[frontal_idx])) if frontal_idx else np.nan
            )
            features[f"parietal_{band}_{kind}"] = (
                float(np.nanmean(arr[parietal_idx])) if parietal_idx else np.nan
            )

    # Frontal Theta/Parietal Alpha ratio
    p_alpha_rel = features["parietal_alpha_rel"]
    p_alpha_abs = features["parietal_alpha_abs"]
    features["frontal_theta_parietal_alpha_rel"] = (
        features["frontal_theta_rel"] / p_alpha_rel if p_alpha_rel > 0 else np.nan
    )
    features["frontal_theta_parietal_alpha_abs"] = (
        features["frontal_theta_abs"] / p_alpha_abs if p_alpha_abs > 0 else np.nan
    )

    return features