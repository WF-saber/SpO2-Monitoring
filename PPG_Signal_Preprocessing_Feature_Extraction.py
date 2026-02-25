from pyPPG import PPG, Fiducials, Biomarkers
from pyPPG.datahandling import load_data, plot_fiducials, save_data, load_fiducials
import pyPPG.preproc as PP
import pyPPG.fiducials as FP
import pyPPG.biomarkers as BM
import pyPPG.ppg_sqi as SQI
import numpy as np
import sys
import json
import pandas as pd
import scipy.io
from scipy.signal import find_peaks
from scipy.fft import fft, fftfreq
import serial
import os
from scipy.signal import butter, filtfilt
from scipy.stats import skew, mode, kurtosis
import time
import datetime
import matplotlib.pyplot as plt
from scipy.interpolate import interp1d
import math

"""
PPG Signal Preprocessing and Feature Extraction Pipeline
Core Functions:
1. Butterworth lowpass/bandpass filtering for noise reduction
2. PPG signal decomposition (PPG/VPG/APG/JPG)
3. Fiducial point detection and correction
4. Signal Quality Index (SQI) calculation
5. Window-based time/frequency domain feature extraction
6. Clinical feature calculation (PI, R-value, SpO2)
"""


# ===================== 1. Filter Modules (Noise Reduction) =====================
def butter_lowpass_filter(data, cutoff=0.5, fs=200, order=5):
    """
    Butterworth lowpass filter for PPG signal (remove high-frequency noise)
    Parameters:
        data (np.array): Raw PPG signal
        cutoff (float): Cutoff frequency (default: 0.5 Hz)
        fs (int): Sampling frequency (default: 200 Hz)
        order (int): Filter order (default: 5)
    Returns:
        np.array: Filtered signal (zero-phase distortion)
    """
    nyq = 0.5 * fs  # Nyquist frequency
    normal_cutoff = cutoff / nyq
    b, a = butter(order, normal_cutoff, btype='low', analog=False)
    y = filtfilt(b, a, data)  # Zero-phase filtering to avoid signal shift
    return y


def butter_bandpass_filter(data, lowcut, highcut, fs, order=5):
    """
    Butterworth bandpass filter for PPG signal (remove baseline drift + high-frequency noise)
    Parameters:
        data (np.array): Raw PPG signal
        lowcut (float): Low cutoff frequency (default: 0.5 Hz)
        highcut (float): High cutoff frequency (default: 12 Hz)
        fs (int): Sampling frequency (default: 200 Hz)
        order (int): Filter order (default: 5)
    Returns:
        np.array: Filtered signal (zero-phase distortion)
    """
    nyq = 0.5 * fs
    low = lowcut / nyq
    high = highcut / nyq
    b, a = butter(order, [low, high], btype='bandpass', analog=False)
    y = filtfilt(b, a, data)
    return y


# ===================== 2. Core PPG Signal Processing =====================
def ppg_example(data_path="", fs=200, signal_type='', start_sig=0, end_sig=-1, fiducials=pd.DataFrame(), window_size=2,
                process_type="both", channel="Pleth",
                filtering=True, fL=0.5000001, fH=12, order=4, sm_wins={'ppg': 100, 'vpg': 10, 'apg': 10, 'jpg': 10},
                correction=pd.DataFrame(),
                plotfig=True, savingfolder="temp_dir", savefig=True, show_fig=True, savingformat="both",
                print_flag=True, use_tk=False,
                check_ppg_len=True, saved_fiducials="", savedata=True):
    """
    Core PPG signal processing pipeline: Loading → Filtering → Fiducial Detection → SQI Calculation
    Parameters:
        data_path (str): Path to raw PPG signal file
        fs (int): Sampling frequency (default: 200 Hz)
        signal_type (str): Signal type (IR/Red channel)
        start_sig/end_sig (int): Signal start/end index (for cropping)
        window_size (int): Feature extraction window size (seconds)
        filtering (bool): Whether to apply bandpass filtering
        fL/fH (float): Bandpass filter cutoff frequencies (0.5-12 Hz)
        savingfolder (str): Folder to save intermediate results
    Returns:
        tuple: Processed signal object, fiducial points, SQI dataframe
    """
    # Path validation and standardization (fix cross-environment path issues)
    data_path = os.path.abspath(data_path)
    if not os.path.exists(data_path):
        print(f"Warning: File not found - {data_path}")
        return None, None, pd.DataFrame()

    # Load raw PPG signal
    signal = load_data(
        data_path=data_path, fs=fs, start_sig=start_sig, end_sig=end_sig,
        channel=channel, use_tk=use_tk, print_flag=print_flag
    )

    # Preprocessing: Filtering + PPG/VPG/APG/JPG decomposition
    prep = PP.Preprocess(fL=fL, fH=fH, order=order, sm_wins=sm_wins)
    signal.filtering = filtering
    signal.fL = fL
    signal.fH = fH
    signal.order = order
    signal.sm_wins = sm_wins
    signal.ppg, signal.vpg, signal.apg, signal.jpg = prep.get_signals(s=signal)

    # Fiducial point correction initialization
    corr_on = ['on', 'dn', 'dp', 'v', 'w', 'f']
    correction.loc[0, corr_on] = True
    signal.correction = correction

    # Create PPG class instance
    s = PPG(s=signal, check_ppg_len=check_ppg_len)

    # Fiducial point detection
    sqi_df = pd.DataFrame()
    if process_type in ['fiducials', 'both']:
        fpex = FP.FpCollection(s=s)
        fiducials = fpex.get_fiducials(s=s)
        if print_flag:
            print(f"Fiducial points ({signal_type}):\n", fiducials + s.start_sig)

        # Save fiducial points (optional)
        fp = Fiducials(fp=fiducials)
        if savedata:
            fp_new = Fiducials(fp=fp.get_fp() + s.start_sig)
            save_data(
                savingformat=savingformat, savingfolder=savingfolder,
                print_flag=print_flag, s=s, fp=fp_new
            )

        # Calculate Signal Quality Index (SQI) with error handling
        try:
            sqi, t, v = SQI.get_ppgSQI(ppg=signal.ppg, fs=fs, annotation=fp.sp)
            sqi_df = pd.DataFrame({'sqi_index': fp.sp[1:], 'sqi': sqi})
        except Exception as e:
            print(f"Warning: SQI calculation failed - {str(e)}")
            sqi_df = pd.DataFrame({'sqi_index': [], 'sqi': []})

    # Load pre-saved fiducial points (MATLAB format, optional)
    if ".mat" in saved_fiducials and os.path.exists(saved_fiducials):
        tmp_fp1 = load_fiducials(saved_fiducials=saved_fiducials)
        tmp_fp2 = tmp_fp1[(tmp_fp1['on'] >= s.start_sig) & (tmp_fp1['off'] <= s.end_sig)]
        fiducials = tmp_fp2 - s.start_sig

    return s, fiducials, sqi_df


# ===================== 3. Window-based Feature Extraction =====================
def pro_features(fea_data, fs, window_size, signal_index_start, signal_index_end, sqi_df, signal_type):
    """
    Extract time/frequency domain features from sliding windows
    Features: Mean/Variance/Skewness/Kurtosis (Time) | FFT/DC/PI (Frequency) | SQI
    Parameters:
        fea_data (pd.DataFrame): Processed PPG signal data
        fs (int): Sampling frequency (200 Hz)
        window_size (int): Window size (seconds)
        signal_index_start/end (int): Signal index range for windowing
        sqi_df (pd.DataFrame): SQI values for quality filtering
        signal_type (str): IR/Red channel identifier
    Returns:
        pd.DataFrame: Extracted features for each window
    """
    feature_list = []
    window_samples = fs * window_size  # Number of samples per window (200*8=1600 for 8s window)

    # Sliding window feature extraction (non-overlapping)
    for i in range(signal_index_start, signal_index_end, window_samples):
        # Extract window data with null value filtering
        window_data = fea_data[(fea_data['TimeStamp'] >= i) & (fea_data['TimeStamp'] < i + window_samples)]
        if window_data.empty or len(window_data) < window_samples * 0.5:  # Skip incomplete windows
            continue

        # Time-domain features
        ppg_mean = round(np.mean(window_data['PPG']), 6)
        ppg_var = round(np.var(window_data['PPG']), 6)
        ppg_skew = round(skew(window_data['PPG']), 6)
        ppg_kurt = round(kurtosis(window_data['PPG']), 6)
        ppg_energy = round(np.sum(window_data['PPG'] ** 2), 6)

        # Frequency-domain features (FFT)
        ppg_fft = fft(window_data['PPG'].values)
        fft_freq = fftfreq(len(window_data), 1 / fs)
        fft_amp = np.abs(ppg_fft)

        # Filter positive frequencies only
        positive_mask = fft_freq > 0
        freq_pos = fft_freq[positive_mask]
        amp_pos = fft_amp[positive_mask]

        fre_mean = round(np.mean(freq_pos * amp_pos), 6) if len(freq_pos) > 0 else 0
        max_fre = round(freq_pos[np.argmax(amp_pos)] if len(amp_pos) > 0 else 0, 6)
        max_fre_amp = round(np.max(amp_pos) if len(amp_pos) > 0 else 0, 6)
        dc_component = round(np.mean(window_data['PPG']), 6)  # DC component (baseline)

        # Signal Quality Index (SQI) for window
        sqi_slice = sqi_df[(sqi_df['sqi_index'] >= i) & (sqi_df['sqi_index'] <= i + window_samples)]['sqi']
        ppgSQI = round(np.mean(sqi_slice.dropna()) * 100, 2) if not sqi_slice.empty else 0

        # Perfusion Index (PI) = AC/DC (AC: peak-to-peak amplitude, DC: baseline)
        ppg_peak = np.max(window_data['PPG'])
        ppg_trough = np.min(window_data['PPG'])
        ac_amp = ppg_peak - ppg_trough
        pi = round((ac_amp / dc_component) * 100 if dc_component != 0 else 0, 6)

        # Compile features
        features = {
            'Window_Start': i,
            'Window_End': i + window_samples,
            f'{signal_type}_Mean': ppg_mean,
            f'{signal_type}_Var': ppg_var,
            f'{signal_type}_Skewness': ppg_skew,
            f'{signal_type}_Kurtosis': ppg_kurt,
            f'{signal_type}_Energy': ppg_energy,
            f'{signal_type}_Freq_Mean': fre_mean,
            f'{signal_type}_Max_Freq': max_fre,
            f'{signal_type}_Max_Freq_Amp': max_fre_amp,
            f'{signal_type}_DC': dc_component,
            f'{signal_type}_SQI': ppgSQI,
            f'{signal_type}_PI': pi
        }
        feature_list.append(features)

    return pd.DataFrame(feature_list)


# ===================== 4. Feature Saving and Merging =====================
def save_features(file_name, ir_data_path, red_data_path, spo2_data_path, fs=200, window_size=8):
    """
    End-to-end feature extraction: Process IR/Red channels → Merge features → Calculate SpO2/R-value
    Parameters:
        file_name (str): Subject identifier
        ir_data_path/red_data_path (str): IR/Red channel signal paths
        spo2_data_path (str): Ground truth SpO2 data path
        window_size (int): Feature extraction window size (8 seconds default)
    Returns:
        pd.DataFrame: Final merged feature dataframe (IR + Red + SpO2)
    """
    # Process IR channel
    ir_signal, ir_fiducials, ir_sqi = ppg_example(
        data_path=ir_data_path, fs=fs, signal_type='IR',
        window_size=window_size, filtering=True
    )
    # Process Red channel
    red_signal, red_fiducials, red_sqi = ppg_example(
        data_path=red_data_path, fs=fs, signal_type='Red',
        window_size=window_size, filtering=True
    )

    # Create timestamp dataframes for feature extraction
    ir_fea_data = pd.DataFrame({
        'TimeStamp': range(len(ir_signal.ppg)),
        'PPG': ir_signal.ppg
    }) if ir_signal is not None else pd.DataFrame()

    red_fea_data = pd.DataFrame({
        'TimeStamp': range(len(red_signal.ppg)),
        'PPG': red_signal.ppg
    }) if red_signal is not None else pd.DataFrame()

    # Extract features for both channels
    signal_length = min(len(ir_fea_data), len(red_fea_data)) if ir_fea_data.empty == False else 0
    ir_features = pro_features(
        ir_fea_data, fs, window_size, 0, signal_length, ir_sqi, 'IR'
    )
    red_features = pro_features(
        red_fea_data, fs, window_size, 0, signal_length, red_sqi, 'Red'
    )

    # Merge IR/Red features (align by window)
    merged_features = pd.merge(
        ir_features, red_features,
        on=['Window_Start', 'Window_End'],
        how='inner'  # Keep only overlapping windows
    )

    # Calculate R-value (Red_PI / IR_PI)
    merged_features['R_Value'] = round(
        merged_features['Red_PI'] / (merged_features['IR_PI'] + 1e-8), 6  # Avoid division by zero
    )

    # Load ground truth SpO2 and merge
    if os.path.exists(spo2_data_path):
        spo2_data = pd.read_csv(spo2_data_path)
        merged_features = pd.merge(
            merged_features, spo2_data[['Window_Start', 'SpO2']],
            on='Window_Start', how='left'
        )
    else:
        merged_features['SpO2'] = np.nan
        print(f"Warning: SpO2 data not found - {spo2_data_path}")

    # Save final features to CSV
    output_path = os.path.join('PPG_Features', f'{file_name}_features.csv')
    os.makedirs('PPG_Features', exist_ok=True)
    merged_features.to_csv(output_path, index=False)
    print(f"Successfully saved features to: {output_path}")

    return merged_features


# ===================== 5. Main Execution =====================
if __name__ == "__main__":
    # Example usage (replace with your data paths)
    root_dir = os.path.dirname(os.path.abspath(__file__))  # Project root directory
    subject_id = "subject_001"

    # Define file paths (relative paths for cross-environment compatibility)
    ir_path = os.path.join(root_dir, f"raw_data/{subject_id}_ir.txt")
    red_path = os.path.join(root_dir, f"raw_data/{subject_id}_red.txt")
    spo2_path = os.path.join(root_dir, f"ground_truth/{subject_id}_spo2.csv")

    # Run end-to-end preprocessing and feature extraction
    final_features = save_features(
        file_name=subject_id,
        ir_data_path=ir_path,
        red_data_path=red_path,
        spo2_data_path=spo2_path,
        fs=200,
        window_size=8
    )

    # Print feature summary
    print(f"\nFeature extraction completed for {subject_id}")
    print(f"Total windows processed: {len(final_features)}")
    print(f"Feature columns: {list(final_features.columns)}")