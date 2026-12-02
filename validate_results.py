"""Overall Code Validation for MPHY0058 Group 28 Coursework.

Independently validates the Part A (optical sensor) and Part B (fingertip video)
datasets, reproduces the FFT heart-rate estimates, checks frequency resolution,
spectral leakage (Hann window), time-domain inter-beat interval (IBI) agreement,
sliding-window stability, notebook syntax, and required repository outputs.

Usage:
    python validate_results.py
"""

from __future__ import annotations

import ast
import csv
import json
from pathlib import Path
from typing import Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent
DATA_DIR = REPO_ROOT / "data"
FIGURES_DIR = REPO_ROOT / "figures"

EXPECTED_FIGURES = [
    "A_Original_Signal.png",
    "A_Processed_Signal.png",
    "A_Frequency_Spectrum.png",
    "B_Original_Signal.png",
    "B_Processed_Signal.png",
    "B_Detrended_Signal.png",
    "B_Frequency_Spectrum.png",
]


def load_part_a_csv(path: Path) -> Tuple[np.ndarray, np.ndarray]:
    """Load the headerless 2-column optical sensor CSV as float NumPy arrays."""
    rows = []
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        for row in csv.reader(handle):
            if not row:
                continue
            if len(row) != 2:
                raise ValueError(f"Expected 2 columns in {path.name}, got {len(row)}")
            rows.append((float(row[0]), float(row[1])))
    data = np.asarray(rows, dtype=float)
    return data[:, 0], data[:, 1]


def load_part_b_csv(
    path: Path,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load exported Part B video signal table from data/video_signal.csv."""
    time_vals, raw_vals, proc_vals, detr_vals = [], [], [], []
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        required = {
            "Time (s)",
            "Mean Grayscale Value",
            "Processed Signal",
            "Detrended Signal",
        }
        if not required.issubset(set(reader.fieldnames or [])):
            raise ValueError(f"Missing expected columns in {path.name}: {reader.fieldnames}")
        for row in reader:
            time_vals.append(float(row["Time (s)"]))
            raw_vals.append(float(row["Mean Grayscale Value"]))
            proc_vals.append(float(row["Processed Signal"]))
            detr_vals.append(float(row["Detrended Signal"]))
    return (
        np.asarray(time_vals, dtype=float),
        np.asarray(raw_vals, dtype=float),
        np.asarray(proc_vals, dtype=float),
        np.asarray(detr_vals, dtype=float),
    )


def estimate_hr_fft(
    signal: np.ndarray,
    dt: float,
    f_min: float = 0.5,
    f_max: float = 4.0,
    use_hann: bool = False,
) -> Tuple[float, float]:
    """Estimate dominant frequency (Hz) and heart rate (BPM) via real FFT."""
    centred = signal - np.mean(signal)
    if use_hann:
        centred = centred * np.hanning(len(centred))
    freqs = np.fft.rfftfreq(len(centred), d=dt)
    magnitude = np.abs(np.fft.rfft(centred))
    mask = (freqs >= f_min) & (freqs <= f_max)
    sub_freqs = freqs[mask]
    sub_mag = magnitude[mask]
    dominant_freq = float(sub_freqs[int(np.argmax(sub_mag))])
    return dominant_freq, dominant_freq * 60.0


def estimate_hr_time_domain(
    time_s: np.ndarray,
    signal: np.ndarray,
    min_peak_distance_s: float = 0.45,
) -> Tuple[int, float, float, float]:
    """Independent time-domain cross-check using smoothed local-peak IBIs."""
    dt = float(np.mean(np.diff(time_s)))
    smooth_len = max(3, int(round(0.15 / dt)) | 1)
    kernel = np.ones(smooth_len, dtype=float) / smooth_len
    smoothed = np.convolve(signal - np.mean(signal), kernel, mode="same")

    threshold = 0.25 * float(np.std(smoothed))
    candidates = [
        i
        for i in range(1, len(smoothed) - 1)
        if smoothed[i] > smoothed[i - 1]
        and smoothed[i] >= smoothed[i + 1]
        and smoothed[i] > threshold
    ]

    min_samples = int(round(min_peak_distance_s / dt))
    peaks = []
    for idx in candidates:
        if not peaks or (idx - peaks[-1]) >= min_samples:
            peaks.append(idx)
        elif smoothed[idx] > smoothed[peaks[-1]]:
            peaks[-1] = idx

    if len(peaks) < 2:
        raise ValueError("Insufficient peaks detected for time-domain cross-check.")

    ibis = np.diff(time_s[peaks])
    hr_median = 60.0 / float(np.median(ibis))
    hr_mean = 60.0 / float(np.mean(ibis))
    return len(peaks), hr_median, hr_mean, float(np.std(ibis))


def validate_part_a() -> None:
    """Validate Part A optical sensor data integrity and heart-rate estimates."""
    csv_path = DATA_DIR / "heart_beat_signal.csv"
    assert csv_path.exists(), f"Missing {csv_path}"

    time_s, signal = load_part_a_csv(csv_path)
    assert len(time_s) == 913, f"Expected 913 samples, got {len(time_s)}"
    assert not np.isnan(time_s).any() and not np.isnan(signal).any(), "NaN values found in Part A"

    dts = np.diff(time_s)
    assert np.all(dts > 0), "Part A timestamps are not strictly increasing"

    dt_mean = float(np.mean(dts))
    fs = 1.0 / dt_mean
    df = fs / len(signal)
    bpm_res = df * 60.0

    f_dom, hr_fft = estimate_hr_fft(signal, dt_mean, use_hann=False)
    f_hann, hr_hann = estimate_hr_fft(signal, dt_mean, use_hann=True)
    n_peaks, hr_med_ibi, hr_mean_ibi, ibi_std = estimate_hr_time_domain(time_s, signal)

    assert abs(hr_fft - 55.15) < 0.05, f"Unexpected Part A FFT HR: {hr_fft:.2f}"
    assert abs(hr_hann - hr_fft) <= bpm_res, "Hann-window FFT diverged from unwindowed FFT"
    assert abs(hr_med_ibi - hr_fft) <= 2.0 * bpm_res, "Time-domain IBI diverged from FFT"

    print("[PASS] Part A — Optical Sensor Validation")
    print(f"  Samples: {len(signal)} | Duration: {time_s[-1] - time_s[0]:.3f} s | NaNs: 0")
    print(
        f"  Sampling dt: mean={dt_mean:.6f} s, min={dts.min():.6f} s, "
        f"max={dts.max():.6f} s, std={dts.std():.2e} s (fs={fs:.3f} Hz)"
    )
    print(f"  FFT bin resolution: {df:.4f} Hz ({bpm_res:.2f} BPM)")
    print(f"  FFT HR: {hr_fft:.2f} BPM ({f_dom:.3f} Hz) | Hann-FFT HR: {hr_hann:.2f} BPM ({f_hann:.3f} Hz)")
    print(
        f"  Time-domain cross-check: {n_peaks} peaks, median-IBI={hr_med_ibi:.2f} BPM, "
        f"mean-IBI={hr_mean_ibi:.2f} BPM (IBI std={ibi_std:.3f} s)"
    )


def validate_part_b() -> None:
    """Validate Part B exported video signal integrity, FFT stability, and IBI check."""
    csv_path = DATA_DIR / "video_signal.csv"
    assert csv_path.exists(), f"Missing {csv_path}"

    time_s, raw_gray, proc_sig, detr_sig = load_part_b_csv(csv_path)
    assert len(time_s) == 1852, f"Expected 1852 frames, got {len(time_s)}"
    for arr_name, arr in [
        ("time", time_s),
        ("raw_gray", raw_gray),
        ("processed", proc_sig),
        ("detrended", detr_sig),
    ]:
        assert not np.isnan(arr).any() and not np.isinf(arr).any(), f"Invalid values in Part B {arr_name}"

    assert float(raw_gray.min()) > 0.0 and float(raw_gray.max()) < 255.0, "Grayscale saturation detected"

    dt = float(np.mean(np.diff(time_s)))
    fs = 1.0 / dt
    df = fs / len(detr_sig)
    bpm_res = df * 60.0

    f_detr, hr_detr = estimate_hr_fft(detr_sig, dt, use_hann=False)
    f_before, hr_before = estimate_hr_fft(proc_sig, dt, use_hann=False)
    f_hann, hr_hann = estimate_hr_fft(detr_sig, dt, use_hann=True)
    n_peaks, hr_med_ibi, hr_mean_ibi, ibi_std = estimate_hr_time_domain(time_s, detr_sig)

    assert abs(hr_detr - 71.87) < 0.05, f"Unexpected Part B FFT HR: {hr_detr:.2f}"
    assert abs(hr_detr - hr_before) < 1e-6, "Detrending changed Part B peak unexpectedly"
    assert abs(hr_hann - hr_detr) <= bpm_res, "Hann-window FFT diverged in Part B"
    assert abs(hr_med_ibi - hr_detr) <= 2.0 * bpm_res, "Time-domain IBI diverged in Part B"

    seg_len = int(round(20.0 * fs))
    seg_hrs = []
    for seg_idx, start in enumerate(range(0, len(detr_sig) - seg_len + 1, seg_len), start=1):
        seg_f, seg_hr = estimate_hr_fft(detr_sig[start : start + seg_len], dt, use_hann=True)
        seg_hrs.append((seg_idx, time_s[start], time_s[start + seg_len - 1], seg_f, seg_hr))

    print("\n[PASS] Part B — Fingertip Video Validation")
    print(
        f"  Frames: {len(raw_gray)} | Duration: {len(raw_gray) / fs:.2f} s | "
        f"Grayscale range: [{raw_gray.min():.2f}, {raw_gray.max():.2f}] (no clipping)"
    )
    print(f"  Sampling frequency: {fs:.3f} Hz | Sampling interval: {dt:.5f} s")
    print(f"  FFT bin resolution: {df:.4f} Hz ({bpm_res:.2f} BPM)")
    print(
        f"  FFT HR (detrended): {hr_detr:.2f} BPM ({f_detr:.3f} Hz) | "
        f"Before detrending: {hr_before:.2f} BPM (diff={abs(hr_detr - hr_before):.2f} BPM) | "
        f"Hann-FFT: {hr_hann:.2f} BPM ({f_hann:.3f} Hz)"
    )
    print(
        f"  Time-domain cross-check: {n_peaks} peaks, median-IBI={hr_med_ibi:.2f} BPM, "
        f"mean-IBI={hr_mean_ibi:.2f} BPM (IBI std={ibi_std:.3f} s)"
    )
    for seg_idx, t0, t1, seg_f, seg_hr in seg_hrs:
        print(f"  20s Window {seg_idx} ({t0:.1f}-{t1:.1f} s): {seg_hr:.2f} BPM ({seg_f:.3f} Hz)")


def validate_notebooks_and_assets() -> None:
    """Validate notebook JSON structure, Python cell syntax, and required outputs."""
    for nb_name in ["Part A.ipynb", "Part B.ipynb"]:
        nb_path = REPO_ROOT / nb_name
        assert nb_path.exists(), f"Missing {nb_name}"
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        code_cells = 0
        for idx, cell in enumerate(nb.get("cells", [])):
            if cell.get("cell_type") != "code":
                continue
            code_cells += 1
            lines = [
                line for line in cell.get("source", []) if not line.lstrip().startswith("%")
            ]
            ast.parse("".join(lines), filename=f"{nb_name}:cell_{idx}")
        print(f"\n[PASS] Notebook syntax check: {nb_name} ({code_cells} code cells valid)")

    missing_figs = [f for f in EXPECTED_FIGURES if not (FIGURES_DIR / f).exists()]
    assert not missing_figs, f"Missing expected figures: {missing_figs}"
    print(f"[PASS] Figures check: all {len(EXPECTED_FIGURES)} figures present in figures/")


def main() -> None:
    validate_part_a()
    validate_part_b()
    validate_notebooks_and_assets()
    print("\nAll Group 28 validation checks passed.")


if __name__ == "__main__":
    main()
