"""Check Part A/B data, heart-rate estimates, notebook syntax, and figures."""

import ast
import csv
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
FIGS = ROOT / "figures"

FIGURES = [
    "A_Original_Signal.png",
    "A_Processed_Signal.png",
    "A_Frequency_Spectrum.png",
    "B_Original_Signal.png",
    "B_Processed_Signal.png",
    "B_Detrended_Signal.png",
    "B_Frequency_Spectrum.png",
]


def read_part_a(path):
    rows = []
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        for row in csv.reader(f):
            if row:
                rows.append((float(row[0]), float(row[1])))
    arr = np.array(rows, dtype=float)
    return arr[:, 0], arr[:, 1]


def read_part_b(path):
    t, raw, proc, detr = [], [], [], []
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            t.append(float(row["Time (s)"]))
            raw.append(float(row["Mean Grayscale Value"]))
            proc.append(float(row["Processed Signal"]))
            detr.append(float(row["Detrended Signal"]))
    return np.array(t), np.array(raw), np.array(proc), np.array(detr)


def fft_heart_rate(sig, dt, fmin=0.5, fmax=4.0, hann=False):
    x = sig - np.mean(sig)
    if hann:
        x = x * np.hanning(len(x))
    freqs = np.fft.rfftfreq(len(x), d=dt)
    mag = np.abs(np.fft.rfft(x))
    mask = (freqs >= fmin) & (freqs <= fmax)
    f_dom = float(freqs[mask][np.argmax(mag[mask])])
    return f_dom, f_dom * 60.0


def ibi_heart_rate(t, sig, min_gap=0.45):
    dt = float(np.mean(np.diff(t)))
    win = max(3, int(round(0.15 / dt)) | 1)
    smooth = np.convolve(sig - np.mean(sig), np.ones(win) / win, mode="same")
    thresh = 0.25 * float(np.std(smooth))

    cand = [
        i for i in range(1, len(smooth) - 1)
        if smooth[i] > smooth[i - 1] and smooth[i] >= smooth[i + 1] and smooth[i] > thresh
    ]
    min_dist = int(round(min_gap / dt))
    peaks = []
    for idx in cand:
        if not peaks or idx - peaks[-1] >= min_dist:
            peaks.append(idx)
        elif smooth[idx] > smooth[peaks[-1]]:
            peaks[-1] = idx

    ibis = np.diff(t[peaks])
    return len(peaks), 60.0 / float(np.median(ibis)), 60.0 / float(np.mean(ibis)), float(np.std(ibis))


def check_part_a():
    t, sig = read_part_a(DATA / "heart_beat_signal.csv")
    assert len(t) == 913
    assert np.isfinite(t).all() and np.isfinite(sig).all()
    dts = np.diff(t)
    assert np.all(dts > 0)

    dt = float(np.mean(dts))
    fs = 1.0 / dt
    df = fs / len(sig)
    bpm_step = df * 60.0

    f_dom, hr = fft_heart_rate(sig, dt, hann=False)
    f_hann, hr_hann = fft_heart_rate(sig, dt, hann=True)
    n_peaks, hr_med, hr_mean, ibi_sd = ibi_heart_rate(t, sig)

    assert abs(hr - 55.15) < 0.05
    assert abs(hr_hann - hr) <= bpm_step
    assert abs(hr_med - hr) <= 2.0 * bpm_step

    print("Part A OK:")
    print(f"  N={len(sig)}, duration={t[-1] - t[0]:.3f} s, fs={fs:.3f} Hz, dt std={dts.std():.2e} s")
    print(f"  FFT bin spacing: {df:.4f} Hz ({bpm_step:.2f} BPM)")
    print(f"  FFT: {hr:.2f} BPM ({f_dom:.3f} Hz) | Hann FFT: {hr_hann:.2f} BPM ({f_hann:.3f} Hz)")
    print(f"  IBI check: {n_peaks} peaks, median={hr_med:.2f} BPM, mean={hr_mean:.2f} BPM (sd={ibi_sd:.3f} s)")


def check_part_b():
    t, raw, proc, detr = read_part_b(DATA / "video_signal.csv")
    assert len(t) == 1852
    for arr in (t, raw, proc, detr):
        assert np.isfinite(arr).all()
    assert raw.min() > 0 and raw.max() < 255

    dt = float(np.mean(np.diff(t)))
    assert dt > 0
    fs = 1.0 / dt
    df = fs / len(detr)
    bpm_step = df * 60.0

    f_dom, hr = fft_heart_rate(detr, dt, hann=False)
    _, hr_before = fft_heart_rate(proc, dt, hann=False)
    f_hann, hr_hann = fft_heart_rate(detr, dt, hann=True)
    n_peaks, hr_med, hr_mean, ibi_sd = ibi_heart_rate(t, detr)

    assert abs(hr - 71.87) < 0.05
    assert abs(hr - hr_before) < 1e-6
    assert abs(hr_hann - hr) <= bpm_step
    assert abs(hr_med - hr) <= 2.0 * bpm_step

    print("\nPart B OK:")
    print(f"  N={len(raw)}, duration={len(raw) / fs:.2f} s, fs={fs:.3f} Hz, dt={dt:.5f} s")
    print(f"  Frame-mean grayscale range: [{raw.min():.2f}, {raw.max():.2f}]")
    print(f"  FFT bin spacing: {df:.4f} Hz ({bpm_step:.2f} BPM)")
    print(f"  FFT: {hr:.2f} BPM ({f_dom:.3f} Hz) | before detrend: {hr_before:.2f} BPM | Hann FFT: {hr_hann:.2f} BPM")
    print(f"  IBI check: {n_peaks} peaks, median={hr_med:.2f} BPM, mean={hr_mean:.2f} BPM (sd={ibi_sd:.3f} s)")

    seg_len = int(round(20.0 * fs))
    for k, start in enumerate(range(0, len(detr) - seg_len + 1, seg_len), 1):
        sf, shr = fft_heart_rate(detr[start:start + seg_len], dt, hann=True)
        print(f"  20s segment {k} ({t[start]:.1f}-{t[start + seg_len - 1]:.1f} s): {shr:.2f} BPM ({sf:.3f} Hz)")


def check_files():
    for name in ("Part A.ipynb", "Part B.ipynb"):
        nb = json.loads((ROOT / name).read_text(encoding="utf-8"))
        count = 0
        for idx, cell in enumerate(nb["cells"]):
            if cell.get("cell_type") == "code":
                count += 1
                code = "".join(l for l in cell["source"] if not l.lstrip().startswith("%"))
                ast.parse(code, filename=f"{name}:cell_{idx}")
        print(f"\nNotebook syntax OK: {name} ({count} code cells)")

    missing = [f for f in FIGURES if not (FIGS / f).exists()]
    assert not missing, f"Missing figures: {missing}"
    print(f"Figures OK: {len(FIGURES)}/{len(FIGURES)} files present")


if __name__ == "__main__":
    check_part_a()
    check_part_b()
    check_files()
    print("\nAll checks passed.")
