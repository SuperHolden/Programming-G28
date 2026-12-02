# Programming-G28

## Heart Rate Estimation Using Optical Sensors and Camera-Based Signal Processing

## Overview

This project is part of the MPHY0058 Group Coursework (Group 28).
It explores heart rate estimation using Python-based signal and image processing techniques.

## Team Members & GitHub Usernames

| Team Member | GitHub Username | Primary Focus |
|---|---|---|
| Holden Liu | `SuperHolden` | Part A (Task 1.1), Report Writing |
| Hoting Zeng | `T1ng-H` | Overall Code Validation, Report Revisions |
| Jiawen Chai | `jiawen-chai` | Part B (Task 2.1), Report Writing |
| Xin Fang | `ReneeXinFang` | Part A (Task 1.2), Report Writing |
| Xintong Chen | `CXT886` | Part B (Task 2.2), Report Writing |

## Project Structure

- **Part A (`Part A.ipynb`):** Heart rate estimation from optical sensor data (`data/heart_beat_signal.csv`) using signal processing, FFT, and validation checks.
- **Part B (`Part B.ipynb`):** Heart rate estimation from fingertip video recordings (`data/video_of_finger.MOV`) using grayscale signal extraction, linear detrending, frequency analysis, and validation checks.
- **Validation (`validate_results.py`):** Standalone NumPy script verifying data integrity, FFT frequency resolution, Hann-window sensitivity, time-domain IBI cross-checks, 20 s sliding-window stability, notebook syntax, and generated figures.
- **Dependencies (`requirements.txt`):** Required Python libraries for reproducing the notebooks.
- **Report (`Report Edition *.pdf`):** Detailed methodology, results, discussion and team contributions.

## How to Run

1. Install the required Python libraries:
   ```bash
   pip install -r requirements.txt
   ```
   *(If `data/video_of_finger.MOV` is a Git LFS pointer, run `git lfs pull` first.)*
2. Open `Part A.ipynb` and `Part B.ipynb` in VS Code or Jupyter Notebook and run all cells sequentially.
3. Run the standalone validation check (requires only `numpy`):
   ```bash
   python validate_results.py
   ```

## Verified Results Summary

| Metric | Part A (Optical Sensor) | Part B (Fingertip Video) |
|---|---:|---:|
| Samples / Frames | 913 | 1,852 |
| Duration | 30.43 s | 61.78 s |
| Sampling Frequency | 29.970 Hz | 29.978 Hz |
| FFT Bin Spacing | 0.0328 Hz (1.97 BPM) | 0.0162 Hz (0.97 BPM) |
| **Estimated Heart Rate (FFT)** | **55.15 BPM** | **71.87 BPM** |
| Hann-Windowed FFT Cross-Check | 55.15 BPM | 71.87 BPM |
| Time-Domain Median-IBI Cross-Check | 54.50 BPM (28 peaks) | 71.95 BPM (75 peaks) |

## Documentation

Please refer to the report for further details, literature references, and the full Category 2 AI usage disclosure.
