# Programming-G28

## Heart Rate Estimation Using Optical Sensors and Camera-Based Signal Processing

## Overview

This project is for the MPHY0058 Group Coursework (Group 28).
It estimates heart rate in Python from an optical sensor CSV file and a fingertip video recording.

## Team Members

| Name | GitHub Username | Focus |
|---|---|---|
| Holden Liu | SuperHolden | Part A (Task 1.1), Report Writing |
| Hoting Zeng | T1ng-H | Overall Code Validation, Report Revisions |
| Jiawen Chai | jiawen-chai | Part B (Task 2.1), Report Writing |
| Xin Fang | ReneeXinFang | Part A (Task 1.2), Report Writing |
| Xintong Chen | CXT886 | Part B (Task 2.2), Report Writing |

## Project Structure

- `Part A.ipynb`: Optical sensor loading, plotting, FFT heart-rate calculation and validation checks.
- `Part B.ipynb`: Fingertip video grayscale extraction, detrending, FFT heart-rate calculation and validation checks.
- `validate_results.py`: Script to check CSV values, FFT/Hann/IBI results, 20 s segment consistency, notebook syntax and saved figures.
- `requirements.txt`: Required Python packages.
- `data/`: Input CSV/MOV files (`video_of_finger.MOV` tracked with Git LFS) and exported `video_signal.csv`.
- `figures/`: Saved plots from Parts A and B.
- `Report Edition *.pdf`: Coursework report drafts.

## How to Run

1. Install packages:
   ```bash
   pip install -r requirements.txt
   ```
   If `data/video_of_finger.MOV` is only a Git LFS pointer, run `git lfs pull`.
2. Open `Part A.ipynb` and `Part B.ipynb` in VS Code or Jupyter and run all cells in order.
3. Run the validation script (needs `numpy`):
   ```bash
   python validate_results.py
   ```

## Results Summary

- **Part A (Optical Sensor):** 913 samples, 30.43 s, 29.970 Hz -> **55.15 BPM** (Hann FFT: 55.15 BPM, median-IBI check: 54.50 BPM)
- **Part B (Fingertip Video):** 1,852 frames, 61.78 s, 29.978 Hz -> **71.87 BPM** (Hann FFT: 71.87 BPM, median-IBI check: 71.95 BPM)

## Documentation

See the report PDF for full methods, discussion, references, and the Category 2 AI declaration.
