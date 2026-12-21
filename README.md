# FUT-Applications

Core analysis and deep learning code for the manuscript:
**"A High-resolution Flexible Ultrasound Transducer Patch for Multimodal Physiological Sensing and Decoding"**

## Overview

This repository provides the core Python scripts supporting the two primary physiological sensing and human-machine interaction (HMI) applications demonstrated with the flexible ultrasound transducer (FUT) patch:

1. **Carotid Artery Diameter Tracking (`vessel_diameter_tracking.py`)**: Interactive vessel-wall alignment, rotation-aligned rectangular ROI mean filtering, dual-wall peak detection (`scipy.signal.find_peaks`), real-time diameter waveform visualization (`PyQt5` / `pyqtgraph`), and MATLAB (`.mat`) export.
2. **Hand Gesture Recognition (`train_model.py`)**: Subject-specific transfer learning pipeline based on `MobileNetV3-Large` with CLAHE contrast enhancement and data augmentation, structured for independent round-level dataset partitioning.

## Note

Hardware-specific control and real-time data-streaming interfaces for the ultrasound acquisition platform have been removed due to third-party proprietary restrictions. While the core algorithmic methods are identical to those used in the experiments, the released scripts have been refactored for standalone offline execution and therefore contain minor implementation differences relative to the live-acquisition code.

## Requirements

The scripts were developed and tested in a Python 3 environment (e.g., Anaconda Python 3.12 on Windows with an NVIDIA GPU). Key dependencies include:

- `numpy`
- `scipy`
- `opencv-python`
- `pillow`
- `PyQt5`
- `pyqtgraph`
- `torch`
- `torchvision`
