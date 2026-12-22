# PHYSIOVISION AI

### Contactless Heart Rate Monitoring Through Facial Video Analysis

PHYSIOVISION AI is a research-oriented remote photoplethysmography (rPPG) system that explores contactless heart rate estimation using facial video. It extracts subtle colour variations from facial regions, processes the resulting signals, and estimates heart rate using signal-processing techniques.

The project investigates how facial region selection and different rPPG algorithms influence heart rate estimation.

## Research Objectives

- Extract physiological signals from facial video.
- Investigate multiple facial regions: forehead, left cheek, and right cheek.
- Implement and compare GREEN, CHROM, and POS methods.
- Assess signal quality and temporal alignment.
- Estimate heart rate from extracted signals.
- Evaluate performance using public rPPG datasets.
- Visualise facial regions, signals, and estimation results.

## System Overview

1. **Video acquisition:** Capture facial video through a webcam or process recorded video.
2. **Face detection:** Detect facial landmarks using MediaPipe Face Landmarker.
3. **Region of interest extraction:** Identify forehead and cheek regions.
4. **Signal extraction:** Extract colour-channel information from selected regions.
5. **Signal processing:** Apply filtering and rPPG methods.
6. **Heart rate estimation:** Analyse processed signals to estimate beats per minute (BPM).
7. **Visualisation:** Display monitoring information and signal-processing results.

## Project Visualisation

### Live System Demonstration

![PHYSIOVISION AI Live Demo](docs/screenshots/PHYSIOVISION_AI_Live_Demo.gif)

*Live demonstration of the PHYSIOVISION AI contactless heart rate monitoring system.*

### Live Facial Monitoring

The live monitoring interface demonstrates facial landmark detection and the extraction of forehead and cheek regions for remote physiological signal analysis.

![PHYSIOVISION AI Live Monitoring](docs/screenshots/Facial_Mesh_Monitor.png)

### Research Evaluation

The research dashboard provides visual comparisons of the implemented rPPG methods across different facial regions.

#### Method Comparison

![Method and Region Comparison](docs/screenshots/method_comparison.png)

#### Evaluation Metrics

**Mean Absolute Error (MAE)**

![MAE Comparison](docs/screenshots/mae_comparison.png)

**Root Mean Square Error (RMSE)**

![RMSE Comparison](docs/screenshots/rmse_comparison.png)

**Pearson Correlation**

![Correlation Comparison](docs/screenshots/correlation_comparison.png)

#### Recording-wise Evaluation

![Recording-wise Evaluation](docs/screenshots/recording_wise_evaluation.png)

#### Dataset Processing Summary

![Dataset Summary](docs/screenshots/dataset_summary.png)

## Methods

The current implementation explores three rPPG approaches:

- **GREEN:** Uses green-channel intensity variations.
- **CHROM:** Uses chrominance-based signal extraction.
- **POS:** Uses plane-orthogonal-to-skin signal extraction.

## Technologies

- Python
- OpenCV
- MediaPipe
- NumPy and SciPy
- Streamlit
- Signal Processing

## Dataset and Evaluation

The project uses the UBFC-rPPG dataset for experimental evaluation.

Evaluation includes:

- Mean Absolute Error (MAE)
- Root Mean Square Error (RMSE)
- Pearson Correlation Coefficient

The experiments investigate differences in estimation performance across facial regions and rPPG methods.

## Current Development Status

PHYSIOVISION AI is an ongoing research prototype.

Implemented components include facial region extraction, multiple rPPG methods, signal-processing pipelines, heart rate estimation, research visualisation, and a live webcam monitoring interface.

Further work includes improving live estimation stability, investigating signal synchronisation, strengthening reference-signal validation, and expanding evaluation across recordings.

## Limitations

Performance may be affected by illumination changes, facial movement, camera quality, and signal noise. The system is a research prototype and is not intended for clinical diagnosis or medical decision-making.

## Future Directions

- Improve robustness under varying lighting conditions.
- Investigate adaptive signal-quality assessment.
- Improve real-time estimation stability.
- Expand experimental validation across datasets.
- Explore further applications in contactless physiological monitoring.

---

**Project:** PHYSIOVISION AI  
**Domain:** Computer Vision | Biomedical Signal Processing | Artificial Intelligence  
**Status:** Ongoing Research Prototype