# Fetal Head Measurement Using Landmark-Based and Segmentation-Based Approaches

This repository contains implementations of **landmark-based** and **segmentation-based** approaches for fetal head measurement in ultrasound or medical images using deep learning.

---

## Table of Contents
- [Overview](#overview)
- [Project Structure](#project-structure)
- [Landmark-Based Approach](#landmark-based-approach)
- [Segmentation-Based Approach](#segmentation-based-approach)
- [Installation](#installation)
- [Usage](#usage)
- [Dependencies](#dependencies)
- [Results](#results)
- [License](#license)

---

## Overview

Fetal head measurement is an essential step in assessing fetal growth and health. This project explores two common approaches:

1. **Landmark-Based Approach:** Detects specific anatomical landmarks on the fetal head and calculates measurements such as biparietal diameter (BPD) or head circumference (HC).  
2. **Segmentation-Based Approach:** Segments the fetal head region from the ultrasound image and derives measurements directly from the segmented mask.

Both approaches are implemented using **Python**, **PyTorch**, and **OpenCV**.

---

## Project Structure
Fetal-Head-Measurement/
│
├─ PART-A [Landmark detection based approach]
├─ PART-B [Segmentation-based approach] 
└─ README.md

---

## Landmark-Based Approach

**Overview:**  
- Detects key landmarks on the fetal head.  
- Calculates head measurements based on detected landmarks.  
- Uses CNN-based regression models for predicting landmark coordinates.  

**Key Steps:**  
1. Load images and landmark coordinates from CSV.  
2. Preprocess images (resize, normalize, augmentation).  
3. Train a CNN model to predict (x, y) coordinates of each landmark.  
4. Visualize predicted landmarks on images.  

**Output:**  
- Predicted landmarks  
- Calculated fetal head measurements (BPD, HC, etc.)

---

## Segmentation-Based Approach

**Overview:**  
- Segments the fetal head region using semantic segmentation.  
- Measures head dimensions from the segmented mask.  

**Key Steps:**  
1. Load images and segmentation masks.  
2. Preprocess images (resize, normalize, augmentation).  
3. Train a U-Net or similar segmentation model.  
4. Apply post-processing to extract head region and compute measurements.  

**Output:**  
- Segmented head masks  
- Calculated fetal head measurements (BPD, HC, etc.)

---

## Installation

Clone this repository:

```bash
git clone https://github.com/utsavsm-21/Fetal-Head-Measurement.git
cd Fetal-Head-Measurement


