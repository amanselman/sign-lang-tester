# Live Sign Language Translator

An early-stage computer vision prototype designed to bridge everyday communication barriers for Deaf and Hard-of-Hearing (DHH) individuals by translating hand gestures into real-time text.

## Overview
Built as part of the Millennium Fellowship (advancing UN SDG 10: Reduced Inequalities and SDG 4: Quality Education), this repository houses the initial hand-tracking pipeline and dataset collection framework. The goal is to keep inference lightweight enough to run on standard laptops and affordable edge hardware like a Raspberry Pi.

## Tech Stack
* **Python 3**
* **OpenCV** – real-time webcam capture and frame preprocessing
* **MediaPipe** – 21-point 3D hand-landmark extraction
* **NumPy & scikit-learn** – feature normalization and gesture classification

## Current Status (Prototype Phase)
* [x] Real-time hand landmark detection pipeline
* [x] Landmark coordinate normalization for camera-distance invariance
* [ ] Expanding training dataset across 20–30 foundational signs
* [ ] Text-to-speech output integration and Raspberry Pi deployment

## Quick Start
1. Install dependencies:
   ```bash
   pip install -r requirements.txt
