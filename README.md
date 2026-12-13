# Multi-Region Directional Vehicle Counter

A computer vision pipeline for tracking and counting vehicles across multiple custom polygon zones with directional flow detection (`IN`/`OUT`). Built on **Ultralytics YOLOv11**, **OpenCV**, **Supervision**, and **Shapely**.

## Features

- **Multi-Zone Polygon Counting:** Define multiple distinct regions of interest (e.g., individual highway lanes) with automatic coordinate scaling across different video resolutions.
- **Directional Flow Logic:** Tracks object centroids across consecutive frames to determine movement direction (top-to-bottom vs. bottom-to-top) before incrementing `IN` and `OUT` counters.
- **Per-Class Vehicle Breakdown:** Separately tracks and displays counts by vehicle class (configured by default for COCO classes `2: Car` and `7: Truck`).
- **Visual Overlays:** Renders semi-transparent colored polygon zones, bounding boxes, zone-specific totals, and a live HUD counter using Supervision and OpenCV.

## Prerequisites & Installation

Ensure you have Python 3.8+ installed, then install the required dependencies:

```bash
pip install ultralytics opencv-python supervision shapely torch numpy
