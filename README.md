# 🛣️ RoadGuard AI — Automated Road Damage & Pothole Inspection

**Live Web App:** [https://road-guardai.streamlit.app/](https://road-guardai.streamlit.app/)

RoadGuard AI is a lightweight computer vision web application built with **YOLOv8**, **OpenCV**, and **Streamlit** to detect road potholes, grade defect severity, pin GPS coordinates, and generate exportable inspection logs from recorded road clips, dashcam videos, and road photos.

---

## Key Features

- **Multi-Mode Road Inspection**
  - **Video Recorder:** Record road clips directly in the browser (up to 60 seconds on the current hosting tier) with immediate download and inspection.
  - **Video Upload:** Process `.mp4`, `.avi`, `.mov`, and `.webm` dashcam footage with sampled frame previews and timestamped event logs.
  - **Photo Upload:** Inspect single road photos (`JPG`, `PNG`, `WEBP`) with EXIF GPS extraction.
- **Automated Severity Grading**
  - Computes bounding-box area ratios relative to total frame dimensions and classifies each frame as **None**, **Minor** (`< 2%`), **Moderate** (`2% – 7%`), or **Severe** (`> 7%`).
- **Voice Hazard Alerts**
  - Optional browser speech synthesis (`Mute Voice Alerts` toggle) announces detected potholes and their severity level.
- **Spatio-Temporal Dashcam Deduplication**
  - Prevents duplicate logging of the same pothole across consecutive video frames using configurable **Log Cooldown (sec)** and **Haversine Minimum Distance (m)** thresholds.
- **Detection-Only Cloud Archiving & Exportable Reports**
  - Optionally archives only frames containing detected potholes (capped per session) to Cloudinary for future dataset curation without storing full raw videos, and exports **CSV** inspection logs with direct Google Maps links.

---

## Location Attribution & Coordinate Estimation

RoadGuard AI assigns coordinates to logged events based on the available input metadata:

- **Photo EXIF GPS:** When an uploaded photo contains embedded GPS metadata, those exact coordinates are extracted and used.
- **Device / Manual Pin:** When browser geolocation is permitted, the app syncs the active device coordinates; otherwise, it uses the latitude and longitude configured in the sidebar.
- **Video Coordinate Estimation (Important Assumption):** Standard uploaded or browser-recorded video files in this pipeline do not carry per-frame GPS telemetry streams. During video analysis, RoadGuard AI estimates forward progression along a route by stepping coordinates outward from the starting pin assuming a constant travel speed of **11.1 m/s (~40 km/h)** based on elapsed video time (`frame_index / fps`). Video coordinates in exported CSVs should therefore be treated as **estimated route positions**, not direct per-frame GPS measurements.

---

## Model Iteration & Real-World Domain Adaptation

During testing on wet and water-filled road surfaces—common on Nigerian roads during rainy seasons—the baseline detector missed reflective, muddy water-filled potholes due to texture and contrast shift.

- **v1 (`roadguard_v1`):** Baseline YOLOv8n trained on 1,685 dry/asphalt pothole images (`imgsz=416`, `mAP50: 0.822`).
- **v2 (`roadguard_v2`):** Increased input resolution to `imgsz=512` and expanded training epochs (`mAP50: 0.8745`, `Precision: 0.838`, `Recall: 0.774`).
- **v3 (`roadguard_v3` — Deployed):** Merged 665 additional verified class-0 road defect pairs (`2,350` total training images) with enhanced HSV contrast/brightness augmentation, raising detections on multi-puddle wet road benchmarks from `9` to `13` while maintaining high-confidence detection on water-filled potholes.

---

## Project Structure

```text
roadguard-ai/
├── app.py               # Streamlit web application & inference pipeline
├── weights/
│   └── best.pt          # Fine-tuned YOLOv8n pothole detection weights (v3)
├── requirements.txt     # Python dependencies (streamlit, ultralytics, opencv-python-headless, pandas, numpy)
├── packages.txt         # Linux system libraries for OpenCV (libgl1, libglib2.0-0)
└── README.md            # Project documentation
