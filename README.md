# 🛣️ RoadGuard AI — Automated Road Damage & Pothole Inspection

**Live Web App:** [https://road-guardai.streamlit.app/](https://road-guardai.streamlit.app/)

RoadGuard AI is a lightweight computer vision web application built with **YOLOv8**, **OpenCV**, and **Streamlit** to detect road potholes, grade defect severity, pin GPS coordinates, and generate exportable inspection logs from both single road photos and dashcam video clips.

---

## Key Features

- **Multi-Source Road Inspection**
  - **Photo & Camera Mode:** Upload road photos (`JPG`, `PNG`, `WEBP`) or capture directly via device camera.
  - **Dashcam Video Mode:** Process `.mp4`, `.avi`, or `.mov` dashcam footage frame-by-frame with preview snapshots.
- **Automated Severity Grading**
  - Computes bounding-box area ratios relative to total frame dimensions and classifies each frame as **None**, **Minor** (`< 2%`), **Moderate** (`2% – 7%`), or **Severe** (`> 7%`).
- **Location Pinning & Attribution**
  - Automatically reads embedded **Photo EXIF GPS** tags when present, supports **Browser Device GPS** lookup, or falls back transparently to manual sidebar coordinates with direct **Google Maps** links.
- **Spatio-Temporal Dashcam Deduplication**
  - Prevents duplicate logging of the same pothole across consecutive video frames using configurable **Cooldown Time (sec)** and **Haversine Minimum Distance (m)** thresholds.
- **Exportable Maintenance Reports**
  - Generates downloadable **CSV** logs (with defect counts, severity, coordinates, location source, and Google Maps links) and **TXT** inspection summaries.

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
