import io
import math
import os
import tempfile
import cv2
import numpy as np
import pandas as pd
from PIL import ExifTags, Image
import streamlit as st
import streamlit.components.v1 as components
from ultralytics import YOLO

st.set_page_config(
    page_title="RoadGuard AI — Road Damage & Pothole Inspector",
    page_icon="🛣️",
    layout="wide",
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_MODEL_PATH = os.path.join(BASE_DIR, "weights", "best.pt")


@st.cache_resource
def load_detector(model_path: str):
    return YOLO(model_path)


def classify_severity(area_ratio: float) -> str:
    if area_ratio > 0.07:
        return "Severe"
    elif area_ratio >= 0.02:
        return "Moderate"
    return "Minor"


def haversine_meters(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371000.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


def _to_deg(value):
    d = float(value[0])
    m = float(value[1])
    s = float(value[2])
    return d + (m / 60.0) + (s / 3600.0)


def extract_exif_gps(file_bytes: bytes):
    """Return (lat, lon) if GPS tags are embedded in the image, else None."""
    try:
        img = Image.open(io.BytesIO(file_bytes))
        exif = img.getexif()
        if not exif:
            return None
        gps_ifd = exif.get_ifd(ExifTags.IFD.GPSInfo)
        if not gps_ifd:
            return None

        lat_val = gps_ifd.get(2)  # GPSLatitude
        lat_ref = gps_ifd.get(1)  # GPSLatitudeRef
        lon_val = gps_ifd.get(4)  # GPSLongitude
        lon_ref = gps_ifd.get(3)  # GPSLongitudeRef

        if not (lat_val and lat_ref and lon_val and lon_ref):
            return None

        lat = _to_deg(lat_val)
        if str(lat_ref).upper() == "S":
            lat = -lat

        lon = _to_deg(lon_val)
        if str(lon_ref).upper() == "W":
            lon = -lon

        return round(lat, 6), round(lon, 6)
    except Exception:
        return None


def analyze_frame(model: YOLO, frame_bgr: np.ndarray, conf_thresh: float = 0.35):
    results = model.predict(source=frame_bgr, imgsz=512, conf=conf_thresh, verbose=False)
    res = results[0]
    annotated_bgr = res.plot(line_width=2, font_size=1.0)
    annotated_rgb = cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB)

    h, w = res.orig_shape
    frame_area = float(h * w) if (h * w) > 0 else 1.0

    defect_count = len(res.boxes)
    severities = []
    max_area_pct = 0.0
    max_conf = 0.0

    for box in res.boxes:
        x1, y1, x2, y2 = box.xyxy[0].tolist()
        box_area = max(0.0, x2 - x1) * max(0.0, y2 - y1)
        area_ratio = box_area / frame_area
        max_area_pct = max(max_area_pct, area_ratio * 100.0)
        max_conf = max(max_conf, float(box.conf[0].item()))
        severities.append(classify_severity(area_ratio))

    if "Severe" in severities:
        overall_sev = "Severe"
    elif "Moderate" in severities:
        overall_sev = "Moderate"
    elif defect_count > 0:
        overall_sev = "Minor"
    else:
        overall_sev = "None"

    return {
        "annotated_rgb": annotated_rgb,
        "defect_count": defect_count,
        "overall_severity": overall_sev,
        "max_area_pct": round(max_area_pct, 2),
        "confidence": round(max_conf, 3),
    }


def decode_uploaded_image(raw_bytes: bytes):
    file_bytes = np.asarray(bytearray(raw_bytes), dtype=np.uint8)
    return cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)


st.title("🛣️ RoadGuard AI")
st.caption("Road damage & pothole inspection with severity grading, location pinning, and exportable reports.")

model_path = DEFAULT_MODEL_PATH if os.path.exists(DEFAULT_MODEL_PATH) else "yolov8n.pt"
model = load_detector(model_path)

if "gps_lat" not in st.session_state:
    st.session_state.gps_lat = 8.479900
if "gps_lon" not in st.session_state:
    st.session_state.gps_lon = 4.541800

with st.sidebar:
    st.header("Inspection Settings")
    conf_thresh = st.slider("Detection Sensitivity", min_value=0.15, max_value=0.80, value=0.35, step=0.05)

    st.subheader("Location Pin")
    components.html(
        """
        <div style="font-family: sans-serif; font-size: 13px;">
          <button onclick="getLoc()" style="padding: 6px 10px; border-radius: 6px; border: 1px solid #ccc; cursor: pointer;">
            📍 Check Device GPS
          </button>
          <p id="gps-out" style="margin: 6px 0 0 0; color: #888;">Tap to read browser GPS coordinates.</p>
        </div>
        <script>
        function getLoc() {
          const out = document.getElementById("gps-out");
          if (!navigator.geolocation) {
            out.innerText = "GPS not supported in this browser.";
            return;
          }
          out.innerText = "Reading GPS...";
          navigator.geolocation.getCurrentPosition(
            (pos) => {
              const lat = pos.coords.latitude.toFixed(6);
              const lon = pos.coords.longitude.toFixed(6);
              out.innerHTML = `Lat: <b>${lat}</b>, Lon: <b>${lon}</b><br/><small>Enter into fields below if needed.</small>`;
            },
            () => {
              out.innerText = "Location permission denied or unavailable; enter coordinates below.";
            },
            { enableHighAccuracy: true, timeout: 8000 }
          );
        }
        </script>
        """,
        height=85,
    )

    start_lat = st.number_input("Start Latitude", value=float(st.session_state.gps_lat), format="%.6f")
    start_lon = st.number_input("Start Longitude", value=float(st.session_state.gps_lon), format="%.6f")
    st.session_state.gps_lat = start_lat
    st.session_state.gps_lon = start_lon

    cooldown_sec = st.slider("Cooldown Between Logs (sec)", min_value=0.5, max_value=10.0, value=2.0, step=0.5)
    min_dist_m = st.slider("Minimum Distance Between Logs (m)", min_value=2.0, max_value=50.0, value=10.0, step=2.0)

tab_img, tab_vid = st.tabs(["📷 Photo & Camera Inspection", "🎥 Dashcam Video Inspection"])

with tab_img:
    photo_mode = st.radio("Choose input source", ["Upload Road Photo", "Capture With Camera"], horizontal=True)
    if photo_mode == "Upload Road Photo":
        photo_input = st.file_uploader("Upload a road photo", type=["jpg", "jpeg", "png", "webp"])
    else:
        photo_input = st.camera_input("Take a road photo")

    if photo_input is not None:
        raw_bytes = photo_input.getvalue()
        frame_bgr = decode_uploaded_image(raw_bytes)
        info = analyze_frame(model, frame_bgr, conf_thresh=conf_thresh)

        exif_coords = extract_exif_gps(raw_bytes) if photo_mode == "Upload Road Photo" else None
        if exif_coords is not None:
            pin_lat, pin_lon = exif_coords
            location_source = "Photo EXIF GPS (embedded in image)"
        else:
            pin_lat, pin_lon = start_lat, start_lon
            location_source = "Sidebar / Manual Coordinates (no GPS tag found in file)"

        col1, col2 = st.columns([2, 1])
        with col1:
            st.image(info["annotated_rgb"], caption="Annotated Road Inspection", use_container_width=True)
        with col2:
            st.metric("Detected Defects", info["defect_count"])
            st.metric("Severity Level", info["overall_severity"])
            st.metric("Largest Damage Area (%)", f"{info['max_area_pct']}%")
            st.caption(f"**Location Source:** {location_source} ({pin_lat:.6f}, {pin_lon:.6f})")
            st.markdown(f"[Open Location in Google Maps](https://maps.google.com/?q={pin_lat},{pin_lon})")

            df_single = pd.DataFrame([{
                "source": getattr(photo_input, "name", "camera_capture.jpg"),
                "defect_count": info["defect_count"],
                "severity": info["overall_severity"],
                "max_area_pct": info["max_area_pct"],
                "latitude": pin_lat,
                "longitude": pin_lon,
                "location_source": location_source,
                "maps_link": f"https://maps.google.com/?q={pin_lat},{pin_lon}",
            }])
            st.download_button(
                "Download Inspection CSV",
                data=df_single.to_csv(index=False).encode("utf-8"),
                file_name="roadguard_photo_report.csv",
                mime="text/csv",
            )

with tab_vid:
    uploaded_vid = st.file_uploader("Upload a dashcam road video (.mp4, .avi, .mov)", type=["mp4", "avi", "mov"])
    if uploaded_vid is not None:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as tmp_file:
            tmp_file.write(uploaded_vid.read())
            tmp_vid_path = tmp_file.name

        cap = cv2.VideoCapture(tmp_vid_path)
        fps = cap.get(cv2.CAP_PROP_FPS) or 5.0

        frame_idx = 0
        last_log_time = -999.0
        last_log_coord = None
        events = []
        preview_frames = []

        st.caption("**Location Source:** Estimated along route starting from Sidebar Start Latitude/Longitude.")

        while True:
            ok, frame = cap.read()
            if not ok:
                break

            elapsed_sec = frame_idx / fps
            lat = start_lat + (elapsed_sec * 11.1) / 111320.0
            lon = start_lon + (elapsed_sec * 11.1) / (111320.0 * math.cos(math.radians(start_lat)))

            info = analyze_frame(model, frame, conf_thresh=conf_thresh)
            if frame_idx % max(1, int(round(fps))) == 0 and len(preview_frames) < 6:
                preview_frames.append((f"t = {elapsed_sec:.1f}s | {info['overall_severity']}", info["annotated_rgb"]))

            if info["defect_count"] > 0:
                moved_enough = (
                    last_log_coord is None
                    or haversine_meters(last_log_coord[0], last_log_coord[1], lat, lon) >= min_dist_m
                )
                time_passed = (elapsed_sec - last_log_time) >= cooldown_sec

                if moved_enough and time_passed:
                    events.append({
                        "time_sec": round(elapsed_sec, 2),
                        "defects": info["defect_count"],
                        "severity": info["overall_severity"],
                        "max_area_pct": info["max_area_pct"],
                        "latitude": round(lat, 6),
                        "longitude": round(lon, 6),
                        "maps_link": f"https://maps.google.com/?q={round(lat, 6)},{round(lon, 6)}",
                    })
                    last_log_time = elapsed_sec
                    last_log_coord = (lat, lon)

            frame_idx += 1

        cap.release()
        if os.path.exists(tmp_vid_path):
            os.remove(tmp_vid_path)

        st.success(f"Processed {frame_idx} frames — {len(events)} deduplicated road events logged.")

        if preview_frames:
            cols = st.columns(min(3, len(preview_frames)))
            for i, (cap_txt, img_rgb) in enumerate(preview_frames[:3]):
                with cols[i % len(cols)]:
                    st.image(img_rgb, caption=cap_txt, use_container_width=True)

        if events:
            df_events = pd.DataFrame(events)
            st.dataframe(df_events, use_container_width=True)

            summary_text = (
                f"ROADGUARD AI INSPECTION SUMMARY\n"
                f"Total Logged Events: {len(df_events)}\n"
                f"Total Defects: {int(df_events['defects'].sum())}\n"
                f"Severe Events: {int((df_events['severity'] == 'Severe').sum())}\n"
                f"Moderate Events: {int((df_events['severity'] == 'Moderate').sum())}\n"
                f"Minor Events: {int((df_events['severity'] == 'Minor').sum())}\n"
            )

            c1, c2 = st.columns(2)
            with c1:
                st.download_button(
                    "Download Dashcam Log (CSV)",
                    data=df_events.to_csv(index=False).encode("utf-8"),
                    file_name="roadguard_dashcam_report.csv",
                    mime="text/csv",
                )
            with c2:
                st.download_button(
                    "Download Inspection Summary (TXT)",
                    data=summary_text.encode("utf-8"),
                    file_name="roadguard_inspection_summary.txt",
                    mime="text/plain",
                )

st.markdown("---")
st.caption("Built by Abdulmalik Tajudeen · [Portfolio](https://abdulmalik-ade.github.io) · [GitHub](https://github.com/abdulmalik-ade) · abdulmaliktajudeen5@gmail.com")
