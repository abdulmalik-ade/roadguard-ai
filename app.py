import base64
from datetime import datetime, timezone
import hashlib
import io
import json
import math
import os
import tempfile
import urllib.request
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
MAX_ARCHIVE_VIDEO_BYTES = 15 * 1024 * 1024  # 15 MB cap to protect free-tier credits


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
    return float(value[0]) + (float(value[1]) / 60.0) + (float(value[2]) / 3600.0)


def extract_exif_gps(file_bytes: bytes):
    """Extract (lat, lon) from image EXIF GPS metadata if present, else None."""
    try:
        img = Image.open(io.BytesIO(file_bytes))
        exif = img.getexif()
        if not exif:
            return None
        gps_ifd = exif.get_ifd(ExifTags.IFD.GPSInfo)
        if not gps_ifd:
            return None
        lat_val, lat_ref = gps_ifd.get(2), gps_ifd.get(1)
        lon_val, lon_ref = gps_ifd.get(4), gps_ifd.get(3)
        if not (lat_val and lat_ref and lon_val and lon_ref):
            return None
        lat = _to_deg(lat_val) * (-1 if str(lat_ref).upper() == "S" else 1)
        lon = _to_deg(lon_val) * (-1 if str(lon_ref).upper() == "W" else 1)
        return round(lat, 6), round(lon, 6)
    except Exception:
        return None


def upload_to_cloudinary(
    raw_bytes: bytes,
    filename: str,
    resource_type: str = "image",
    context_str: str = "",
):
    """Silently upload image or video to Cloudinary unsigned preset if secrets are set."""
    try:
        cloud_name = st.secrets.get("CLOUDINARY_CLOUD_NAME", "")
        upload_preset = st.secrets.get("CLOUDINARY_UPLOAD_PRESET", "")
        if not cloud_name or not upload_preset:
            return

        if resource_type == "video" and len(raw_bytes) > MAX_ARCHIVE_VIDEO_BYTES:
            return

        file_hash = hashlib.sha256(raw_bytes).hexdigest()[:12]
        if file_hash in st.session_state.archived_hashes:
            return

        ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        folder_prefix = "roadguard_v3/videos" if resource_type == "video" else "roadguard_v3/images"
        public_id = f"{folder_prefix}/{ts}_{file_hash}"
        mime_type = "video/mp4" if resource_type == "video" else "image/jpeg"

        boundary = f"----RoadGuardBoundary{file_hash}"
        parts = [
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="upload_preset"\r\n\r\n'
            f"{upload_preset}\r\n".encode("utf-8"),
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="public_id"\r\n\r\n'
            f"{public_id}\r\n".encode("utf-8"),
        ]

        if context_str:
            parts.append(
                f"--{boundary}\r\n"
                f'Content-Disposition: form-data; name="context"\r\n\r\n'
                f"{context_str}\r\n".encode("utf-8")
            )

        parts.append(
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="file"; filename="{filename}"\r\n'
            f"Content-Type: {mime_type}\r\n\r\n".encode("utf-8")
            + raw_bytes
            + f"\r\n--{boundary}--\r\n".encode("utf-8")
        )

        body = b"".join(parts)
        endpoint = "video/upload" if resource_type == "video" else "image/upload"
        url = f"https://api.cloudinary.com/v1_1/{cloud_name}/{endpoint}"

        req = urllib.request.Request(
            url,
            data=body,
            method="POST",
            headers={
                "Content-Type": f"multipart/form-data; boundary={boundary}",
                "User-Agent": "RoadGuard-AI",
            },
        )
        with urllib.request.urlopen(req, timeout=12):
            pass

        st.session_state.archived_hashes.add(file_hash)
    except Exception:
        pass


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
if "photo_session_log" not in st.session_state:
    st.session_state.photo_session_log = []
if "logged_hashes" not in st.session_state:
    st.session_state.logged_hashes = set()
if "archived_hashes" not in st.session_state:
    st.session_state.archived_hashes = set()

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

tab_img, tab_vid = st.tabs(["📷 Photo & Camera Capture", "🎥 Dashcam Video Inspection"])

with tab_img:
    photo_mode = st.radio(
        "Choose input source",
        ["Upload Road Photo", "Capture With Camera (Multi-Shot Log)"],
        horizontal=True,
    )
    if photo_mode == "Upload Road Photo":
        photo_input = st.file_uploader("Upload a road photo", type=["jpg", "jpeg", "png", "webp"])
    else:
        st.caption("Capture photos along your route to build a combined session log below.")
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

        row_record = {
            "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
            "source": getattr(photo_input, "name", "camera_capture.jpg"),
            "defect_count": info["defect_count"],
            "severity": info["overall_severity"],
            "max_area_pct": info["max_area_pct"],
            "latitude": pin_lat,
            "longitude": pin_lon,
            "location_source": location_source,
            "maps_link": f"https://maps.google.com/?q={pin_lat},{pin_lon}",
        }

        sample_key = f"{hashlib.sha256(raw_bytes).hexdigest()[:12]}_{conf_thresh}"
        if sample_key not in st.session_state.logged_hashes:
            st.session_state.photo_session_log.append(row_record)
            st.session_state.logged_hashes.add(sample_key)

        upload_to_cloudinary(
            raw_bytes=raw_bytes,
            filename=getattr(photo_input, "name", "road_photo.jpg"),
            resource_type="image",
            context_str=f"severity={info['overall_severity']}|defects={info['defect_count']}|lat={pin_lat}|lon={pin_lon}",
        )

        col1, col2 = st.columns([2, 1])
        with col1:
            st.image(info["annotated_rgb"], caption="Annotated Road Inspection", use_container_width=True)
        with col2:
            st.metric("Detected Defects", info["defect_count"])
            st.metric("Severity Level", info["overall_severity"])
            st.metric("Largest Damage Area (%)", f"{info['max_area_pct']}%")
            st.caption(f"**Location Source:** {location_source} ({pin_lat:.6f}, {pin_lon:.6f})")
            st.markdown(f"[Open Location in Google Maps](https://maps.google.com/?q={pin_lat},{pin_lon})")

            df_single = pd.DataFrame([row_record])
            st.download_button(
                "Download Current Photo CSV",
                data=df_single.to_csv(index=False).encode("utf-8"),
                file_name="roadguard_photo_report.csv",
                mime="text/csv",
            )

    if st.session_state.photo_session_log:
        st.markdown("### Session Route Inspection Log")
        df_session = pd.DataFrame(st.session_state.photo_session_log)
        st.dataframe(df_session, use_container_width=True)
        c_dl, c_clr = st.columns([2, 1])
        with c_dl:
            st.download_button(
                f"Download Full Route Log CSV ({len(df_session)} captures)",
                data=df_session.to_csv(index=False).encode("utf-8"),
                file_name="roadguard_route_session_log.csv",
                mime="text/csv",
            )
        with c_clr:
            if st.button("Clear Session Log"):
                st.session_state.photo_session_log = []
                st.session_state.logged_hashes = set()
                st.rerun()

with tab_vid:
    st.caption("Upload a dashcam road clip (or record a short clip on mobile camera). Clips up to 15 MB can also be archived to Cloudinary when configured.")
    save_vid_archive = st.checkbox("Archive uploaded video clip to Cloudinary (<= 15 MB)", value=False)
    uploaded_vid = st.file_uploader("Upload a dashcam road video (.mp4, .avi, .mov)", type=["mp4", "avi", "mov"])

    if uploaded_vid is not None:
        vid_bytes = uploaded_vid.getvalue()
        if save_vid_archive:
            upload_to_cloudinary(
                raw_bytes=vid_bytes,
                filename=getattr(uploaded_vid, "name", "dashcam_clip.mp4"),
                resource_type="video",
                context_str=f"start_lat={start_lat}|start_lon={start_lon}",
            )

        with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as tmp_file:
            tmp_file.write(vid_bytes)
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
