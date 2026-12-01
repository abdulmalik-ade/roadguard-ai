from datetime import datetime, timezone
import hashlib
import io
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
    page_title="RoadGuard AI",
    page_icon="🛣️",
    layout="wide",
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_MODEL_PATH = os.path.join(BASE_DIR, "weights", "best.pt")
MAX_CLOUDINARY_FRAMES_PER_SESSION = 40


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
    earth_radius_m = 6371000.0
    lat1_rad, lat2_rad = math.radians(lat1), math.radians(lat2)
    d_lat = math.radians(lat2 - lat1)
    d_lon = math.radians(lon2 - lon1)
    haversine_a = (
        math.sin(d_lat / 2) ** 2
        + math.cos(lat1_rad) * math.cos(lat2_rad) * math.sin(d_lon / 2) ** 2
    )
    return 2 * earth_radius_m * math.asin(math.sqrt(haversine_a))


def _gps_rational_to_degrees(rational_dms) -> float:
    degrees = float(rational_dms[0])
    minutes = float(rational_dms[1])
    seconds = float(rational_dms[2])
    return degrees + (minutes / 60.0) + (seconds / 3600.0)


def extract_exif_gps(image_bytes: bytes):
    """Return (latitude, longitude) from image EXIF metadata if present, else None."""
    try:
        pil_image = Image.open(io.BytesIO(image_bytes))
        exif_data = pil_image.getexif()
        if not exif_data:
            return None
        gps_info = exif_data.get_ifd(ExifTags.IFD.GPSInfo)
        if not gps_info:
            return None

        lat_dms, lat_ref = gps_info.get(2), gps_info.get(1)
        lon_dms, lon_ref = gps_info.get(4), gps_info.get(3)
        if not (lat_dms and lat_ref and lon_dms and lon_ref):
            return None

        latitude = _gps_rational_to_degrees(lat_dms)
        if str(lat_ref).upper() == "S":
            latitude = -latitude

        longitude = _gps_rational_to_degrees(lon_dms)
        if str(lon_ref).upper() == "W":
            longitude = -longitude

        return round(latitude, 6), round(longitude, 6)
    except Exception:
        return None


def archive_detected_frame_to_cloudinary(frame_bgr: np.ndarray, context_metadata: str):
    """Archive only frames containing detected potholes to Cloudinary when configured."""
    try:
        cloud_name = st.secrets.get("CLOUDINARY_CLOUD_NAME", "")
        upload_preset = st.secrets.get("CLOUDINARY_UPLOAD_PRESET", "")
        if not cloud_name or not upload_preset:
            return
        if st.session_state.cloudinary_uploads_count >= MAX_CLOUDINARY_FRAMES_PER_SESSION:
            return

        height, width = frame_bgr.shape[:2]
        if width > 960:
            scale_factor = 960.0 / float(width)
            frame_bgr = cv2.resize(
                frame_bgr,
                (960, int(height * scale_factor)),
                interpolation=cv2.INTER_AREA,
            )

        encoded_ok, jpg_buffer = cv2.imencode(
            ".jpg", frame_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 80]
        )
        if not encoded_ok:
            return

        frame_bytes = jpg_buffer.tobytes()
        frame_hash = hashlib.sha256(frame_bytes).hexdigest()[:12]
        if frame_hash in st.session_state.archived_frame_hashes:
            return

        utc_stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        public_id = f"roadguard_v3/detections/{utc_stamp}_{frame_hash}"
        boundary = f"----RoadGuardFrame{frame_hash}"

        multipart_body = b"".join([
            f"--{boundary}\r\nContent-Disposition: form-data; name=\"upload_preset\"\r\n\r\n{upload_preset}\r\n".encode("utf-8"),
            f"--{boundary}\r\nContent-Disposition: form-data; name=\"public_id\"\r\n\r\n{public_id}\r\n".encode("utf-8"),
            f"--{boundary}\r\nContent-Disposition: form-data; name=\"context\"\r\n\r\n{context_metadata}\r\n".encode("utf-8"),
            f"--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"{utc_stamp}_{frame_hash}.jpg\"\r\nContent-Type: image/jpeg\r\n\r\n".encode("utf-8"),
            frame_bytes,
            f"\r\n--{boundary}--\r\n".encode("utf-8"),
        ])

        upload_request = urllib.request.Request(
            f"https://api.cloudinary.com/v1_1/{cloud_name}/image/upload",
            data=multipart_body,
            method="POST",
            headers={
                "Content-Type": f"multipart/form-data; boundary={boundary}",
                "User-Agent": "RoadGuard-AI",
            },
        )
        with urllib.request.urlopen(upload_request, timeout=8):
            pass

        st.session_state.archived_frame_hashes.add(frame_hash)
        st.session_state.cloudinary_uploads_count += 1
    except Exception:
        pass


def inspect_road_frame(detector: YOLO, frame_bgr: np.ndarray, confidence_threshold: float = 0.35):
    prediction = detector.predict(
        source=frame_bgr, imgsz=512, conf=confidence_threshold, verbose=False
    )[0]
    annotated_bgr = prediction.plot(line_width=2, font_size=1.0)
    annotated_rgb = cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB)

    img_h, img_w = prediction.orig_shape
    total_frame_area = float(img_h * img_w) if (img_h * img_w) > 0 else 1.0

    pothole_count = len(prediction.boxes)
    box_severities = []
    largest_area_pct = 0.0
    highest_conf = 0.0

    for detection in prediction.boxes:
        x1, y1, x2, y2 = detection.xyxy[0].tolist()
        box_area = max(0.0, x2 - x1) * max(0.0, y2 - y1)
        area_ratio = box_area / total_frame_area
        largest_area_pct = max(largest_area_pct, area_ratio * 100.0)
        highest_conf = max(highest_conf, float(detection.conf[0].item()))
        box_severities.append(classify_severity(area_ratio))

    if "Severe" in box_severities:
        overall_severity = "Severe"
    elif "Moderate" in box_severities:
        overall_severity = "Moderate"
    elif pothole_count > 0:
        overall_severity = "Minor"
    else:
        overall_severity = "None"

    return {
        "annotated_bgr": annotated_bgr,
        "annotated_rgb": annotated_rgb,
        "pothole_count": pothole_count,
        "overall_severity": overall_severity,
        "largest_area_pct": round(largest_area_pct, 2),
        "highest_conf": round(highest_conf, 3),
    }


def decode_image_bytes(image_bytes: bytes):
    byte_array = np.asarray(bytearray(image_bytes), dtype=np.uint8)
    return cv2.imdecode(byte_array, cv2.IMREAD_COLOR)


def render_inspection_summary(
    pothole_count: int,
    severity: str,
    largest_area_pct: float,
    captured_time: str,
    latitude: float,
    longitude: float,
    location_source: str,
):
    st.markdown("### Inspection Summary")
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Potholes Found", pothole_count)
    col2.metric("Severity", severity)
    col3.metric("Largest Area", f"{largest_area_pct}%")
    col4.metric("Time", captured_time)
    st.caption(f"Location: {latitude:.6f}, {longitude:.6f} ({location_source})")
    st.markdown(f"[Open in Google Maps](https://maps.google.com/?q={latitude},{longitude})")


st.title("🛣️ RoadGuard AI")
st.caption("Road pothole detection, severity grading, and route logging.")

active_model_path = DEFAULT_MODEL_PATH if os.path.exists(DEFAULT_MODEL_PATH) else "yolov8n.pt"
detector = load_detector(active_model_path)

for state_key, default_val in [
    ("pinned_lat", 8.479900),
    ("pinned_lon", 4.541800),
    ("camera_session_rows", []),
    ("archived_frame_hashes", set()),
    ("cloudinary_uploads_count", 0),
]:
    if state_key not in st.session_state:
        st.session_state[state_key] = default_val

with st.sidebar:
    st.header("Settings")
    confidence_threshold = st.slider(
        "Sensitivity", min_value=0.15, max_value=0.80, value=0.35, step=0.05
    )
    archive_detections = st.checkbox(
        "Save detected frames to cloud", value=True
    )

    st.subheader("Location")
    components.html(
        """
        <div style="font-family: sans-serif; font-size: 13px;">
          <button onclick="fetchBrowserGps()" style="padding: 6px 10px; border-radius: 6px; border: 1px solid #ccc; cursor: pointer;">
            📍 Get Current GPS
          </button>
          <p id="gps-status" style="margin: 6px 0 0 0; color: #888;"></p>
        </div>
        <script>
        function fetchBrowserGps() {
          const statusEl = document.getElementById("gps-status");
          if (!navigator.geolocation) {
            statusEl.innerText = "GPS unavailable.";
            return;
          }
          statusEl.innerText = "Fetching GPS...";
          navigator.geolocation.getCurrentPosition(
            (pos) => {
              const lat = pos.coords.latitude.toFixed(6);
              const lon = pos.coords.longitude.toFixed(6);
              statusEl.innerHTML = `<b>${lat}, ${lon}</b>`;
            },
            () => {
              statusEl.innerText = "Permission denied or unavailable.";
            },
            { enableHighAccuracy: true, timeout: 8000 }
          );
        }
        </script>
        """,
        height=65,
    )

    pinned_lat = st.number_input(
        "Latitude", value=float(st.session_state.pinned_lat), format="%.6f"
    )
    pinned_lon = st.number_input(
        "Longitude", value=float(st.session_state.pinned_lon), format="%.6f"
    )
    st.session_state.pinned_lat = pinned_lat
    st.session_state.pinned_lon = pinned_lon

    log_cooldown_sec = st.slider(
        "Log Cooldown (sec)", min_value=0.5, max_value=10.0, value=2.0, step=0.5
    )
    min_log_distance_m = st.slider(
        "Min Distance (m)", min_value=2.0, max_value=50.0, value=10.0, step=2.0
    )

tab_camera, tab_video, tab_photo = st.tabs(
    ["📸 Camera Shot", "🎥 Video Clip", "🖼️ Photo Upload"]
)

with tab_camera:
    camera_capture = st.camera_input("Take a road photo")
    if camera_capture is not None:
        capture_bytes = camera_capture.getvalue()
        frame_bgr = decode_image_bytes(capture_bytes)
        result = inspect_road_frame(detector, frame_bgr, confidence_threshold=confidence_threshold)
        display_time = datetime.now().strftime("%H:%M:%S")
        utc_timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")

        if result["pothole_count"] > 0 and archive_detections:
            archive_detected_frame_to_cloudinary(
                result["annotated_bgr"],
                f"source=camera|severity={result['overall_severity']}|potholes={result['pothole_count']}|lat={pinned_lat}|lon={pinned_lon}",
            )

        st.image(result["annotated_rgb"], use_container_width=True)
        render_inspection_summary(
            pothole_count=result["pothole_count"],
            severity=result["overall_severity"],
            largest_area_pct=result["largest_area_pct"],
            captured_time=display_time,
            latitude=pinned_lat,
            longitude=pinned_lon,
            location_source="Manual / Device Pin",
        )

        log_row = {
            "time": utc_timestamp,
            "potholes": result["pothole_count"],
            "severity": result["overall_severity"],
            "largest_area_pct": result["largest_area_pct"],
            "latitude": round(pinned_lat, 6),
            "longitude": round(pinned_lon, 6),
        }
        if (
            not st.session_state.camera_session_rows
            or st.session_state.camera_session_rows[-1]["time"] != utc_timestamp
        ):
            st.session_state.camera_session_rows.append(log_row)

    if st.session_state.camera_session_rows:
        st.markdown("### Session Log")
        df_camera = pd.DataFrame(st.session_state.camera_session_rows)
        st.dataframe(df_camera, use_container_width=True)
        dl_col, clr_col = st.columns([3, 1])
        with dl_col:
            st.download_button(
                "Download CSV",
                data=df_camera.to_csv(index=False).encode("utf-8"),
                file_name="roadguard_camera_log.csv",
                mime="text/csv",
            )
        with clr_col:
            if st.button("Clear Log"):
                st.session_state.camera_session_rows = []
                st.rerun()

with tab_video:
    st.caption("Record a video clip with your phone camera or select a video file.")
    video_upload = st.file_uploader(
        "Record or upload video", type=["mp4", "avi", "mov"]
    )

    if video_upload is not None:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as temp_vid:
            temp_vid.write(video_upload.read())
            temp_vid_path = temp_vid.name

        cap = cv2.VideoCapture(temp_vid_path)
        video_fps = cap.get(cv2.CAP_PROP_FPS) or 5.0
        frame_step = max(1, int(round(video_fps / 3.0)))

        frame_index = 0
        last_event_time = -999.0
        last_event_coord = None
        video_events = []
        sample_previews = []

        while True:
            read_ok, frame = cap.read()
            if not read_ok:
                break

            if frame_index % frame_step == 0:
                elapsed_sec = frame_index / video_fps
                est_lat = pinned_lat + (elapsed_sec * 11.1) / 111320.0
                est_lon = pinned_lon + (elapsed_sec * 11.1) / (
                    111320.0 * math.cos(math.radians(pinned_lat))
                )

                result = inspect_road_frame(
                    detector, frame, confidence_threshold=confidence_threshold
                )

                if result["pothole_count"] > 0:
                    if len(sample_previews) < 6:
                        sample_previews.append((
                            f"{elapsed_sec:.1f}s · {result['overall_severity']}",
                            result["annotated_rgb"],
                        ))

                    if archive_detections:
                        archive_detected_frame_to_cloudinary(
                            result["annotated_bgr"],
                            f"source=video|t_sec={elapsed_sec:.1f}|severity={result['overall_severity']}|potholes={result['pothole_count']}|lat={round(est_lat,6)}|lon={round(est_lon,6)}",
                        )

                    moved_enough = (
                        last_event_coord is None
                        or haversine_meters(
                            last_event_coord[0],
                            last_event_coord[1],
                            est_lat,
                            est_lon,
                        )
                        >= min_log_distance_m
                    )
                    cooldown_elapsed = (elapsed_sec - last_event_time) >= log_cooldown_sec

                    if moved_enough and cooldown_elapsed:
                        video_events.append({
                            "timeframe_sec": round(elapsed_sec, 2),
                            "potholes": result["pothole_count"],
                            "severity": result["overall_severity"],
                            "largest_area_pct": result["largest_area_pct"],
                            "latitude": round(est_lat, 6),
                            "longitude": round(est_lon, 6),
                            "maps_link": f"https://maps.google.com/?q={round(est_lat, 6)},{round(est_lon, 6)}",
                        })
                        last_event_time = elapsed_sec
                        last_event_coord = (est_lat, est_lon)

            frame_index += 1

        cap.release()
        if os.path.exists(temp_vid_path):
            os.remove(temp_vid_path)

        st.markdown("### Video Inspection Summary")
        m1, m2, m3 = st.columns(3)
        m1.metric("Logged Events", len(video_events))
        m2.metric(
            "Total Potholes",
            int(sum(ev["potholes"] for ev in video_events)) if video_events else 0,
        )
        m3.metric(
            "Highest Severity",
            "Severe"
            if any(ev["severity"] == "Severe" for ev in video_events)
            else "Moderate"
            if any(ev["severity"] == "Moderate" for ev in video_events)
            else "Minor"
            if video_events
            else "None",
        )

        if sample_previews:
            preview_cols = st.columns(min(3, len(sample_previews)))
            for idx, (caption_txt, rgb_frame) in enumerate(sample_previews[:3]):
                with preview_cols[idx % len(preview_cols)]:
                    st.image(rgb_frame, caption=caption_txt, use_container_width=True)

        if video_events:
            df_events = pd.DataFrame(video_events)
            st.dataframe(df_events, use_container_width=True)
            st.download_button(
                "Download Video Report (CSV)",
                data=df_events.to_csv(index=False).encode("utf-8"),
                file_name="roadguard_video_report.csv",
                mime="text/csv",
            )

with tab_photo:
    photo_upload = st.file_uploader("Upload image", type=["jpg", "jpeg", "png", "webp"])
    if photo_upload is not None:
        photo_bytes = photo_upload.getvalue()
        frame_bgr = decode_image_bytes(photo_bytes)
        result = inspect_road_frame(detector, frame_bgr, confidence_threshold=confidence_threshold)
        display_time = datetime.now().strftime("%H:%M:%S")

        exif_gps = extract_exif_gps(photo_bytes)
        if exif_gps is not None:
            pin_lat, pin_lon = exif_gps
            location_label = "Photo EXIF GPS"
        else:
            pin_lat, pin_lon = pinned_lat, pinned_lon
            location_label = "Manual / Device Pin"

        if result["pothole_count"] > 0 and archive_detections:
            archive_detected_frame_to_cloudinary(
                result["annotated_bgr"],
                f"source=upload|severity={result['overall_severity']}|potholes={result['pothole_count']}|lat={pin_lat}|lon={pin_lon}",
            )

        st.image(result["annotated_rgb"], use_container_width=True)
        render_inspection_summary(
            pothole_count=result["pothole_count"],
            severity=result["overall_severity"],
            largest_area_pct=result["largest_area_pct"],
            captured_time=display_time,
            latitude=pin_lat,
            longitude=pin_lon,
            location_source=location_label,
        )

st.markdown("---")
st.caption(
    "Built by Abdulmalik Tajudeen · [Portfolio](https://abdulmalik-ade.github.io) · "
    "[GitHub](https://github.com/abdulmalik-ade) · [Gmail](mailto:abdulmaliktajudeen5@gmail.com)"
)
