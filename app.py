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
    page_title="RoadGuard AI — Live Road Hazard & Pothole Co-Pilot",
    page_icon="🛣️",
    layout="wide",
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_MODEL_PATH = os.path.join(BASE_DIR, "weights", "best.pt")
MAX_SESSION_CLOUDINARY_FRAMES = 40  # Protects Cloudinary free credits during long runs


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


def save_detected_frame_to_cloudinary(frame_bgr: np.ndarray, context_str: str):
    """Save ONLY a frame where a pothole was detected (never saves raw videos)."""
    try:
        cloud_name = st.secrets.get("CLOUDINARY_CLOUD_NAME", "")
        upload_preset = st.secrets.get("CLOUDINARY_UPLOAD_PRESET", "")
        if not cloud_name or not upload_preset:
            return
        if st.session_state.cloudinary_saved_count >= MAX_SESSION_CLOUDINARY_FRAMES:
            return

        # Resize to max 960px width & compress JPEG so free credits last longer
        h, w = frame_bgr.shape[:2]
        if w > 960:
            scale = 960.0 / float(w)
            frame_bgr = cv2.resize(frame_bgr, (960, int(h * scale)), interpolation=cv2.INTER_AREA)

        ok, jpg_buf = cv2.imencode(".jpg", frame_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
        if not ok:
            return

        raw_bytes = jpg_buf.tobytes()
        file_hash = hashlib.sha256(raw_bytes).hexdigest()[:12]
        if file_hash in st.session_state.archived_hashes:
            return

        ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        public_id = f"roadguard_v3/detections/{ts}_{file_hash}"
        boundary = f"----RoadGuardFrame{file_hash}"

        body = b"".join([
            f"--{boundary}\r\nContent-Disposition: form-data; name=\"upload_preset\"\r\n\r\n{upload_preset}\r\n".encode("utf-8"),
            f"--{boundary}\r\nContent-Disposition: form-data; name=\"public_id\"\r\n\r\n{public_id}\r\n".encode("utf-8"),
            f"--{boundary}\r\nContent-Disposition: form-data; name=\"context\"\r\n\r\n{context_str}\r\n".encode("utf-8"),
            f"--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"{ts}_{file_hash}.jpg\"\r\nContent-Type: image/jpeg\r\n\r\n".encode("utf-8"),
            raw_bytes,
            f"\r\n--{boundary}--\r\n".encode("utf-8"),
        ])

        req = urllib.request.Request(
            f"https://api.cloudinary.com/v1_1/{cloud_name}/image/upload",
            data=body,
            method="POST",
            headers={
                "Content-Type": f"multipart/form-data; boundary={boundary}",
                "User-Agent": "RoadGuard-AI",
            },
        )
        with urllib.request.urlopen(req, timeout=8):
            pass

        st.session_state.archived_hashes.add(file_hash)
        st.session_state.cloudinary_saved_count += 1
    except Exception:
        pass


def speak_callout(text: str):
    """Optional browser speech synthesis so drivers/testers hear hazard alerts."""
    safe_text = text.replace("'", "").replace('"', "")
    components.html(
        f"""
        <script>
        if ('speechSynthesis' in window) {{
          window.speechSynthesis.cancel();
          const msg = new SpeechSynthesisUtterance("{safe_text}");
          msg.rate = 1.05;
          window.speechSynthesis.speak(msg);
        }}
        </script>
        """,
        height=0,
    )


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
        "annotated_bgr": annotated_bgr,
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
st.caption("Real-time road hazard & pothole detection with severity callouts, timestamps, and detection-only frame archiving.")

model_path = DEFAULT_MODEL_PATH if os.path.exists(DEFAULT_MODEL_PATH) else "yolov8n.pt"
model = load_detector(model_path)

for key, default in [
    ("gps_lat", 8.479900),
    ("gps_lon", 4.541800),
    ("live_logs", []),
    ("last_live_ts", -999.0),
    ("archived_hashes", set()),
    ("cloudinary_saved_count", 0),
]:
    if key not in st.session_state:
        st.session_state[key] = default

with st.sidebar:
    st.header("Inspection Settings")
    conf_thresh = st.slider("Detection Sensitivity", min_value=0.15, max_value=0.80, value=0.35, step=0.05)
    save_detections = st.checkbox("Save detected pothole frames to Cloudinary", value=True)
    voice_alerts = st.checkbox("Voice callout (browser speech)", value=False)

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
              out.innerHTML = `Lat: <b>${lat}</b>, Lon: <b>${lon}</b>`;
            },
            () => {
              out.innerText = "GPS unavailable; enter coordinates below.";
            },
            { enableHighAccuracy: true, timeout: 8000 }
          );
        }
        </script>
        """,
        height=75,
    )

    start_lat = st.number_input("Start Latitude", value=float(st.session_state.gps_lat), format="%.6f")
    start_lon = st.number_input("Start Longitude", value=float(st.session_state.gps_lon), format="%.6f")
    st.session_state.gps_lat = start_lat
    st.session_state.gps_lon = start_lon

    cooldown_sec = st.slider("Cooldown Between Logs (sec)", min_value=0.5, max_value=10.0, value=2.0, step=0.5)
    min_dist_m = st.slider("Minimum Distance Between Logs (m)", min_value=2.0, max_value=50.0, value=10.0, step=2.0)

tab_live, tab_vid, tab_photo = st.tabs([
    "📡 Live Road Camera (Primary)",
    "🎥 Dashcam Video Clip",
    "📷 Single Photo Test",
])

with tab_live:
    st.markdown("### Live Road & Steering-Dodge Camera Mode")
    st.caption(
        "Point your phone or camera at the road ahead. Snap frames continuously as you move—each pothole detection "
        "shows severity, logs the exact timestamp, and optionally saves only the detected frame to Cloudinary."
    )
    live_snap = st.camera_input("Enable / Snap Road View")

    if live_snap is not None:
        raw_bytes = live_snap.getvalue()
        frame_bgr = decode_uploaded_image(raw_bytes)
        info = analyze_frame(model, frame_bgr, conf_thresh=conf_thresh)
        now_dt = datetime.now(timezone.utc)
        now_str = now_dt.strftime("%Y-%m-%d %H:%M:%S UTC")
        elapsed_since_last = (now_dt.timestamp() - st.session_state.last_live_ts)

        if info["defect_count"] > 0:
            st.error(
                f"⚠️ POTHOLE DETECTED — {info['defect_count']} defect(s) | "
                f"Severity: {info['overall_severity']} | Max Area: {info['max_area_pct']}% | Time: {now_str}"
            )
            if voice_alerts:
                speak_callout(f"{info['overall_severity']} pothole ahead")

            if elapsed_since_last >= cooldown_sec:
                st.session_state.live_logs.append({
                    "timestamp_utc": now_str,
                    "defects": info["defect_count"],
                    "severity": info["overall_severity"],
                    "max_area_pct": info["max_area_pct"],
                    "latitude": round(start_lat, 6),
                    "longitude": round(start_lon, 6),
                    "maps_link": f"https://maps.google.com/?q={round(start_lat, 6)},{round(start_lon, 6)}",
                })
                st.session_state.last_live_ts = now_dt.timestamp()

            if save_detections:
                save_detected_frame_to_cloudinary(
                    info["annotated_bgr"],
                    f"mode=live|severity={info['overall_severity']}|defects={info['defect_count']}|ts={now_str}|lat={start_lat}|lon={start_lon}",
                )
        else:
            st.success(f"Road clear at {now_str} (no pothole above sensitivity {conf_thresh:.2f}).")

        st.image(info["annotated_rgb"], caption="Live Road Detection Feed", use_container_width=True)

    if st.session_state.live_logs:
        st.markdown("### Live Pothole Event Log (Timeframed)")
        df_live = pd.DataFrame(st.session_state.live_logs)
        st.dataframe(df_live, use_container_width=True)
        c1, c2 = st.columns([2, 1])
        with c1:
            st.download_button(
                "Download Live Log (CSV)",
                data=df_live.to_csv(index=False).encode("utf-8"),
                file_name="roadguard_live_pothole_log.csv",
                mime="text/csv",
            )
        with c2:
            if st.button("Clear Live Log"):
                st.session_state.live_logs = []
                st.rerun()

with tab_vid:
    st.markdown("### Dashcam / Moving Clip Inspection")
    st.caption(
        "Upload or record a road video clip. Logs every pothole event with video timeframe (sec), severity, and coordinates. "
        "Only frames with detected potholes can be archived to Cloudinary—the full video is never stored."
    )
    uploaded_vid = st.file_uploader("Upload or record a road video (.mp4, .avi, .mov)", type=["mp4", "avi", "mov"])

    if uploaded_vid is not None:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as tmp_file:
            tmp_file.write(uploaded_vid.read())
            tmp_vid_path = tmp_file.name

        cap = cv2.VideoCapture(tmp_vid_path)
        fps = cap.get(cv2.CAP_PROP_FPS) or 5.0
        # Sample ~3 frames per second to keep free Streamlit CPU/memory fast and responsive
        frame_stride = max(1, int(round(fps / 3.0)))

        frame_idx = 0
        sampled_count = 0
        last_log_time = -999.0
        last_log_coord = None
        events = []
        preview_frames = []

        while True:
            ok, frame = cap.read()
            if not ok:
                break

            if frame_idx % frame_stride == 0:
                sampled_count += 1
                elapsed_sec = frame_idx / fps
                lat = start_lat + (elapsed_sec * 11.1) / 111320.0
                lon = start_lon + (elapsed_sec * 11.1) / (111320.0 * math.cos(math.radians(start_lat)))

                info = analyze_frame(model, frame, conf_thresh=conf_thresh)

                if info["defect_count"] > 0:
                    if len(preview_frames) < 6:
                        preview_frames.append((
                            f"t = {elapsed_sec:.1f}s | {info['overall_severity']} ({info['defect_count']})",
                            info["annotated_rgb"],
                        ))

                    if save_detections:
                        save_detected_frame_to_cloudinary(
                            info["annotated_bgr"],
                            f"mode=video|t_sec={elapsed_sec:.1f}|severity={info['overall_severity']}|defects={info['defect_count']}|lat={round(lat,6)}|lon={round(lon,6)}",
                        )

                    moved_enough = (
                        last_log_coord is None
                        or haversine_meters(last_log_coord[0], last_log_coord[1], lat, lon) >= min_dist_m
                    )
                    time_passed = (elapsed_sec - last_log_time) >= cooldown_sec

                    if moved_enough and time_passed:
                        events.append({
                            "timeframe_sec": round(elapsed_sec, 2),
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

        st.success(f"Analyzed {sampled_count} sampled frames (of {frame_idx} total) — {len(events)} pothole events logged.")

        if preview_frames:
            cols = st.columns(min(3, len(preview_frames)))
            for i, (cap_txt, img_rgb) in enumerate(preview_frames[:3]):
                with cols[i % len(cols)]:
                    st.image(img_rgb, caption=cap_txt, use_container_width=True)

        if events:
            df_events = pd.DataFrame(events)
            st.dataframe(df_events, use_container_width=True)

            summary_text = (
                f"ROADGUARD AI VIDEO INSPECTION SUMMARY\n"
                f"Logged Pothole Events: {len(df_events)}\n"
                f"Total Defects Logged: {int(df_events['defects'].sum())}\n"
                f"Severe Events: {int((df_events['severity'] == 'Severe').sum())}\n"
                f"Moderate Events: {int((df_events['severity'] == 'Moderate').sum())}\n"
                f"Minor Events: {int((df_events['severity'] == 'Minor').sum())}\n"
            )

            c1, c2 = st.columns(2)
            with c1:
                st.download_button(
                    "Download Video Log (CSV)",
                    data=df_events.to_csv(index=False).encode("utf-8"),
                    file_name="roadguard_video_pothole_log.csv",
                    mime="text/csv",
                )
            with c2:
                st.download_button(
                    "Download Inspection Summary (TXT)",
                    data=summary_text.encode("utf-8"),
                    file_name="roadguard_inspection_summary.txt",
                    mime="text/plain",
                )

with tab_photo:
    st.caption("Quick test mode for a single uploaded image.")
    photo_file = st.file_uploader("Upload a road photo", type=["jpg", "jpeg", "png", "webp"])
    if photo_file is not None:
        raw_bytes = photo_file.getvalue()
        frame_bgr = decode_uploaded_image(raw_bytes)
        info = analyze_frame(model, frame_bgr, conf_thresh=conf_thresh)

        exif_coords = extract_exif_gps(raw_bytes)
        if exif_coords is not None:
            pin_lat, pin_lon = exif_coords
            loc_source = "Photo EXIF GPS"
        else:
            pin_lat, pin_lon = start_lat, start_lon
            loc_source = "Sidebar / Manual Coordinates"

        if info["defect_count"] > 0 and save_detections:
            save_detected_frame_to_cloudinary(
                info["annotated_bgr"],
                f"mode=photo|severity={info['overall_severity']}|defects={info['defect_count']}|lat={pin_lat}|lon={pin_lon}",
            )

        col1, col2 = st.columns([2, 1])
        with col1:
            st.image(info["annotated_rgb"], caption="Annotated Road Inspection", use_container_width=True)
        with col2:
            st.metric("Detected Defects", info["defect_count"])
            st.metric("Severity Level", info["overall_severity"])
            st.metric("Largest Damage Area (%)", f"{info['max_area_pct']}%")
            st.caption(f"**Location Source:** {loc_source} ({pin_lat:.6f}, {pin_lon:.6f})")
            st.markdown(f"[Open Location in Google Maps](https://maps.google.com/?q={pin_lat},{pin_lon})")

st.markdown("---")
st.caption("Built by Abdulmalik Tajudeen · [Portfolio](https://abdulmalik-ade.github.io) · [GitHub](https://github.com/abdulmalik-ade) · abdulmaliktajudeen5@gmail.com")
