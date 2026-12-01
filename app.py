from datetime import datetime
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
MAX_RECORD_SECONDS = 60


@st.cache_resource
def load_detector(model_path: str):
    return YOLO(model_path)


def local_now_str(fmt: str = "%Y-%m-%d %H:%M:%S") -> str:
    return datetime.now().astimezone().strftime(fmt)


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

        stamp = local_now_str("%Y%m%d_%H%M%S")
        public_id = f"roadguard_v3/detections/{stamp}_{frame_hash}"
        boundary = f"----RoadGuardFrame{frame_hash}"

        multipart_body = b"".join([
            f"--{boundary}\r\nContent-Disposition: form-data; name=\"upload_preset\"\r\n\r\n{upload_preset}\r\n".encode("utf-8"),
            f"--{boundary}\r\nContent-Disposition: form-data; name=\"public_id\"\r\n\r\n{public_id}\r\n".encode("utf-8"),
            f"--{boundary}\r\nContent-Disposition: form-data; name=\"context\"\r\n\r\n{context_metadata}\r\n".encode("utf-8"),
            f"--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"{stamp}_{frame_hash}.jpg\"\r\nContent-Type: image/jpeg\r\n\r\n".encode("utf-8"),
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


def speak_detection(severity: str, muted: bool):
    if muted or severity == "None":
        return
    phrase = f"Pothole detected. Severity {severity}."
    safe_phrase = phrase.replace("'", "").replace('"', "")
    components.html(
        f"""
        <script>
        if ('speechSynthesis' in window) {{
          window.speechSynthesis.cancel();
          const utterance = new SpeechSynthesisUtterance("{safe_phrase}");
          utterance.rate = 1.05;
          window.speechSynthesis.speak(utterance);
        }}
        </script>
        """,
        height=0,
    )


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

    for detection in prediction.boxes:
        x1, y1, x2, y2 = detection.xyxy[0].tolist()
        box_area = max(0.0, x2 - x1) * max(0.0, y2 - y1)
        area_ratio = box_area / total_frame_area
        largest_area_pct = max(largest_area_pct, area_ratio * 100.0)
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
    }


def decode_image_bytes(image_bytes: bytes):
    byte_array = np.asarray(bytearray(image_bytes), dtype=np.uint8)
    return cv2.imdecode(byte_array, cv2.IMREAD_COLOR)


def process_video_bytes(
    video_bytes: bytes,
    filename_ext: str,
    detector: YOLO,
    confidence_threshold: float,
    pinned_lat: float,
    pinned_lon: float,
    location_source: str,
    log_cooldown_sec: float,
    min_log_distance_m: float,
    archive_detections: bool,
    voice_muted: bool,
):
    suffix = filename_ext if filename_ext.startswith(".") else ".webm"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as temp_vid:
        temp_vid.write(video_bytes)
        temp_vid_path = temp_vid.name

    cap = cv2.VideoCapture(temp_vid_path)
    video_fps = cap.get(cv2.CAP_PROP_FPS) or 5.0
    if video_fps <= 0 or math.isnan(video_fps):
        video_fps = 5.0
    frame_step = max(1, int(round(video_fps / 3.0)))

    frame_index = 0
    last_event_time = -999.0
    last_event_coord = None
    video_events = []
    sample_previews = []
    highest_seen_severity = "None"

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
                sev = result["overall_severity"]
                if (
                    sev == "Severe"
                    or (sev == "Moderate" and highest_seen_severity != "Severe")
                    or (sev == "Minor" and highest_seen_severity == "None")
                ):
                    highest_seen_severity = sev

                if len(sample_previews) < 6:
                    sample_previews.append((
                        f"{elapsed_sec:.1f}s · {sev}",
                        result["annotated_rgb"],
                    ))

                if archive_detections:
                    archive_detected_frame_to_cloudinary(
                        result["annotated_bgr"],
                        f"source=video|t_sec={elapsed_sec:.1f}|severity={sev}|potholes={result['pothole_count']}|lat={round(est_lat,6)}|lon={round(est_lon,6)}",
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
                    event_time_label = local_now_str("%H:%M:%S")
                    video_events.append({
                        "timeframe_sec": round(elapsed_sec, 2),
                        "logged_at": event_time_label,
                        "potholes": result["pothole_count"],
                        "severity": sev,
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

    speak_detection(highest_seen_severity, voice_muted)

    st.markdown("### Video Inspection Summary")
    m1, m2, m3 = st.columns(3)
    m1.metric("Logged Events", len(video_events))
    m2.metric(
        "Total Potholes",
        int(sum(ev["potholes"] for ev in video_events)) if video_events else 0,
    )
    m3.metric("Highest Severity", highest_seen_severity)
    st.caption(f"Location: {pinned_lat:.6f}, {pinned_lon:.6f} ({location_source})")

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
    else:
        st.info("No potholes detected in this clip at the current sensitivity setting.")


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
    col4.metric("Device Time", captured_time)
    st.caption(f"Location: {latitude:.6f}, {longitude:.6f} ({location_source})")
    st.markdown(f"[Open in Google Maps](https://maps.google.com/?q={latitude},{longitude})")


st.title("🛣️ RoadGuard AI")
st.caption(f"Device Time: {local_now_str('%I:%M:%S %p · %b %d, %Y')}")

gps_sync_html = """
<div style="font-family: sans-serif; font-size: 12px; color: #aaa;">
  <span id="rg-gps-status">Requesting location permission...</span>
  <button type="button" onclick="requestGpsNow()" style="margin-left:6px; padding:2px 8px; border-radius:4px; border:1px solid #666; background:#222; color:#fff; cursor:pointer;">
    Refresh GPS
  </button>
</div>
<script>
function pushCoordsToUrl(lat, lon) {
  try {
    const parentUrl = new URL(window.parent.location.href);
    parentUrl.searchParams.set("lat", lat);
    parentUrl.searchParams.set("lon", lon);
    window.parent.history.replaceState({}, "", parentUrl.toString());
  } catch (e) {}
}

function requestGpsNow() {
  const el = document.getElementById("rg-gps-status");
  if (!navigator.geolocation) {
    el.innerText = "Location not supported on this device/browser.";
    return;
  }
  navigator.geolocation.getCurrentPosition(
    (pos) => {
      const lat = pos.coords.latitude.toFixed(6);
      const lon = pos.coords.longitude.toFixed(6);
      el.innerHTML = `GPS Active: <b>${lat}, ${lon}</b>`;
      pushCoordsToUrl(lat, lon);
    },
    () => {
      el.innerText = "Location permission denied/unavailable — using manual coordinates.";
    },
    { enableHighAccuracy: true, timeout: 8000 }
  );
}

if ("speechSynthesis" in window) {
  window.speechSynthesis.getVoices();
}
window.addEventListener("load", requestGpsNow);
requestGpsNow();
</script>
"""

active_model_path = DEFAULT_MODEL_PATH if os.path.exists(DEFAULT_MODEL_PATH) else "yolov8n.pt"
detector = load_detector(active_model_path)

for state_key, default_val in [
    ("pinned_lat", 8.479900),
    ("pinned_lon", 4.541800),
    ("location_source", "Default / Manual Pin"),
    ("archived_frame_hashes", set()),
    ("cloudinary_uploads_count", 0),
]:
    if state_key not in st.session_state:
        st.session_state[state_key] = default_val

q_lat = st.query_params.get("lat")
q_lon = st.query_params.get("lon")
if q_lat and q_lon:
    try:
        parsed_lat = round(float(q_lat), 6)
        parsed_lon = round(float(q_lon), 6)
        if -90.0 <= parsed_lat <= 90.0 and -180.0 <= parsed_lon <= 180.0:
            st.session_state.pinned_lat = parsed_lat
            st.session_state.pinned_lon = parsed_lon
            st.session_state.location_source = "Device GPS"
    except ValueError:
        pass

with st.sidebar:
    st.header("Settings")
    confidence_threshold = st.slider(
        "Sensitivity", min_value=0.15, max_value=0.80, value=0.35, step=0.05
    )

    voice_muted = st.toggle("Mute Voice Alerts", value=False)
    archive_detections = st.checkbox("Save detected pothole frames to cloud", value=True)

    st.subheader("Location")
    components.html(gps_sync_html, height=42)

    manual_lat = st.number_input(
        "Latitude", value=float(st.session_state.pinned_lat), format="%.6f"
    )
    manual_lon = st.number_input(
        "Longitude", value=float(st.session_state.pinned_lon), format="%.6f"
    )
    if (
        round(float(manual_lat), 6) != round(float(st.session_state.pinned_lat), 6)
        or round(float(manual_lon), 6) != round(float(st.session_state.pinned_lon), 6)
    ):
        st.session_state.pinned_lat = round(float(manual_lat), 6)
        st.session_state.pinned_lon = round(float(manual_lon), 6)
        st.session_state.location_source = "Manual Pin"

    pinned_lat = st.session_state.pinned_lat
    pinned_lon = st.session_state.pinned_lon
    location_source = st.session_state.location_source

    log_cooldown_sec = st.slider(
        "Log Cooldown (sec)", min_value=0.5, max_value=10.0, value=2.0, step=0.5
    )
    min_log_distance_m = st.slider(
        "Min Distance (m)", min_value=2.0, max_value=50.0, value=10.0, step=2.0
    )

tab_recorder, tab_video, tab_photo = st.tabs(
    ["🎥 Video Recorder", "📁 Video Upload", "🖼️ Photo Upload"]
)

with tab_recorder:
    st.info(
        f"Current hosting stage supports browser video recording up to **{MAX_RECORD_SECONDS} seconds** per clip "
        "(when supported by your browser/permissions). If video recording cannot run in your browser or hosting environment, "
        "use **Video Upload** or **Photo Upload**."
    )

    recorder_html = f"""
    <div style="font-family: sans-serif; border: 1px solid #333; border-radius: 8px; padding: 12px; background: #161616; color: #eee;">
      <div style="display:flex; gap:8px; flex-wrap:wrap; align-items:center;">
        <button id="btnStartRec" type="button" onclick="startRecording()" style="padding:8px 14px; border-radius:6px; border:none; background:#e11d48; color:#fff; cursor:pointer; font-weight:600;">
          ● Start Recording (Max {MAX_RECORD_SECONDS}s)
        </button>
        <button id="btnStopRec" type="button" onclick="stopRecording()" disabled style="padding:8px 14px; border-radius:6px; border:1px solid #666; background:#2a2a2a; color:#fff; cursor:pointer;">
          ■ Stop Recording
        </button>
        <a id="btnDirectDownload" download="roadguard_recorded_clip.webm" style="display:none; padding:8px 14px; border-radius:6px; border:1px solid #0284c7; background:#0369a1; color:#fff; text-decoration:none; font-size:13px; font-weight:600;">
          ⬇ Download Clip
        </a>
        <span id="recTimer" style="font-size:13px; color:#fbbf24;">0s / {MAX_RECORD_SECONDS}s</span>
      </div>
      <p id="recStatus" style="margin:8px 0; font-size:13px; color:#bbb;">
        Tap <b>Start Recording</b> to request camera permission and record a road clip.
      </p>
      <video id="recPreview" controls playsinline muted style="width:100%; max-height:300px; border-radius:6px; background:#000; display:none;"></video>
    </div>
    <script>
    let mediaRecorder = null;
    let recordedChunks = [];
    let timerInterval = null;
    let elapsedRecSec = 0;
    let activeStream = null;
    let latestClipBlob = null;

    async function startRecording() {{
      const statusEl = document.getElementById("recStatus");
      const timerEl = document.getElementById("recTimer");
      const startBtn = document.getElementById("btnStartRec");
      const stopBtn = document.getElementById("btnStopRec");
      const dlBtn = document.getElementById("btnDirectDownload");
      const videoEl = document.getElementById("recPreview");

      if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia || typeof MediaRecorder === "undefined") {{
        statusEl.innerHTML = "<span style='color:#f87171;'>Video recording cannot be done in this browser/context (MediaRecorder or camera API unavailable). Please use Video Upload or Photo Upload.</span>";
        return;
      }}

      try {{
        activeStream = await navigator.mediaDevices.getUserMedia({{
          video: {{ facingMode: {{ ideal: "environment" }} }},
          audio: false
        }});
        videoEl.srcObject = activeStream;
        videoEl.style.display = "block";
        videoEl.muted = true;
        await videoEl.play();

        recordedChunks = [];
        latestClipBlob = null;
        elapsedRecSec = 0;
        timerEl.innerText = `0s / {MAX_RECORD_SECONDS}s`;
        dlBtn.style.display = "none";

        const options = MediaRecorder.isTypeSupported("video/webm;codecs=vp8")
          ? {{ mimeType: "video/webm;codecs=vp8" }}
          : {{}};
        mediaRecorder = new MediaRecorder(activeStream, options);

        mediaRecorder.ondataavailable = (ev) => {{
          if (ev.data && ev.data.size > 0) recordedChunks.push(ev.data);
        }};

        mediaRecorder.onstop = () => {{
          clearInterval(timerInterval);
          if (activeStream) {{
            activeStream.getTracks().forEach(t => t.stop());
            activeStream = null;
          }}
          latestClipBlob = new Blob(recordedChunks, {{ type: mediaRecorder.mimeType || "video/webm" }});
          const url = URL.createObjectURL(latestClipBlob);
          videoEl.srcObject = null;
          videoEl.src = url;
          videoEl.muted = false;
          videoEl.controls = true;
          dlBtn.href = url;
          dlBtn.style.display = "inline-block";
          startBtn.disabled = false;
          stopBtn.disabled = true;
          statusEl.innerText = "Clip ready! Click Download Clip or attach/select the recorded file below to analyze immediately.";
        }};

        mediaRecorder.start(250);
        startBtn.disabled = true;
        stopBtn.disabled = false;
        statusEl.innerText = "Recording road video...";

        timerInterval = setInterval(() => {{
          elapsedRecSec += 1;
          timerEl.innerText = `${{elapsedRecSec}}s / {MAX_RECORD_SECONDS}s`;
          if (elapsedRecSec >= {MAX_RECORD_SECONDS}) {{
            stopRecording();
          }}
        }}, 1000);
      }} catch (err) {{
        statusEl.innerHTML = `<span style='color:#f87171;'>Video recording cannot be done due to camera permission or device restriction (${{err.name || err}}). Use Video Upload or Photo Upload instead.</span>`;
      }}
    }}

    function stopRecording() {{
      clearInterval(timerInterval);
      if (mediaRecorder && mediaRecorder.state !== "inactive") {{
        mediaRecorder.stop();
      }}
    }}
    </script>
    """
    components.html(recorder_html, height=410)

    recorded_clip_file = st.file_uploader(
        "Select your recorded clip (or any video file) to analyze right away",
        type=["webm", "mp4", "avi", "mov"],
        key="recorded_clip_analyzer",
    )
    if recorded_clip_file is not None:
        process_video_bytes(
            video_bytes=recorded_clip_file.getvalue(),
            filename_ext=os.path.splitext(recorded_clip_file.name)[1] or ".webm",
            detector=detector,
            confidence_threshold=confidence_threshold,
            pinned_lat=pinned_lat,
            pinned_lon=pinned_lon,
            location_source=location_source,
            log_cooldown_sec=log_cooldown_sec,
            min_log_distance_m=min_log_distance_m,
            archive_detections=archive_detections,
            voice_muted=voice_muted,
        )

with tab_video:
    st.caption("Upload a recorded or dashcam video clip (.mp4, .avi, .mov, .webm).")
    video_upload = st.file_uploader(
        "Upload road video", type=["mp4", "avi", "mov", "webm"], key="video_tab_uploader"
    )

    if video_upload is not None:
        process_video_bytes(
            video_bytes=video_upload.getvalue(),
            filename_ext=os.path.splitext(video_upload.name)[1] or ".mp4",
            detector=detector,
            confidence_threshold=confidence_threshold,
            pinned_lat=pinned_lat,
            pinned_lon=pinned_lon,
            location_source=location_source,
            log_cooldown_sec=log_cooldown_sec,
            min_log_distance_m=min_log_distance_m,
            archive_detections=archive_detections,
            voice_muted=voice_muted,
        )

with tab_photo:
    photo_upload = st.file_uploader("Upload road photo", type=["jpg", "jpeg", "png", "webp"])
    if photo_upload is not None:
        photo_bytes = photo_upload.getvalue()
        frame_bgr = decode_image_bytes(photo_bytes)
        result = inspect_road_frame(detector, frame_bgr, confidence_threshold=confidence_threshold)
        display_time = local_now_str("%H:%M:%S")

        exif_gps = extract_exif_gps(photo_bytes)
        if exif_gps is not None:
            pin_lat, pin_lon = exif_gps
            photo_loc_source = "Photo EXIF GPS"
        else:
            pin_lat, pin_lon = pinned_lat, pinned_lon
            photo_loc_source = location_source

        if result["pothole_count"] > 0:
            speak_detection(result["overall_severity"], voice_muted)
            if archive_detections:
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
            location_source=photo_loc_source,
        )

st.markdown("---")
st.caption(
    "Built by Abdulmalik Tajudeen · [Portfolio](https://abdulmalik-ade.github.io) · "
    "[GitHub](https://github.com/abdulmalik-ade) · [Gmail](mailto:abdulmaliktajudeen5@gmail.com)"
)
