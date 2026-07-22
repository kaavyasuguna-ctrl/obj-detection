import av
import cv2
import numpy as np
import streamlit as st
from streamlit_webrtc import webrtc_streamer, VideoProcessorBase, RTCConfiguration
from ultralytics import YOLO

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(page_title="YOLOv8 Object Detection", layout="wide")
st.title("🎥 Real-Time Object Detection with YOLOv8")
st.markdown("Uses your webcam to detect objects in real-time via YOLOv8.")

# ── Sidebar ───────────────────────────────────────────────────────────────────
st.sidebar.header("⚙️ Detection Settings")
confidence_threshold = st.sidebar.slider(
    label="Confidence Threshold",
    min_value=0.0,
    max_value=1.0,
    value=0.5,
    step=0.05,
    help="Minimum confidence score for a detection to be displayed.",
)

st.sidebar.markdown("---")
st.sidebar.info(
    "Adjust the confidence threshold to filter weak detections. "
    "Higher values = fewer but more certain detections."
)

# ── Model (cached so it loads once per session) ───────────────────────────────
@st.cache_resource
def load_model() -> YOLO:
    return YOLO("yolov8m.pt")

model = load_model()

# ── STUN/TURN configuration for WebRTC ───────────────────────────────────────
RTC_CONFIG = RTCConfiguration(
    {"iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]}
)

# ── Video processor ───────────────────────────────────────────────────────────
class YOLOVideoProcessor(VideoProcessorBase):
    """Runs YOLOv8 inference on every video frame and draws bounding boxes."""

    def __init__(self) -> None:
        self.confidence = 0.5

    def recv(self, frame: av.VideoFrame) -> av.VideoFrame:
        # Convert PyAV frame → NumPy BGR image
        img: np.ndarray = frame.to_ndarray(format="bgr24")

        # Run inference
        results = model(img, conf=self.confidence, verbose=False)

        # Draw detections
        for result in results:
            for box in result.boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                conf: float = float(box.conf[0])
                cls_id: int = int(box.cls[0])
                label = f"{model.names[cls_id]} {conf:.2f}"

                cv2.rectangle(img, (x1, y1), (x2, y2), (0, 200, 0), 2)
                cv2.putText(
                    img, label,
                    (x1, max(y1 - 8, 0)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55, (0, 200, 0), 2,
                    cv2.LINE_AA,
                )

        # Convert back to PyAV frame
        return av.VideoFrame.from_ndarray(img, format="bgr24")


# ── WebRTC streamer ───────────────────────────────────────────────────────────
ctx = webrtc_streamer(
    key="yolo-detection",
    video_processor_factory=YOLOVideoProcessor,
    rtc_configuration=RTC_CONFIG,
    media_stream_constraints={"video": True, "audio": False},
    async_processing=True,
)

# Push the latest slider value into the running processor
if ctx.video_processor:
    ctx.video_processor.confidence = confidence_threshold
