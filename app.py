import streamlit as st
from ultralytics import YOLO
from PIL import Image
import tempfile
import cv2
from streamlit_webrtc import webrtc_streamer, VideoTransformerBase

# ---------------- PAGE CONFIG ----------------

st.set_page_config(
    page_title="Object Detection System",
    layout="wide"
)


# ---------------- LOAD MODEL ----------------

@st.cache_resource
def load_model():
    return YOLO("yolov8s.pt")   # Better accuracy than yolov8n

model = load_model()

# ---------------- TITLE ----------------

st.title(" Object Detection System")

# ---------------- SIDEBAR ----------------

mode = st.sidebar.selectbox(
    "Select Mode",
    [
        "Image Detection",
        "Video Detection",
        "Live Webcam Detection"
    ]
)

# ================= IMAGE DETECTION =================

if mode == "Image Detection":

    st.header("Image Detection")

    uploaded_image = st.file_uploader(
        "Upload Image",
        type=["jpg", "jpeg", "png"]
    )

    if uploaded_image is not None:

        image = Image.open(uploaded_image)

        st.image(
            image,
            caption="Original Image",
            use_container_width=True
        )

        results = model(
            image,
            imgsz=640,
            conf=0.35
        )

        detected_image = results[0].plot()

        st.image(
            detected_image,
            caption="Detected Objects",
            use_container_width=True
        )

# ================= VIDEO DETECTION =================

elif mode == "Video Detection":

    st.header("Video Detection")

    uploaded_video = st.file_uploader(
        "Upload Video",
        type=["mp4", "avi", "mov"]
    )

    if uploaded_video is not None:

        temp_video = tempfile.NamedTemporaryFile(delete=False)
        temp_video.write(uploaded_video.read())

        cap = cv2.VideoCapture(temp_video.name)

        frame_placeholder = st.empty()

        while cap.isOpened():

            ret, frame = cap.read()

            if not ret:
                break

            results = model(
                frame,
                imgsz=640,
                conf=0.35,
                verbose=False
            )

            annotated_frame = results[0].plot()

            frame_placeholder.image(
                annotated_frame,
                channels="BGR",
                use_container_width=True
            )

        cap.release()

# ================= WEBCAM DETECTION =================

elif mode == "Live Webcam Detection":

    st.header("Live Webcam Detection")
    st.write("Click START and allow camera permission")

    class VideoProcessor(VideoTransformerBase):

        def transform(self, frame):

            img = frame.to_ndarray(format="bgr24")

            results = model(
                img,
                device="cuda",
                imgsz=640,
                conf=0.35,
                verbose=False
            )

            return results[0].plot()

    webrtc_streamer(
        key="webcam",
        video_transformer_factory=VideoProcessor,
        media_stream_constraints={
            "video": True,
            "audio": False
        }
    )