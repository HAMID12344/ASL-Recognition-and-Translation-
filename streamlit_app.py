
import json
import threading

import streamlit as st
import streamlit.components.v1 as components

from PIL import Image
from av import VideoFrame
from streamlit_webrtc import (
    webrtc_streamer,
    VideoProcessorBase
)

from app.model_engine import (
    predict_asl,
    get_model_info
)


# ==================================================
# PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="ASL Recognition and Translation",
    page_icon="🤟",
    layout="wide"
)

st.title("🤟 ASL Recognition and Translation")

st.write(
    "Recognize American Sign Language alphabet "
    "using your webcam or uploaded image."
)


# ==================================================
# VOICE OUTPUT
# ==================================================

def speak_result(text):

    safe_text = json.dumps(str(text))

    html = f"""
    <html>
    <body style="font-family:Arial;padding:5px;">

        <button id="speak"
        style="padding:12px 22px;
        border-radius:8px;
        cursor:pointer;
        font-size:16px;">

        🔊 Speak Result

        </button>

        <script>

        const text = {safe_text};

        document.getElementById("speak").onclick = function() {{

            if (!window.speechSynthesis) {{
                alert("Speech is not supported.");
                return;
            }}

            window.speechSynthesis.cancel();

            const speech =
                new SpeechSynthesisUtterance(text);

            speech.lang = "en-US";
            speech.rate = 0.85;

            window.speechSynthesis.speak(speech);

        }};

        </script>

    </body>
    </html>
    """

    components.html(
        html,
        height=65
    )


# ==================================================
# RESULT DISPLAY
# ==================================================

def display_result(result):

    st.success(
        f"Predicted ASL Letter: {result['prediction']}"
    )

    st.metric(
        "Confidence",
        f"{result['confidence']:.2f}%"
    )

    st.subheader("Top 5 Predictions")

    for item in result["top_predictions"]:

        st.write(
            f"{item['label']} — "
            f"{item['confidence']:.2f}%"
        )

        st.progress(
            min(
                1.0,
                max(0.0, item["confidence"] / 100)
            )
        )

    speak_result(result["prediction"])


# ==================================================
# WEBCAM PROCESSOR
# ==================================================

class ASLVideoProcessor(VideoProcessorBase):

    def __init__(self):

        self.lock = threading.Lock()

        self.prediction = None
        self.confidence = 0.0
        self.top_predictions = []

        self.error = None

        self.frame_count = 0

    def recv(self, frame: VideoFrame):

        try:

            image_array = frame.to_ndarray(
                format="rgb24"
            )

            image = Image.fromarray(image_array)

            # Limit prediction frequency to reduce load.
            self.frame_count += 1

            if self.frame_count % 5 == 0:

                result = predict_asl(image)

                with self.lock:

                    self.prediction = result["prediction"]
                    self.confidence = result["confidence"]

                    self.top_predictions = (
                        result["top_predictions"]
                    )

                    self.error = None

        except Exception as error:

            with self.lock:
                self.error = str(error)

        return frame


# ==================================================
# MODEL INFORMATION
# ==================================================

with st.expander("Model Information"):

    try:

        info = get_model_info()

        st.write("Model:", info["model"])
        st.write("Dataset:", info["dataset"])
        st.write("Classes:", info["classes"])
        st.write("Device:", info["device"])
        st.write("Input Size:", info["input_size"])

    except Exception as error:

        st.error(str(error))


# ==================================================
# APPLICATION TABS
# ==================================================

webcam_tab, upload_tab = st.tabs([
    "📷 Webcam Recognition",
    "🖼️ Upload Image"
])


# ==================================================
# WEBCAM RECOGNITION
# ==================================================

with webcam_tab:

    st.subheader("Live ASL Recognition")

    st.info(
        "Allow camera access and show one ASL "
        "letter clearly in front of the camera."
    )

    ctx = webrtc_streamer(
        key="asl-webcam",

        video_processor_factory=ASLVideoProcessor,

        media_stream_constraints={
            "video": True,
            "audio": False
        },

        async_processing=True
    )

    if ctx.state.playing:

        if ctx.video_processor is not None:

            @st.fragment(run_every="1s")
            def show_webcam_result(processor):

                with processor.lock:

                    prediction = processor.prediction
                    confidence = processor.confidence

                    top_predictions = list(
                        processor.top_predictions
                    )

                    error = processor.error

                if error:

                    st.error(
                        "Prediction error: " + error
                    )

                elif prediction is None:

                    st.info(
                        "Waiting for your hand sign..."
                    )

                else:

                    st.success(
                        "Predicted ASL Letter: "
                        + prediction
                    )

                    st.metric(
                        "Confidence",
                        f"{confidence:.2f}%"
                    )

                    st.subheader("Top 5 Predictions")

                    for item in top_predictions:

                        st.write(
                            f"{item['label']}: "
                            f"{item['confidence']:.2f}%"
                        )

                        st.progress(
                            min(
                                1.0,
                                max(
                                    0.0,
                                    item["confidence"] / 100
                                )
                            )
                        )

                    speak_result(prediction)

            show_webcam_result(ctx.video_processor)


# ==================================================
# IMAGE UPLOAD
# ==================================================

with upload_tab:

    st.subheader("Upload an ASL Image")

    uploaded_file = st.file_uploader(
        "Choose an image",
        type=["jpg", "jpeg", "png"],
        key="asl_image_upload"
    )

    if uploaded_file is not None:

        image = Image.open(
            uploaded_file
        ).convert("RGB")

        st.image(
            image,
            caption="Uploaded ASL Image",
            width=350
        )

        if st.button("Recognize ASL Sign"):

            try:

                with st.spinner(
                    "Recognizing ASL sign..."
                ):

                    result = predict_asl(image)

                    st.session_state[
                        "upload_result"
                    ] = result

            except Exception as error:

                st.error(
                    "Recognition failed: " + str(error)
                )

                st.session_state.pop(
                    "upload_result",
                    None
                )

    result = st.session_state.get(
        "upload_result"
    )

    if result is not None:

        display_result(result)


# ==================================================
# FOOTER
# ==================================================

st.divider()

st.caption(
    "ASL Recognition and Translation | "
    "Powered by PyTorch and ResNet18"
)
