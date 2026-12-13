import hashlib
import json
import mimetypes
import os

from io import BytesIO
from pathlib import Path

import requests
import streamlit as st
from PIL import Image, ImageDraw, ImageOps


# Application configuration
st.set_page_config(
    page_title="Image Intelligence",
    page_icon="🧠",
    layout="wide",
)


API_URL = os.getenv(
    "API_URL",
    "http://127.0.0.1:8000",
).rstrip("/")

BASE_DIR = Path(__file__).resolve().parent.parent

SAMPLES_DIR = BASE_DIR / "assets" / "samples"

MAX_IMAGE_SIZE = 10 * 1024 * 1024

MAX_IMAGE_PIXELS = 20_000_000


# Check backend availability
def check_api():
    try:
        response = requests.get(
            f"{API_URL}/health",
            timeout=5,
        )

        return response.status_code == 200

    except requests.RequestException:
        return False


# Load sample images
def get_sample_images():
    if not SAMPLES_DIR.exists():
        return []

    extensions = {".png", ".jpg", ".jpeg", ".webp"}

    return sorted(
        file
        for file in SAMPLES_DIR.iterdir()
        if file.is_file()
        and file.suffix.lower() in extensions
    )


# Send image to FastAPI
def analyze_image(image_bytes, filename):
    mime_type = (
        mimetypes.guess_type(filename)[0]
        or "application/octet-stream"
    )

    files = {
        "file": (
            filename,
            image_bytes,
            mime_type,
        )
    }

    response = requests.post(
        f"{API_URL}/api/v1/analyze",
        files=files,
        timeout=180,
    )

    response.raise_for_status()

    return response.json()


# Draw bounding boxes
def draw_detections(image, detections, texts):
    annotated_image = image.copy()

    draw = ImageDraw.Draw(annotated_image)

    for detection in detections:
        x1, y1, x2, y2 = detection["bbox"]

        label = detection["label"]
        confidence = detection["confidence"]

        draw.rectangle(
            [x1, y1, x2, y2],
            outline="#00E5A0",
            width=4,
        )

        draw.text(
            (x1, max(0, y1 - 15)),
            f"{label} {confidence:.1%}",
            fill="#00E5A0",
        )

    for item in texts:
        points = [
            tuple(point)
            for point in item["bbox"]
        ]

        draw.line(
            points + [points[0]],
            fill="#FFB020",
            width=4,
        )

    return annotated_image


# Convert image for download
def image_to_bytes(image):
    buffer = BytesIO()

    image.save(buffer, format="PNG")

    return buffer.getvalue()


# Sidebar
with st.sidebar:
    st.title("🧠 Image Intelligence")

    st.caption("Computer Vision Dashboard")

    st.divider()

    st.subheader("System Status")

    api_online = check_api()

    if api_online:
        st.success("API Online")
    else:
        st.error("API Offline")

    st.divider()

    st.subheader("AI Models")

    st.write("🔹 Faster R-CNN")
    st.write("🔹 EasyOCR")
    st.write("🔹 LangGraph Workflow")

    st.divider()

    st.subheader("Developer")

    st.write("Anahita Rostami")

    st.markdown(
        "[GitHub](https://github.com/ananexa)"
    )

    st.markdown(
        "[LinkedIn]"
        "(https://www.linkedin.com/in/anahita-rostami-24)"
    )


# Main dashboard
st.title("🧠 Image Intelligence")

st.markdown(
    "AI-powered object detection, text recognition "
    "and image analysis."
)

st.divider()


# Image source selection
source = st.radio(
    "Select Image Source",
    ["Upload Image", "Try Sample Images"],
    horizontal=True,
)

image_bytes = None
filename = None


# Upload image
if source == "Upload Image":
    uploaded_file = st.file_uploader(
        "Upload an image — Maximum 10 MiB",
        type=["jpg", "jpeg", "png", "webp"],
    )

    if uploaded_file is not None:
        image_bytes = uploaded_file.getvalue()
        filename = uploaded_file.name


# Sample images gallery
else:
    st.subheader("Sample Image Gallery")

    samples = get_sample_images()

    if not samples:
        st.warning(
            "No sample images found in assets/samples."
        )

    else:
        columns = st.columns(3)

        for index, sample in enumerate(samples):
            with columns[index % 3]:
                st.image(
                    str(sample),
                    use_container_width=True,
                )

                sample_name = (
                    sample.stem.replace("_", " ").title()
                )

                if st.button(
                    f"Select {sample_name}",
                    key=f"sample_{sample.name}",
                    use_container_width=True,
                ):
                    st.session_state["selected_sample"] = (
                        sample.name
                    )

        selected_name = st.session_state.get(
            "selected_sample"
        )

        selected_sample = next(
            (
                sample
                for sample in samples
                if sample.name == selected_name
            ),
            None,
        )

        if selected_sample is not None:
            image_bytes = selected_sample.read_bytes()
            filename = selected_sample.name

            st.success(f"Selected: {filename}")


# Image processing
if image_bytes is not None:

    if len(image_bytes) > MAX_IMAGE_SIZE:
        st.error("Image exceeds the 10 MiB limit.")
        st.stop()

    try:
        with Image.open(BytesIO(image_bytes)) as original:
            if original.width * original.height > MAX_IMAGE_PIXELS:
                st.error("Image dimensions are too large.")
                st.stop()

            image = ImageOps.exif_transpose(
                original
            ).convert("RGB")

    except (
        OSError,
        ValueError,
        Image.DecompressionBombError,
    ):
        st.error("Invalid image file.")
        st.stop()

    image_id = hashlib.sha256(image_bytes).hexdigest()

    st.divider()

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Original Image")

        st.image(
            image,
            use_container_width=True,
        )

    analyze_button = st.button(
        "🚀 Analyze Image",
        type="primary",
        use_container_width=True,
        disabled=not api_online,
    )

    if analyze_button:
        st.session_state.pop("result", None)

        try:
            with st.spinner("Analyzing image..."):
                result = analyze_image(
                    image_bytes,
                    filename,
                )

            st.session_state["result"] = result
            st.session_state["image_id"] = image_id

        except requests.Timeout:
            st.error("Image analysis timed out.")

        except requests.ConnectionError:
            st.error("Cannot connect to FastAPI.")

        except requests.RequestException as error:
            st.error(f"API error: {error}")


    # Display analysis results
    if (
        "result" in st.session_state
        and st.session_state.get("image_id") == image_id
    ):

        result = st.session_state["result"]

        detections = result["detections"]
        texts = result["text"]
        analysis = result["analysis"]

        annotated_image = draw_detections(
            image,
            detections,
            texts,
        )

        with col2:
            st.subheader("Detection Results")

            st.image(
                annotated_image,
                use_container_width=True,
            )

        st.success("Image analyzed successfully!")

        st.divider()

        # Dashboard metrics
        metric1, metric2, metric3, metric4 = st.columns(4)

        metric1.metric(
            "Objects Detected",
            analysis["total_objects"],
        )

        metric2.metric(
            "Text Regions",
            len(texts),
        )

        metric3.metric(
            "Object Categories",
            len(analysis["object_counts"]),
        )

        metric4.metric(
            "Processing Time",
            f"{result['processing_time_ms'] / 1000:.2f}s",
        )

        st.divider()

        # Analysis tabs
        tab1, tab2, tab3, tab4 = st.tabs(
            [
                "Object Detection",
                "OCR Results",
                "Image Analysis",
                "JSON Response",
            ]
        )

        with tab1:
            st.subheader("Detected Objects")

            if detections:
                rows = [
                    {
                        "Object": item["label"],
                        "Confidence": (
                            f"{item['confidence']:.2%}"
                        ),
                    }
                    for item in detections
                ]

                st.dataframe(
                    rows,
                    use_container_width=True,
                )

                st.subheader("Object Distribution")

                st.bar_chart(
                    {
                        "Object": list(
                            analysis["object_counts"].keys()
                        ),
                        "Count": list(
                            analysis["object_counts"].values()
                        ),
                    },
                    x="Object",
                    y="Count",
                )

            else:
                st.info("No objects detected.")

        with tab2:
            st.subheader("Extracted Text")

            if texts:
                st.code(
                    analysis["extracted_text"],
                    language=None,
                )

                for item in texts:
                    st.text(item["text"])

                    confidence = item["confidence"]

                    st.progress(
                        min(1.0, max(0.0, confidence))
                    )

                    st.caption(
                        f"Confidence: {confidence:.2%}"
                    )

            else:
                st.info("No readable text detected.")

        with tab3:
            st.subheader("Image Summary")

            st.text(analysis["summary"])

            st.write(
                f"Width: {result['width']} px"
            )

            st.write(
                f"Height: {result['height']} px"
            )

        with tab4:
            st.subheader("Raw API Response")

            st.json(result)

        st.divider()

        # Download results
        st.subheader("Download Results")

        download1, download2 = st.columns(2)

        with download1:
            st.download_button(
                label="📥 Download Annotated Image",
                data=image_to_bytes(annotated_image),
                file_name=f"{Path(filename).stem}_result.png",
                mime="image/png",
                use_container_width=True,
            )

        with download2:
            st.download_button(
                label="📥 Download JSON",
                data=json.dumps(
                    result,
                    indent=4,
                    ensure_ascii=False,
                ),
                file_name=f"{Path(filename).stem}_result.json",
                mime="application/json",
                use_container_width=True,
            )

else:
    st.info("Upload an image or select a sample image.")


st.divider()

st.caption(
    "Developed by Anahita Rostami | Image Intelligence API"
)