from typing import TypedDict

from langgraph.graph import END, START, StateGraph
from PIL import Image

from app.services.analyzer import analyze_image
from app.services.detector import ObjectDetector
from app.services.ocr import OCREngine


class ImageState(TypedDict, total=False):
    """Shared state for the image processing workflow."""

    image: Image.Image
    detections: list[dict]
    text: list[dict]
    analysis: dict


def build_graph(
    detector: ObjectDetector,
    ocr_engine: OCREngine,
):
    """Build and compile the image intelligence workflow."""

    def detect_objects(state: ImageState) -> dict:
        """Run object detection."""

        return {"detections": detector.detect(state["image"])}

    def extract_text(state: ImageState) -> dict:
        """Extract text using OCR."""

        return {"text": ocr_engine.extract(state["image"])}

    def generate_analysis(state: ImageState) -> dict:
        """Combine detection and OCR results."""

        return {
            "analysis": analyze_image(
                state["detections"],
                state["text"],
            )
        }

    # Initialize the graph
    graph = StateGraph(ImageState)

    # Register workflow nodes
    graph.add_node(
        "object_detection",
        detect_objects,
    )

    graph.add_node(
        "ocr_extraction",
        extract_text,
    )

    graph.add_node(
        "image_analysis",
        generate_analysis,
    )

    # Start independent processing branches
    graph.add_edge(START, "object_detection")
    graph.add_edge(START, "ocr_extraction")

    # Wait for both branches to complete
    graph.add_edge(
        ["object_detection", "ocr_extraction"],
        "image_analysis",
    )

    # Finish the workflow
    graph.add_edge("image_analysis", END)

    return graph.compile()
