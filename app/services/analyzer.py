from collections import Counter


def analyze_image(
    detections: list[dict],
    extracted_text: list[dict],
) -> dict:
    """Combine object detection and OCR results."""

    # Count detected objects
    object_counts = Counter(item["label"] for item in detections)

    # Combine extracted text
    full_text = " ".join(
        item["text"].strip() for item in extracted_text if item["text"].strip()
    )

    # Generate object summary
    if object_counts:
        objects = ", ".join(
            f"{label}: {count}" for label, count in object_counts.items()
        )

        summary = f"Detected objects: {objects}."
    else:
        summary = "No objects detected."

    # Add OCR information
    if full_text:
        summary += f" Visible text: {full_text}"
    else:
        summary += " No readable text detected."

    return {
        "total_objects": len(detections),
        "object_counts": dict(object_counts),
        "extracted_text": full_text,
        "summary": summary,
    }
