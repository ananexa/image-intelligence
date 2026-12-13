from io import BytesIO

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app import main
from app.services.analyzer import analyze_image
from app.workflows.image_graph import build_graph


class MockDetector:
    """Simulate object detection without loading AI models."""

    def detect(self, image):
        return [
            {
                "label": "car",
                "confidence": 0.95,
                "bbox": [10, 10, 90, 90],
            }
        ]


class MockOCR:
    """Simulate OCR without loading EasyOCR models."""

    def extract(self, image):
        return [
            {
                "text": "STOP",
                "confidence": 0.98,
                "bbox": [
                    [0, 0],
                    [50, 0],
                    [50, 20],
                    [0, 20],
                ],
            }
        ]


@pytest.fixture
def client(monkeypatch):
    """Create a test client with mocked AI services."""

    monkeypatch.setattr(
        main,
        "create_pipeline",
        lambda: build_graph(
            MockDetector(),
            MockOCR(),
        ),
    )

    with TestClient(main.app) as test_client:
        yield test_client


@pytest.fixture
def sample_image():
    """Generate a sample PNG image."""

    buffer = BytesIO()

    image = Image.new(
        "RGB",
        (100, 100),
        color="white",
    )

    image.save(buffer, format="PNG")

    return buffer.getvalue()


def test_root(client):
    """Test the root endpoint."""

    response = client.get("/")

    assert response.status_code == 200
    assert response.json()["version"] == "1.0.0"


def test_health(client):
    """Test the health endpoint."""

    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "healthy"


def test_analyze_image(client, sample_image):
    """Test successful image analysis."""

    response = client.post(
        "/api/v1/analyze",
        files={
            "file": (
                "test.png",
                sample_image,
                "image/png",
            )
        },
    )

    assert response.status_code == 200

    data = response.json()

    assert data["filename"] == "test.png"
    assert data["width"] == 100
    assert data["height"] == 100

    assert data["detections"][0]["label"] == "car"
    assert data["text"][0]["text"] == "STOP"

    assert data["analysis"]["total_objects"] == 1
    assert data["analysis"]["extracted_text"] == "STOP"

    assert data["processing_time_ms"] >= 0


def test_invalid_image(client):
    """Test an invalid image file."""

    response = client.post(
        "/api/v1/analyze",
        files={
            "file": (
                "invalid.png",
                b"not a valid image",
                "image/png",
            )
        },
    )

    assert response.status_code == 400


def test_empty_file(client):
    """Test an empty uploaded file."""

    response = client.post(
        "/api/v1/analyze",
        files={
            "file": (
                "empty.png",
                b"",
                "image/png",
            )
        },
    )

    assert response.status_code == 400


def test_large_file(client):
    """Test a file exceeding the size limit."""

    large_file = b"x" * (main.MAX_IMAGE_SIZE + 1)

    response = client.post(
        "/api/v1/analyze",
        files={
            "file": (
                "large.png",
                large_file,
                "image/png",
            )
        },
    )

    assert response.status_code == 413


def test_missing_file(client):
    """Test a request without an uploaded file."""

    response = client.post("/api/v1/analyze")

    assert response.status_code == 422


def test_empty_analysis():
    """Test analysis without detected objects or text."""

    result = analyze_image([], [])

    assert result["total_objects"] == 0
    assert result["object_counts"] == {}
    assert result["extracted_text"] == ""


def test_object_counting():
    """Test object counting logic."""

    detections = [
        {"label": "car"},
        {"label": "car"},
        {"label": "person"},
    ]

    result = analyze_image(detections, [])

    assert result["total_objects"] == 3
    assert result["object_counts"]["car"] == 2
    assert result["object_counts"]["person"] == 1
