# 🧠 Image Intelligence

![Python](https://img.shields.io/badge/Python-3.11-blue)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?logo=streamlit&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-2496ED?logo=docker&logoColor=white)
![LangGraph](https://img.shields.io/badge/LangGraph-Workflow-green)

An end-to-end computer vision application that combines
object detection, optical character recognition (OCR),
and structured image analysis through an interactive
Streamlit dashboard and a FastAPI backend.

The project demonstrates AI model integration, inference
pipelines, workflow orchestration, API development,
automated testing, and containerization.

---

## Features

### Computer Vision

- Object detection using pretrained Faster R-CNN
- Text recognition using EasyOCR
- Image preprocessing and validation
- Bounding box visualization
- Confidence score filtering
- Object counting and category distribution

### Interactive Dashboard

- Image upload
- Built-in sample image gallery
- Original and annotated image comparison
- Object detection statistics
- OCR results visualization
- Processing time metrics
- Downloadable annotated images
- Downloadable JSON responses
- Backend connectivity status

### Backend and Engineering

- REST API with FastAPI
- LangGraph workflow orchestration
- Parallel object detection and OCR branches
- Pydantic response validation
- Automated testing with Pytest
- Code quality checks with Ruff
- Docker and Docker Compose
- GitHub Actions CI pipeline

---

## Project Demo

### 1. Streamlit Dashboard

Interactive dashboard for uploading images and
monitoring backend connectivity.

![Dashboard](assets/demo/01_dashboard.png)

### 2. OCR Detection

Text region detection using EasyOCR with
bounding box visualization on a sample receipt.

![OCR Detection](assets/demo/2_ocr_detection.png)

### 3. Analysis Metrics

Processing time, detected objects, recognized
text regions, and downloadable analysis results.

![Analysis Metrics](assets/demo/3_analysis_metrics.png)

### 4. Sample Image Gallery

Built-in sample images for demonstrating
different computer vision capabilities.

![Sample Gallery](assets/demo/4_sample_gallery.png)

### 5. Object Detection Results

Side-by-side comparison of the original image
and detected objects with bounding boxes.

![Detection Results](assets/demo/5_detection_results.png)

### 6. Object Distribution

Detected object categories, confidence scores,
and object frequency distribution.

![Object Distribution](assets/demo/6_object_distribution.png)

---

## System Architecture

```mermaid
flowchart TD
    A[User] --> B[Streamlit Dashboard]
    B --> C[FastAPI Backend]
    C --> D[Image Validation]
    D --> E[LangGraph Workflow]

    E --> F[Faster R-CNN]
    E --> G[EasyOCR]

    F --> H[Image Analysis]
    G --> H

    H --> I[Pydantic Validation]
    I --> J[JSON Response]
    J --> K[Streamlit Results]
    K --> L[Annotated Image]
    K --> M[Analytics Dashboard]
    K --> N[Download Results]
```

---

## Tech Stack

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| PyTorch | Deep learning inference |
| Torchvision | Pretrained vision models |
| Faster R-CNN | Object detection |
| EasyOCR | Optical character recognition |
| Pillow | Image processing and annotation |
| NumPy | Image array processing |
| LangGraph | Workflow orchestration |
| FastAPI | REST API development |
| Streamlit | Interactive frontend |
| Requests | Frontend-backend communication |
| Pydantic | Data validation |
| Pytest | Automated testing |
| Ruff | Code quality |
| Docker | Containerization |
| GitHub Actions | Continuous integration |

---

## Project Structure

```text
image-intelligence/
├── .github/
│   └── workflows/
│       └── ci.yml
├── app/
│   ├── services/
│   │   ├── __init__.py
│   │   ├── detector.py
│   │   ├── ocr.py
│   │   └── analyzer.py
│   ├── utils/
│   │   ├── __init__.py
│   │   └── image_utils.py
│   ├── workflows/
│   │   ├── __init__.py
│   │   └── image_graph.py
│   ├── __init__.py
│   ├── config.py
│   ├── schemas.py
│   └── main.py
├── frontend/
│   └── streamlit_app.py
├── assets/
│   ├── samples/
│   ├── results/
│   └── screenshots/
├── tests/
│   ├── __init__.py
│   └── test_api.py
├── .dockerignore
├── .gitignore
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
├── requirements-dev.txt
└── README.md
```

---

## Sample Images

The repository includes AI-generated sample images
for demonstrating different computer vision tasks.

| Street | Traffic Sign | Animals |
|:---:|:---:|:---:|
| ![](assets/samples/street.png) | ![](assets/samples/traffic_sign.png) | ![](assets/samples/animals.png) |
| Workspace | Receipt | Landscape |
| ![](assets/samples/workspace.png) | ![](assets/samples/receipt.png) | ![](assets/samples/landscape.png) |

| Sample | Evaluation Purpose |
|---|---|
| Street | Multiple object detection |
| Traffic sign | OCR and sign detection |
| Animals | Animal detection |
| Workspace | Multiple object categories |
| Receipt | Text extraction |
| Landscape | False positive inspection |

These samples are intended for demonstration and
functional testing. They are not a benchmark dataset.

---

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/ananexa/image-intelligence.git

cd image-intelligence
```

### 2. Create a virtual environment

Python 3.11 is recommended to match the Docker
and CI configurations.

```bash
python -m venv .venv
```

### 3. Activate the virtual environment

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

Linux and macOS:

```bash
source .venv/bin/activate
```

### 4. Install dependencies

```bash
python -m pip install --upgrade pip

python -m pip install -r requirements.txt
```

---

## Running the Application

### Start the FastAPI Backend

Open the first terminal.

```bash
python -m uvicorn app.main:app
```

Backend:

http://127.0.0.1:8000

Interactive API documentation:

http://127.0.0.1:8000/docs

Model weights are automatically downloaded during
the first startup. Internet access is required
for the initial download.

### Start the Streamlit Frontend

Open a second terminal and activate the same
virtual environment.

```bash
python -m streamlit run frontend/streamlit_app.py
```

Dashboard:

http://localhost:8501

Keep both services running while using the application.

---

## How to Use

1. Open the Streamlit dashboard.
2. Upload an image or select a sample image.
3. Click Analyze Image.
4. Review the detected objects and extracted text.
5. Inspect confidence scores and processing time.
6. Download the annotated image or JSON response.

---

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | Application information |
| GET | `/health` | Service health check |
| POST | `/api/v1/analyze` | Image analysis |
| GET | `/docs` | Swagger documentation |
| GET | `/redoc` | ReDoc documentation |

### Example Request

```bash
curl -X POST http://127.0.0.1:8000/api/v1/analyze \
  -F "file=@assets/samples/street.png"
```

### Example Response

The following values are illustrative.

```json
{
  "filename": "street.png",
  "width": 1280,
  "height": 720,
  "processing_time_ms": 1250.45,
  "detections": [
    {
      "label": "car",
      "confidence": 0.9712,
      "bbox": [100, 150, 400, 350]
    },
    {
      "label": "person",
      "confidence": 0.9451,
      "bbox": [500, 100, 650, 400]
    }
  ],
  "text": [],
  "analysis": {
    "total_objects": 2,
    "object_counts": {
      "car": 1,
      "person": 1
    },
    "extracted_text": "",
    "summary": "Detected objects: car: 1, person: 1. No readable text detected."
  }
}
```

---

## Model Information

### Object Detection

- Architecture: Faster R-CNN MobileNetV3 Large 320 FPN
- Backbone: MobileNetV3 Large
- Framework: PyTorch and Torchvision
- Pretrained Weights: COCO
- Confidence Threshold: 0.5
- Inference Mode: CPU-optimized

### Optical Character Recognition

- Engine: EasyOCR
- Recognition Language: English
- Confidence Threshold: 0.4
- Canvas Size: 960
- Decoder: Greedy
- Quantization: Enabled for CPU inference

### Image Analysis

The analysis module combines object detection
and OCR results to generate structured,
rule-based image summaries.

### Workflow Orchestration

LangGraph manages independent object detection
and OCR processing branches before combining
their outputs into a final analysis.

---

## Performance Optimization

The inference pipeline was optimized for CPU-based
execution to reduce processing latency and improve
the interactive user experience.

### Optimization Techniques

- Replaced Faster R-CNN ResNet-50 FPN V2 with
  Faster R-CNN MobileNetV3 Large 320 FPN.
- Reduced EasyOCR canvas size from 2560 to 960.
- Applied detection confidence filtering at the model level.
- Reduced per-detection tensor conversion overhead.
- Added inference timing logs for individual AI services.

### Performance Comparison

| Sample Image | Before | After | Latency Reduction | Speedup |
|--------------|-------:|------:|------------------:|--------:|
| Street | 134.67s | 8.29s | 93.84% | 16.25x |
| Receipt | 79.67s | 24.39s | 69.39% | 3.27x |

### Processing Time Comparison

```mermaid
xychart-beta
    title "Image Processing Time (Seconds)"
    x-axis ["Street Before", "Street After", "Receipt Before", "Receipt After"]
    y-axis "Seconds" 0 --> 150
    bar [134.67, 8.29, 79.67, 24.39]
```

### Testing Environment

| Component | Specification |
|-----------|---------------|
| Processor | Intel Family 6 Model 69 |
| Logical Processors | 4 |
| PyTorch Threads | 2 |
| Inference Device | CPU |
| CUDA | Disabled |
| Operating System | Windows |

### Optimization Results

The optimized pipeline achieved an observed speedup
of up to 16.25x on the street image and 3.27x on
the receipt image.

The lightweight detection model identified three cars
and two pedestrians in the street sample.

The OCR pipeline identified eight text regions
in the receipt sample.

### Design Trade-offs

The lightweight detection model reduces computational
cost and inference latency but may affect detection
accuracy, particularly for small objects.

The reduced OCR canvas size may also affect
the recognition of small text.

### Evaluation Limitations

These results are based on individual observations
using two sample images on the same local machine.

Repeated inference runs, warm-up iterations,
and accuracy evaluation on a labeled dataset
are required for a comprehensive benchmark.

---

## Configuration

| Setting | Default |
|---|---|
| DETECTION_THRESHOLD | 0.5 |
| OCR_THRESHOLD | 0.4 |
| MAX_IMAGE_SIZE | 10 MiB |
| MAX_IMAGE_PIXELS | 20,000,000 |
| OCR_LANGUAGES | English |
| API_URL | http://127.0.0.1:8000 |

Supported image formats:

- JPEG
- PNG
- WEBP

---

## Docker Deployment

The current Docker Compose configuration
runs the FastAPI backend with CPU inference.

```bash
docker compose up --build
```

Run in detached mode:

```bash
docker compose up -d --build
```

View logs:

```bash
docker compose logs -f
```

Stop the backend:

```bash
docker compose down
```

Persistent Docker volumes cache pretrained
PyTorch and EasyOCR model weights.

The Streamlit frontend currently runs separately.

---

## Automated Testing

Install development dependencies:

```bash
python -m pip install -r requirements-dev.txt
```

Run tests:

```bash
python -m pytest tests/ -v
```

Generate a coverage report:

```bash
python -m pytest tests/ --cov=app --cov-report=term-missing
```

Run code quality checks:

```bash
python -m ruff check app tests frontend
```

The test suite covers:

- API health checks
- Image upload validation
- Invalid image handling
- Empty file handling
- File size validation
- Missing file handling
- Object counting
- Mocked model inference
- Workflow integration

---

## Continuous Integration

GitHub Actions is configured to perform:

- Dependency installation
- Dependency compatibility checks
- Static code analysis
- Automated tests
- Coverage report generation
- Docker image build validation

---

## Limitations

- Object detection is limited to pretrained COCO categories.
- OCR performance depends on image quality and orientation.
- Image summaries currently use rule-based processing.
- Inference latency depends on hardware and image dimensions.
- Concurrent inference is limited to one request per worker.
- Real-world accuracy benchmarks are pending.

---

## Roadmap

- [x] Object detection
- [x] OCR integration
- [x] FastAPI backend
- [x] Streamlit dashboard
- [x] LangGraph workflow
- [x] Bounding box visualization
- [x] Sample image gallery
- [x] Downloadable analysis results
- [ ] Multilingual OCR
- [ ] Transformer-based NLP analysis
- [ ] Image captioning with BLIP
- [ ] Conditional LangGraph workflows
- [ ] Model performance benchmarking
- [ ] Full-stack Docker deployment
- [ ] Prometheus and Grafana monitoring
- [ ] Cloud deployment

---

## References

- [PyTorch](https://pytorch.org/)
- [Torchvision](https://docs.pytorch.org/vision/stable/)
- [EasyOCR](https://github.com/JaidedAI/EasyOCR)
- [FastAPI](https://fastapi.tiangolo.com/)
- [Streamlit](https://streamlit.io/)
- [LangGraph](https://docs.langchain.com/oss/python/langgraph/overview)
- [Docker](https://www.docker.com/)

---

## Author

**Anahita Rostami**

AI Engineer | Machine Learning | NLP | Computer Vision

[![GitHub](https://img.shields.io/badge/GitHub-181717?style=for-the-badge&logo=github&logoColor=white)](https://github.com/ananexa)
[![LinkedIn](https://img.shields.io/badge/LinkedIn-0077B5?style=for-the-badge&logo=linkedin&logoColor=white)](https://www.linkedin.com/in/anahita-rostami-24)