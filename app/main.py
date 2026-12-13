import asyncio
import logging
from contextlib import asynccontextmanager
from time import perf_counter

from fastapi import FastAPI, File, HTTPException, UploadFile
from PIL import Image, UnidentifiedImageError
from starlette.concurrency import run_in_threadpool

from app.config import MAX_IMAGE_SIZE
from app.schemas import ImageResponse
from app.services.detector import ObjectDetector
from app.services.ocr import OCREngine
from app.utils.image_utils import load_image
from app.workflows.image_graph import build_graph

# Configure logging
logging.basicConfig(level=logging.INFO)

logger = logging.getLogger(__name__)


def create_pipeline():
    """Initialize AI models and build the workflow."""

    detector = ObjectDetector()
    ocr_engine = OCREngine()

    return build_graph(detector, ocr_engine)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Manage application startup and shutdown."""

    logger.info("Loading AI models...")

    app.state.pipeline = await run_in_threadpool(create_pipeline)

    app.state.inference_lock = asyncio.Semaphore(1)

    logger.info("AI models loaded successfully.")

    yield

    logger.info("Shutting down application.")

    del app.state.pipeline


# Initialize FastAPI application
app = FastAPI(
    title="Image Intelligence API",
    description=(
        "AI-powered image analysis using PyTorch, "
        "Object Detection, EasyOCR and LangGraph."
    ),
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/", tags=["General"])
def root():
    """Return basic application information."""

    return {
        "message": "Welcome to Image Intelligence API",
        "version": "1.0.0",
        "documentation": "/docs",
    }


@app.get("/health", tags=["General"])
def health_check():
    """Check application health."""

    return {"status": "healthy"}


@app.post(
    "/api/v1/analyze",
    response_model=ImageResponse,
    tags=["Image Analysis"],
)
async def analyze_image(
    file: UploadFile = File(...),
):
    """Upload and analyze an image."""

    start_time = perf_counter()

    filename = file.filename or "unknown"

    # Read uploaded image
    try:
        image_bytes = await file.read(MAX_IMAGE_SIZE + 1)
    finally:
        await file.close()

    # Validate file size
    if len(image_bytes) > MAX_IMAGE_SIZE:
        raise HTTPException(
            status_code=413,
            detail="Image size exceeds 10 MB.",
        )

    # Validate empty files
    if not image_bytes:
        raise HTTPException(
            status_code=400,
            detail="Uploaded file is empty.",
        )

    # Validate and preprocess image
    try:
        image = await run_in_threadpool(
            load_image,
            image_bytes,
        )

    except (
        UnidentifiedImageError,
        Image.DecompressionBombError,
        ValueError,
        OSError,
    ) as exc:
        raise HTTPException(
            status_code=400,
            detail="Invalid or unsupported image.",
        ) from exc

    # Execute LangGraph workflow
    try:
        async with app.state.inference_lock:
            result = await run_in_threadpool(
                app.state.pipeline.invoke,
                {"image": image},
            )

    except Exception as exc:
        logger.exception("Image processing failed.")

        raise HTTPException(
            status_code=500,
            detail="Image processing failed.",
        ) from exc

    # Calculate processing time
    processing_time = round(
        (perf_counter() - start_time) * 1000,
        2,
    )

    logger.info(
        "Image processed in %.2f ms",
        processing_time,
    )

    # Return structured response
    return ImageResponse(
        filename=filename,
        width=image.width,
        height=image.height,
        processing_time_ms=processing_time,
        detections=result["detections"],
        text=result["text"],
        analysis=result["analysis"],
    )
