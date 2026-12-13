from io import BytesIO

from PIL import Image, ImageOps

from app.config import (
    ALLOWED_IMAGE_FORMATS,
    MAX_IMAGE_PIXELS,
)


def load_image(image_bytes: bytes) -> Image.Image:
    """Validate and preprocess an uploaded image."""

    with Image.open(BytesIO(image_bytes)) as image:
        if image.format not in ALLOWED_IMAGE_FORMATS:
            raise ValueError("Unsupported image format")

        if image.width * image.height > MAX_IMAGE_PIXELS:
            raise ValueError("Image dimensions are too large")

        image.load()

        image = ImageOps.exif_transpose(image)

        return image.convert("RGB")
