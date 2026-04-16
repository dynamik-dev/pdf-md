from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageFilter, ImageStat

from pdf2md.models import ImageInfo

# Decorative thresholds
MIN_DIMENSION = 50  # pixels
MAX_ASPECT_RATIO = 8.0
MIN_FILE_SIZE = 200  # bytes — catches only degenerate near-empty files

# Photo vs data-bearing thresholds
EDGE_DENSITY_THRESHOLD = 0.03
COLOR_COUNT_THRESHOLD = 48  # out of 64 quantized colors


def classify(images: list[ImageInfo]) -> list[ImageInfo]:
    """Classify each image as decorative, photo, or data-bearing."""
    for image_info in images:
        image_info.category = _classify_single(image_info.path)
    return images


def _classify_single(path: Path) -> str:
    file_size = path.stat().st_size
    img = Image.open(path)
    width, height = img.size

    if _is_decorative(width, height, file_size):
        return "decorative"

    edge_density = _edge_density(img)
    unique_colors = _color_diversity(img)

    if edge_density > EDGE_DENSITY_THRESHOLD and unique_colors < COLOR_COUNT_THRESHOLD:
        return "data-bearing"

    return "photo"


def _is_decorative(width: int, height: int, file_size: int) -> bool:
    if width < MIN_DIMENSION or height < MIN_DIMENSION:
        return True
    aspect = max(width, height) / max(min(width, height), 1)
    if aspect > MAX_ASPECT_RATIO:
        return True
    if file_size < MIN_FILE_SIZE:
        return True
    return False


def _edge_density(img: Image.Image) -> float:
    edges = img.convert("L").filter(ImageFilter.FIND_EDGES)
    stat = ImageStat.Stat(edges)
    return stat.mean[0] / 255.0


def _color_diversity(img: Image.Image) -> int:
    try:
        quantized = img.quantize(colors=64)
        colors = quantized.getcolors(maxcolors=64)
        return len(colors) if colors else 0
    except (OSError, ValueError):
        return 64
