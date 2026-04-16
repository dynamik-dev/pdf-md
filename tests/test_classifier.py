from pathlib import Path
import numpy as np
from PIL import Image, ImageFilter
from pdf2md.classifier import classify
from pdf2md.models import ImageInfo


def test_small_image_is_decorative(make_image):
    path = make_image(width=30, height=30, name="tiny.png")
    images = [ImageInfo(path=path, reference="![](images/tiny.png)")]
    result = classify(images)
    assert result[0].category == "decorative"


def test_extreme_aspect_ratio_is_decorative(make_image):
    path = make_image(width=500, height=10, name="banner.png")
    images = [ImageInfo(path=path, reference="![](images/banner.png)")]
    result = classify(images)
    assert result[0].category == "decorative"


def test_tiny_filesize_is_decorative(tmp_path):
    img = Image.new("RGB", (60, 60), (255, 255, 255))
    path = tmp_path / "dot.png"
    img.save(path, optimize=True)
    path_tiny = tmp_path / "spacer.png"
    img_tiny = Image.new("RGB", (1, 1), (255, 255, 255))
    img_tiny.save(path_tiny)
    images = [ImageInfo(path=path_tiny, reference="![](images/spacer.png)")]
    result = classify(images)
    assert result[0].category == "decorative"


def test_chart_image_is_data_bearing(tmp_path):
    img = Image.new("RGB", (200, 200), (255, 255, 255))
    pixels = img.load()
    for x in range(20, 50):
        for y in range(50, 180):
            pixels[x, y] = (0, 102, 204)
    for x in range(70, 100):
        for y in range(80, 180):
            pixels[x, y] = (0, 102, 204)
    for x in range(120, 150):
        for y in range(30, 180):
            pixels[x, y] = (0, 102, 204)
    path = tmp_path / "chart.png"
    img.save(path)
    images = [ImageInfo(path=path, reference="![](images/chart.png)")]
    result = classify(images)
    assert result[0].category == "data-bearing"


def test_photo_image_is_photo(tmp_path):
    rng = np.random.RandomState(42)
    arr = rng.randint(0, 256, (200, 200, 3), dtype=np.uint8)
    img = Image.fromarray(arr)
    img = img.filter(ImageFilter.GaussianBlur(radius=5))
    path = tmp_path / "photo.png"
    img.save(path)
    images = [ImageInfo(path=path, reference="![](images/photo.png)")]
    result = classify(images)
    assert result[0].category == "photo"


def test_classify_preserves_other_fields(make_image):
    path = make_image(width=30, height=30, name="small.png")
    images = [ImageInfo(
        path=path,
        reference="![alt](images/small.png)",
        extracted_content="existing",
    )]
    result = classify(images)
    assert result[0].reference == "![alt](images/small.png)"
    assert result[0].extracted_content == "existing"
