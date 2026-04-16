import pytest
from pathlib import Path
from PIL import Image


@pytest.fixture
def tmp_output(tmp_path: Path) -> Path:
    """Create output directory structure."""
    (tmp_path / "images").mkdir()
    (tmp_path / "raw").mkdir()
    return tmp_path


@pytest.fixture
def make_image(tmp_path: Path):
    """Factory for creating test images on disk."""
    def _make(
        width: int = 100,
        height: int = 100,
        color: tuple = (128, 128, 128),
        name: str = "test.png",
    ) -> Path:
        img = Image.new("RGB", (width, height), color)
        path = tmp_path / name
        img.save(path)
        return path
    return _make
