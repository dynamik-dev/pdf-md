from __future__ import annotations

from unittest.mock import patch

from click.testing import CliRunner

from pdf2md.cli import cli
from pdf2md.models import Document
from pdf2md.vision_first import RunStats


def _vision_stats() -> RunStats:
    return RunStats()


def test_cli_requires_input_file():
    runner = CliRunner()
    result = runner.invoke(cli, ["convert"])
    assert result.exit_code != 0
    assert "Missing argument" in result.output or "Usage" in result.output


def test_cli_passes_options_to_pipeline(tmp_path):
    pdf_path = tmp_path / "test.pdf"
    pdf_path.write_bytes(b"fake pdf")
    output_dir = tmp_path / "output"

    mock_doc = Document(
        input_pdf=pdf_path,
        output_dir=output_dir,
        raw_markdown="# Test\n",
        augmented_markdown="# Test\n",
    )

    with patch("pdf2md.cli.pipeline") as mock_pipeline:
        mock_pipeline.convert.return_value = mock_doc

        runner = CliRunner()
        result = runner.invoke(
            cli,
            [
                "convert",
                str(pdf_path),
                "--backend",
                "marker",
                "-o",
                str(output_dir),
                "--llm-provider",
                "openai",
                "--llm-model",
                "gpt-4o",
                "--confidence-threshold",
                "0.75",
                "--image-mode",
                "all",
                "--max-image-tokens",
                "2048",
                "--verbose",
            ],
        )

    assert result.exit_code == 0, result.output
    call_args = mock_pipeline.convert.call_args
    opts = call_args[0][2]
    assert opts.llm_provider == "openai"
    assert opts.llm_model == "gpt-4o"
    assert opts.confidence_threshold == 0.75
    assert opts.image_mode == "all"
    assert opts.max_image_tokens == 2048
    assert opts.verbose is True


def test_cli_no_llm_flag(tmp_path):
    pdf_path = tmp_path / "test.pdf"
    pdf_path.write_bytes(b"fake pdf")

    mock_doc = Document(
        input_pdf=pdf_path,
        output_dir=tmp_path / "output",
        raw_markdown="# Test\n",
        augmented_markdown="# Test\n",
    )

    with patch("pdf2md.cli.pipeline") as mock_pipeline:
        mock_pipeline.convert.return_value = mock_doc

        runner = CliRunner()
        result = runner.invoke(
            cli, ["convert", str(pdf_path), "--backend", "marker", "--no-llm"]
        )

    assert result.exit_code == 0, result.output
    opts = mock_pipeline.convert.call_args[0][2]
    assert opts.no_llm is True


def test_cli_dry_run_flag(tmp_path):
    pdf_path = tmp_path / "test.pdf"
    pdf_path.write_bytes(b"fake pdf")

    mock_doc = Document(
        input_pdf=pdf_path,
        output_dir=tmp_path / "output",
        raw_markdown="# Test\n",
        augmented_markdown="# Test\n",
    )

    with patch("pdf2md.cli.pipeline") as mock_pipeline:
        mock_pipeline.convert.return_value = mock_doc

        runner = CliRunner()
        result = runner.invoke(
            cli, ["convert", str(pdf_path), "--backend", "marker", "--dry-run"]
        )

    assert result.exit_code == 0, result.output
    opts = mock_pipeline.convert.call_args[0][2]
    assert opts.dry_run is True


def test_cli_validates_input_exists():
    runner = CliRunner()
    result = runner.invoke(cli, ["convert", "/nonexistent/file.pdf"])
    assert result.exit_code != 0


def _patch_vision_env():
    """Make sure the API key gate inside _run_vision passes regardless of host env."""
    return patch.dict(
        "os.environ",
        {
            "ANTHROPIC_API_KEY": "test",
            "OPENAI_API_KEY": "test",
            "OPENROUTER_API_KEY": "test",
        },
        clear=False,
    )


def test_cli_default_backend_is_vision(tmp_path):
    pdf_path = tmp_path / "test.pdf"
    pdf_path.write_bytes(b"fake pdf")

    with _patch_vision_env(), patch("pdf2md.cli.vision_first") as mock_vision:
        mock_vision.convert.return_value = _vision_stats()
        # The CLI builds VisionFirstOptions via the module reference, so we must
        # let the dataclass still come from the real module.
        from pdf2md import vision_first as real_vision

        mock_vision.VisionFirstOptions = real_vision.VisionFirstOptions

        runner = CliRunner()
        result = runner.invoke(cli, ["convert", str(pdf_path)])

    assert result.exit_code == 0, result.output
    assert mock_vision.convert.called
    opts = mock_vision.convert.call_args[0][3]
    assert opts.cleanup is True
    assert opts.crop_figures is True
    assert opts.url_guard_enabled is True


def test_cli_fast_disables_cleanup(tmp_path):
    pdf_path = tmp_path / "test.pdf"
    pdf_path.write_bytes(b"fake pdf")

    with _patch_vision_env(), patch("pdf2md.cli.vision_first") as mock_vision:
        mock_vision.convert.return_value = _vision_stats()
        from pdf2md import vision_first as real_vision

        mock_vision.VisionFirstOptions = real_vision.VisionFirstOptions

        runner = CliRunner()
        result = runner.invoke(cli, ["convert", str(pdf_path), "--fast"])

    assert result.exit_code == 0, result.output
    assert "Fast mode" in result.output
    opts = mock_vision.convert.call_args[0][3]
    assert opts.cleanup is False
    assert opts.crop_figures is True
    assert opts.url_guard_enabled is True


def test_cli_raw_disables_cleanup_and_crop_and_guard(tmp_path):
    pdf_path = tmp_path / "test.pdf"
    pdf_path.write_bytes(b"fake pdf")

    with _patch_vision_env(), patch("pdf2md.cli.vision_first") as mock_vision:
        mock_vision.convert.return_value = _vision_stats()
        from pdf2md import vision_first as real_vision

        mock_vision.VisionFirstOptions = real_vision.VisionFirstOptions

        runner = CliRunner()
        result = runner.invoke(cli, ["convert", str(pdf_path), "--raw"])

    assert result.exit_code == 0, result.output
    assert "Raw mode" in result.output
    opts = mock_vision.convert.call_args[0][3]
    assert opts.cleanup is False
    assert opts.crop_figures is False
    assert opts.url_guard_enabled is False


def test_cli_fast_and_raw_are_mutually_exclusive(tmp_path):
    pdf_path = tmp_path / "test.pdf"
    pdf_path.write_bytes(b"fake pdf")

    runner = CliRunner()
    result = runner.invoke(cli, ["convert", str(pdf_path), "--fast", "--raw"])
    assert result.exit_code != 0
    assert "mutually exclusive" in result.output.lower()


def test_cli_fast_and_cleanup_are_mutually_exclusive(tmp_path):
    pdf_path = tmp_path / "test.pdf"
    pdf_path.write_bytes(b"fake pdf")

    runner = CliRunner()
    result = runner.invoke(
        cli, ["convert", str(pdf_path), "--fast", "--cleanup"]
    )
    assert result.exit_code != 0
    assert "mutually exclusive" in result.output.lower()
    assert "--fast" in result.output and "--cleanup" in result.output


def test_cli_raw_and_cleanup_are_mutually_exclusive(tmp_path):
    pdf_path = tmp_path / "test.pdf"
    pdf_path.write_bytes(b"fake pdf")

    runner = CliRunner()
    result = runner.invoke(
        cli, ["convert", str(pdf_path), "--raw", "--cleanup"]
    )
    assert result.exit_code != 0
    assert "mutually exclusive" in result.output.lower()
    assert "--raw" in result.output and "--cleanup" in result.output
