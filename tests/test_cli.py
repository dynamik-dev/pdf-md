from pathlib import Path
from unittest.mock import patch, MagicMock

from click.testing import CliRunner

from pdf2md.cli import main
from pdf2md.models import Document


def test_cli_requires_input_file():
    runner = CliRunner()
    result = runner.invoke(main, [])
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
        result = runner.invoke(main, [
            str(pdf_path),
            "-o", str(output_dir),
            "--llm-provider", "openai",
            "--llm-model", "gpt-4o",
            "--confidence-threshold", "0.75",
            "--image-mode", "all",
            "--max-image-tokens", "2048",
            "--verbose",
        ])

    assert result.exit_code == 0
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
        result = runner.invoke(main, [str(pdf_path), "--no-llm"])

    assert result.exit_code == 0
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
        result = runner.invoke(main, [str(pdf_path), "--dry-run"])

    assert result.exit_code == 0
    opts = mock_pipeline.convert.call_args[0][2]
    assert opts.dry_run is True


def test_cli_validates_input_exists():
    runner = CliRunner()
    result = runner.invoke(main, ["/nonexistent/file.pdf"])
    assert result.exit_code != 0
