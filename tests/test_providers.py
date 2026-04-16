from pathlib import Path
from unittest.mock import patch, MagicMock

from pdf2md.providers.anthropic import describe_image, clean_text


def test_describe_image_sends_base64_image(make_image):
    path = make_image(width=100, height=100, name="chart.png")
    mock_message = MagicMock()
    mock_message.content = [MagicMock(text="| A | B |\n|---|---|\n| 1 | 2 |")]
    mock_message.usage = MagicMock(input_tokens=500, output_tokens=50)

    with patch("pdf2md.providers.anthropic.anthropic") as mock_sdk:
        mock_client = MagicMock()
        mock_sdk.Anthropic.return_value = mock_client
        mock_client.messages.create.return_value = mock_message

        result, tokens = describe_image(
            path, prompt="Extract content", model="claude-sonnet-4-20250514", max_tokens=1024,
        )

    assert "| A | B |" in result
    assert tokens == 50
    call_kwargs = mock_client.messages.create.call_args.kwargs
    assert call_kwargs["model"] == "claude-sonnet-4-20250514"
    assert call_kwargs["max_tokens"] == 1024
    content = call_kwargs["messages"][0]["content"]
    assert content[0]["type"] == "image"
    assert content[1]["type"] == "text"


def test_clean_text_sends_context(make_image):
    mock_message = MagicMock()
    mock_message.content = [MagicMock(text="Cleaned text output")]
    mock_message.usage = MagicMock(input_tokens=200, output_tokens=30)

    with patch("pdf2md.providers.anthropic.anthropic") as mock_sdk:
        mock_client = MagicMock()
        mock_sdk.Anthropic.return_value = mock_client
        mock_client.messages.create.return_value = mock_message

        result, tokens = clean_text(
            text="garbl3d t3xt",
            context="Previous paragraph.\n\nNext paragraph.",
            model="claude-sonnet-4-20250514",
            max_tokens=512,
        )

    assert result == "Cleaned text output"
    assert tokens == 30
    call_kwargs = mock_client.messages.create.call_args.kwargs
    content = call_kwargs["messages"][0]["content"]
    assert "garbl3d t3xt" in content
    assert "Previous paragraph" in content


from pdf2md.providers.openai import (
    describe_image as oai_describe_image,
    clean_text as oai_clean_text,
)


def test_openai_describe_image(make_image):
    path = make_image(width=100, height=100, name="chart_oai.png")
    mock_choice = MagicMock()
    mock_choice.message.content = "Chart description"
    mock_response = MagicMock()
    mock_response.choices = [mock_choice]
    mock_response.usage = MagicMock(completion_tokens=40)

    with patch("pdf2md.providers.openai.openai") as mock_sdk:
        mock_client = MagicMock()
        mock_sdk.OpenAI.return_value = mock_client
        mock_client.chat.completions.create.return_value = mock_response

        result, tokens = oai_describe_image(
            path, prompt="Extract content", model="gpt-4o", max_tokens=1024,
        )

    assert result == "Chart description"
    assert tokens == 40
    call_kwargs = mock_client.chat.completions.create.call_args.kwargs
    assert call_kwargs["model"] == "gpt-4o"
    content = call_kwargs["messages"][0]["content"]
    assert content[0]["type"] == "image_url"
    assert content[1]["type"] == "text"


def test_openai_clean_text():
    mock_choice = MagicMock()
    mock_choice.message.content = "Cleaned text"
    mock_response = MagicMock()
    mock_response.choices = [mock_choice]
    mock_response.usage = MagicMock(completion_tokens=20)

    with patch("pdf2md.providers.openai.openai") as mock_sdk:
        mock_client = MagicMock()
        mock_sdk.OpenAI.return_value = mock_client
        mock_client.chat.completions.create.return_value = mock_response

        result, tokens = oai_clean_text(
            text="garbl3d", context="Some context.", model="gpt-4o", max_tokens=512,
        )

    assert result == "Cleaned text"
    assert tokens == 20
