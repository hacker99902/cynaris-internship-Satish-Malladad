import pytest
from unittest.mock import MagicMock, patch

from src.soap_formatter import SOAPFormatter


def create_formatter_without_api():
    """Create a formatter without initializing the real Groq API."""
    with patch("src.soap_formatter.load_dotenv"):
        with patch("src.soap_formatter.os.getenv", return_value="fake-test-key"):
            formatter = SOAPFormatter()

    return formatter


def test_formatter_initialization_without_api_key():
    with patch("src.soap_formatter.load_dotenv"):
        with patch("src.soap_formatter.os.getenv", return_value=None):
            with pytest.raises(ValueError, match="GROQ_API_KEY not found"):
                SOAPFormatter()


def test_format_note_rejects_non_string_input():
    formatter = create_formatter_without_api()

    with pytest.raises(TypeError, match="Transcript must be a string"):
        formatter.format_note(None)


def test_format_note_rejects_empty_input():
    formatter = create_formatter_without_api()

    with pytest.raises(ValueError, match="Transcript cannot be empty"):
        formatter.format_note("")


def test_format_note_rejects_whitespace_input():
    formatter = create_formatter_without_api()

    with pytest.raises(ValueError, match="Transcript cannot be empty"):
        formatter.format_note("   ")


def test_format_note_returns_llm_response():
    formatter = create_formatter_without_api()

    expected_note = (
        "SUBJECTIVE:\nHeadache and nausea.\n"
        "OBJECTIVE:\nBlood pressure 118 over 76.\n"
        "ASSESSMENT:\nNot mentioned\n"
        "PLAN:\nNot mentioned"
    )

    mock_response = MagicMock()
    mock_response.content = expected_note

    formatter.llm = MagicMock()
    formatter.llm.invoke.return_value = mock_response

    result = formatter.format_note(
        "Patient has headache and nausea. Blood pressure 118 over 76."
    )

    assert result == expected_note
    formatter.llm.invoke.assert_called_once()


def test_format_note_handles_content_blocks():
    formatter = create_formatter_without_api()

    mock_response = MagicMock()
    mock_response.content = [
        {"type": "text", "text": "SUBJECTIVE:\nHeadache.\n"},
        {"type": "text", "text": "ASSESSMENT:\nNot mentioned"}
    ]

    formatter.llm = MagicMock()
    formatter.llm.invoke.return_value = mock_response

    result = formatter.format_note("Patient has headache.")

    assert result == (
        "SUBJECTIVE:\nHeadache.\nASSESSMENT:\nNot mentioned"
    )
