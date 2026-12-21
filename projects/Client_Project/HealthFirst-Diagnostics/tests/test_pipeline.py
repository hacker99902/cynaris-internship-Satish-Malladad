from unittest.mock import MagicMock, patch

import pytest

from src.pipeline import MedicalTranscriptionPipeline


@patch("src.pipeline.SOAPFormatter")
@patch("src.pipeline.MedicalTextCleaner")
@patch("src.pipeline.MedicalTranscriber")
def test_pipeline_processes_and_saves_outputs(
    mock_transcriber_class,
    mock_cleaner_class,
    mock_formatter_class,
    tmp_path
):
    mock_transcriber = mock_transcriber_class.return_value
    mock_cleaner = mock_cleaner_class.return_value
    mock_formatter = mock_formatter_class.return_value

    mock_transcriber.transcribe.return_value = (
        "Patient c/o headache."
    )

    mock_cleaner.clean.return_value = (
        "Patient complains of headache."
    )

    mock_formatter.format_note.return_value = (
        "SUBJECTIVE:\nPatient complains of headache.\n"
        "OBJECTIVE:\nNot mentioned\n"
        "ASSESSMENT:\nNot mentioned\n"
        "PLAN:\nNot mentioned"
    )

    audio_file = tmp_path / "sample.mp3"
    audio_file.write_bytes(b"fake audio data")

    pipeline = MedicalTranscriptionPipeline()

    result = pipeline.process(
        audio_file,
        output_dir=tmp_path / "outputs"
    )

    assert result["raw_transcript"] == "Patient c/o headache."
    assert result["cleaned_transcript"] == (
        "Patient complains of headache."
    )
    assert "SUBJECTIVE:" in result["soap_note"]

    assert (tmp_path / "outputs/transcripts/sample_raw.txt").exists()
    assert (tmp_path / "outputs/transcripts/sample_cleaned.txt").exists()
    assert (tmp_path / "outputs/soap_notes/sample_soap.txt").exists()

    mock_transcriber.transcribe.assert_called_once_with(audio_file)
    mock_cleaner.clean.assert_called_once_with(
        "Patient c/o headache."
    )
    mock_formatter.format_note.assert_called_once_with(
        "Patient complains of headache."
    )


def test_pipeline_rejects_missing_audio_file(tmp_path):
    pipeline = MedicalTranscriptionPipeline.__new__(
        MedicalTranscriptionPipeline
    )

    with pytest.raises(FileNotFoundError):
        pipeline.process(tmp_path / "missing.mp3")
