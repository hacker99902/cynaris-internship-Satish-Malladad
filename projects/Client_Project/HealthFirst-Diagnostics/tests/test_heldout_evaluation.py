import pytest

from src.heldout_evaluation import find_heldout_audio


def test_prefers_mp3_over_wav(tmp_path):
    wav = tmp_path / "heldout_01.wav"
    mp3 = tmp_path / "heldout_01.mp3"

    wav.write_bytes(b"old wav")
    mp3.write_bytes(b"ElevenLabs mp3")

    result = find_heldout_audio(tmp_path, "heldout_01")

    assert result == mp3


def test_finds_mp3_when_wav_is_missing(tmp_path):
    mp3 = tmp_path / "heldout_02.mp3"
    mp3.write_bytes(b"ElevenLabs mp3")

    result = find_heldout_audio(tmp_path, "heldout_02")

    assert result == mp3


def test_raises_when_audio_is_missing(tmp_path):
    with pytest.raises(FileNotFoundError):
        find_heldout_audio(tmp_path, "missing_recording")
