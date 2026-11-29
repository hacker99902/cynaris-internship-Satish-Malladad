
from pathlib import Path


SUPPORTED_AUDIO_FORMATS = {
    ".wav",
    ".mp3",
    ".m4a",
    ".flac",
    ".ogg",
    ".mpeg",
    ".mpga",
    ".webm"
}


class AudioLoader:

    def __init__(self, audio_dir="data/audio"):
        self.audio_dir = Path(audio_dir)

    def list_audio_files(self):
        if not self.audio_dir.exists():
            raise FileNotFoundError(
                f"Audio directory not found: {self.audio_dir}"
            )

        return sorted(
            file for file in self.audio_dir.iterdir()
            if file.is_file()
            and file.suffix.lower() in SUPPORTED_AUDIO_FORMATS
        )

    def validate_audio(self, audio_path):
        audio_path = Path(audio_path)

        if not audio_path.is_file():
            raise FileNotFoundError(
                f"Audio file not found: {audio_path}"
            )

        if audio_path.suffix.lower() not in SUPPORTED_AUDIO_FORMATS:
            raise ValueError(
                f"Unsupported audio format: {audio_path.suffix}"
            )

        return True
