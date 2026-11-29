import json
from pathlib import Path

JSON_FILE = Path(
    "data/reference_transcripts/aiml_medical_transcripts_reference.json"
)

AUDIO_DIR = Path("data/audio")

OUTPUT_DIR = Path(
    "data/reference_transcripts/generated_spoken"
)


def prepare_spoken_references():
    with JSON_FILE.open("r", encoding="utf-8") as file:
        data = json.load(file)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    created = 0

    for case_id, case in data.items():
        audio_filename = Path(case["file"]).name
        reference = case["reference_transcript"].strip()

        audio_path = AUDIO_DIR / audio_filename

        if not audio_path.is_file():
            print(f"Missing audio: {audio_filename}")
            continue

        # Keep only the text before the Assessment section.
        marker = "Assessment:"

        if marker not in reference:
            print(f"Assessment marker missing: {case_id}")
            continue

        spoken_reference = reference.split(marker, 1)[0].strip()

        if not spoken_reference:
            print(f"Empty spoken reference: {case_id}")
            continue

        output_file = OUTPUT_DIR / (
            Path(audio_filename).stem + ".txt"
        )

        output_file.write_text(
            spoken_reference,
            encoding="utf-8"
        )

        print(f"Created: {output_file}")
        created += 1

    print(f"\nCreated {created}/{len(data)} spoken references.")


if __name__ == "__main__":
    prepare_spoken_references()
