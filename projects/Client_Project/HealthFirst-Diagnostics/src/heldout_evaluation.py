import argparse
import csv
import json
import platform
import torch

from datetime import datetime, timezone
from pathlib import Path
from importlib.metadata import PackageNotFoundError, version

from src.evaluation import WEREvaluator
from src.batch_evaluation import sha256_file


def package_version(name):
    try:
        return version(name)
    except PackageNotFoundError:
        return "not installed"




def find_heldout_audio(audio_dir, stem):
    """Prefer the ElevenLabs MP3 over any older WAV with the same stem."""
    audio_dir = Path(audio_dir)

    for extension in [".mp3", ".wav", ".m4a", ".flac", ".ogg", ".mpeg", ".mpga", ".webm"]:
        candidate = audio_dir / f"{stem}{extension}"
        if candidate.is_file():
            return candidate

    raise FileNotFoundError(f"Audio not found for: {stem}")


def evaluate_heldout(
    reference_dir,
    hypothesis_dir,
    audio_dir,
    output_dir,
    expected_count,
    model_name,
):
    reference_dir = Path(reference_dir)
    hypothesis_dir = Path(hypothesis_dir)
    audio_dir = Path(audio_dir)
    output_dir = Path(output_dir)

    references = sorted(reference_dir.glob("*.txt"))

    if len(references) != expected_count:
        raise ValueError(
            f"Expected {expected_count} references, found {len(references)}"
        )

    evaluator = WEREvaluator()
    results = []
    evidence = []

    for reference_file in references:
        stem = reference_file.stem
        hypothesis_file = hypothesis_dir / f"{stem}_raw.txt"
        audio_file = find_heldout_audio(audio_dir, stem)

        if not hypothesis_file.is_file():
            raise FileNotFoundError(
                f"Missing raw transcript: {hypothesis_file}"
            )

        reference = reference_file.read_text(encoding="utf-8")
        hypothesis = hypothesis_file.read_text(encoding="utf-8")

        metrics = evaluator.evaluate(reference, hypothesis)

        results.append({
            "file": reference_file.name,
            **metrics
        })

        evidence.append({
            "file": reference_file.name,
            "audio_sha256": sha256_file(audio_file),
            "reference_sha256": sha256_file(reference_file),
            "hypothesis_sha256": sha256_file(hypothesis_file),
        })

    raw_words = sum(r["reference_words"] for r in results)
    raw_errors = sum(
        r["raw_substitutions"]
        + r["raw_deletions"]
        + r["raw_insertions"]
        for r in results
    )

    normalized_words = sum(
        r["normalized_reference_words"] for r in results
    )
    normalized_errors = sum(
        r["normalized_substitutions"]
        + r["normalized_deletions"]
        + r["normalized_insertions"]
        for r in results
    )

    raw_wer = raw_errors / raw_words * 100 if raw_words else 0
    normalized_wer = (
        normalized_errors / normalized_words * 100
        if normalized_words else 0
    )

    output_dir.mkdir(parents=True, exist_ok=True)

    csv_path = output_dir / "heldout_wer_results.csv"

    with csv_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=results[0].keys()
        )
        writer.writeheader()
        writer.writerows(results)

    metadata = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_status": "synthetic_held_out_tts",
        "held_out_from_development_dataset": True,
        "generated_from_reference_text": True,
        "independent_real_world_test_set": False,
        "expected_recordings": expected_count,
        "evaluated_recordings": len(results),
        "model": model_name,
        "primary_metric": "raw_corpus_WER",
        "corpus_raw_wer_percent": round(raw_wer, 4),
        "corpus_normalized_wer_percent": round(normalized_wer, 4),
        "acceptance_threshold_percent": 15,
        "corpus_target_met": raw_wer < 15,
        "python_version": platform.python_version(),
        "jiwer_version": package_version("jiwer"),
        "whisper_version": package_version("openai-whisper"),
        "pytorch_version": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda_version": torch.version.cuda,
        "gpu_name": (
            torch.cuda.get_device_name(0)
            if torch.cuda.is_available()
            else None
        ),
        "limitations": [
            "Audio was generated using text-to-speech from the reference transcripts.",
            "This evaluates synthetic speech transcription, not real-world clinical audio.",
            "Raw WER is the primary metric; normalized WER is supplementary.",
            "A corpus score below 15 percent does not mean every recording is below 15 percent."
        ],
        "file_evidence": evidence,
        "individual_results": results,
    }

    json_path = output_dir / "heldout_experiment_metadata.json"
    json_path.write_text(json.dumps(metadata, indent=4), encoding="utf-8")

    print("\n========== HELD-OUT WER RESULTS ==========")
    print(f"Files evaluated: {len(results)}")

    for row in results:
        print(
            f"{row['file']}: "
            f"Raw WER = {row['raw_wer']:.2f}% | "
            f"Normalized WER = {row['normalized_wer']:.2f}%"
        )

    print("------------------------------------------")
    print(f"Corpus Raw WER: {raw_wer:.2f}%")
    print(f"Corpus Normalized WER: {normalized_wer:.2f}%")
    print(f"Target (<15%): {raw_wer < 15}")
    print(f"CSV report: {csv_path}")
    print(f"JSON metadata: {json_path}")
    print("==========================================")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="HealthFirst Diagnostics synthetic held-out WER evaluation"
    )

    parser.add_argument("--model", default="small.en")
    parser.add_argument("--expected-count", type=int, default=10)
    parser.add_argument(
        "--output-dir",
        default="outputs/heldout/evaluation"
    )

    args = parser.parse_args()

    evaluate_heldout(
        reference_dir="data/heldout/references",
        hypothesis_dir="outputs/heldout/transcripts",
        audio_dir="data/heldout/audio",
        output_dir=args.output_dir,
        expected_count=args.expected_count,
        model_name=args.model,
    )
