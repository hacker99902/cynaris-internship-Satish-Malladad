import argparse
import csv
import hashlib
import json
import platform
import uuid
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
import torch
from src.evaluation import WEREvaluator

def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def package_version(name):
    try:
        return version(name)
    except PackageNotFoundError:
        return "not installed"


def find_audio(audio_dir, stem):
    extensions = [
        ".wav", ".mp3", ".m4a", ".flac",
        ".ogg", ".mpeg", ".mpga", ".webm"
    ]

    for extension in extensions:
        candidate = audio_dir / f"{stem}{extension}"
        if candidate.is_file():
            return candidate

    raise FileNotFoundError(f"Audio not found for: {stem}")


def evaluate_batch(
    reference_dir,
    hypothesis_dir,
    audio_dir,
    expected_count,
    model_name,
    dataset_version,
    prompt_strategy
):
    reference_dir = Path(reference_dir)
    hypothesis_dir = Path(hypothesis_dir)
    audio_dir = Path(audio_dir)

    for directory in (reference_dir, hypothesis_dir, audio_dir):
        if not directory.is_dir():
            raise FileNotFoundError(
                f"Directory not found: {directory}"
            )

    references = sorted(reference_dir.glob("*.txt"))

    if len(references) != expected_count:
        raise ValueError(
            f"Expected {expected_count} references, "
            f"found {len(references)}."
        )

    evaluator = WEREvaluator()
    results = []
    file_evidence = []
    individual_threshold = 15.0

    for reference_file in references:
        stem = reference_file.stem
        hypothesis_file = hypothesis_dir / f"{stem}_raw.txt"

        if not hypothesis_file.is_file():
            raise FileNotFoundError(
                f"Missing hypothesis: {hypothesis_file}"
            )

        audio_file = find_audio(audio_dir, stem)

        reference = reference_file.read_text(encoding="utf-8")
        hypothesis = hypothesis_file.read_text(encoding="utf-8")

        metrics = evaluator.evaluate(reference, hypothesis)

        raw_wer = metrics["raw_wer"]

        results.append({
            "file": reference_file.name,
            **metrics,
            "individual_target_met": raw_wer < individual_threshold
        })

        file_evidence.append({
            "file": reference_file.name,
            "audio_sha256": sha256_file(audio_file),
            "reference_sha256": sha256_file(reference_file),
            "hypothesis_sha256": sha256_file(hypothesis_file)
        })

    # Corpus-level raw WER
    raw_words = sum(r["reference_words"] for r in results)
    raw_errors = sum(
        r["raw_substitutions"]
        + r["raw_deletions"]
        + r["raw_insertions"]
        for r in results
    )

    corpus_raw_wer = (
        raw_errors / raw_words * 100 if raw_words else 0
    )

    # Corpus-level normalized WER
    normalized_words = sum(
        r["normalized_reference_words"] for r in results
    )
    normalized_errors = sum(
        r["normalized_substitutions"]
        + r["normalized_deletions"]
        + r["normalized_insertions"]
        for r in results
    )

    corpus_normalized_wer = (
        normalized_errors / normalized_words * 100
        if normalized_words else 0
    )

    passing = sum(
        r["individual_target_met"] for r in results
    )
    failing = len(results) - passing
    all_recordings_target_met = failing == 0

    # Unique experiment directory prevents overwriting.
    experiment_id = (
        "neutral_prompt_"
        + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        + "_"
        + uuid.uuid4().hex[:6]
    )

    output_dir = Path("outputs/week6") / experiment_id
    output_dir.mkdir(parents=True, exist_ok=False)

    csv_path = output_dir / "wer_results.csv"

    with csv_path.open(
        "w", newline="", encoding="utf-8"
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=results[0].keys()
        )
        writer.writeheader()
        writer.writerows(results)

    metadata = {
        "experiment_id": experiment_id,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_version": dataset_version,
        "dataset_status": "development_dataset",
        "independent_held_out_test_set": False,
        "expected_recordings": expected_count,
        "evaluated_recordings": len(results),
        "model": model_name,
        "prompt_strategy": prompt_strategy,

        "primary_metric": "individual_raw_WER",
        "individual_recording_threshold_percent": individual_threshold,
        "individual_recordings_passing": passing,
        "individual_recordings_failing": failing,
        "all_recordings_target_met": all_recordings_target_met,

        "corpus_raw_wer_percent": round(corpus_raw_wer, 4),
        "corpus_normalized_wer_percent": round(
            corpus_normalized_wer, 4
        ),
        "corpus_target_met": corpus_raw_wer < individual_threshold,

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
            "This is a development dataset, not an independent held-out test set.",
            "Reference transcripts require human verification against audio.",
            "Raw WER is the primary metric; normalized WER is supplementary.",
            "Acceptance requires every individual recording to have raw WER below 15 percent.",
            "Corpus WER is supplementary and does not replace the individual recording requirement."
        ],

        "file_evidence": file_evidence,
        "individual_results": results
    }

    json_path = output_dir / "experiment_metadata.json"

    json_path.write_text(
        json.dumps(metadata, indent=4),
        encoding="utf-8"
    )

    print("\n========== WEEK 6 WER RESULTS ==========")
    print(f"Files evaluated: {len(results)}")

    for row in results:
        status = (
            "PASS" if row["individual_target_met"] else "FAIL"
        )

        print(
            f"{row['file']}: "
            f"Raw WER = {row['raw_wer']:.2f}% | "
            f"Normalized WER = {row['normalized_wer']:.2f}% | "
            f"{status}"
        )

    print("----------------------------------------")
    print(
        f"Individual recordings passing (<15%): "
        f"{passing}/{len(results)}"
    )
    print(
        f"Individual recordings failing (>=15%): "
        f"{failing}/{len(results)}"
    )
    print(f"All individual targets met: {all_recordings_target_met}")
    print(f"Corpus Raw WER: {corpus_raw_wer:.2f}%")
    print(f"Corpus Normalized WER: {corpus_normalized_wer:.2f}%")
    print(f"Corpus target (<15%): {corpus_raw_wer < individual_threshold}")
    print(f"Dataset status: development dataset")
    print(f"CSV report: {csv_path}")
    print(f"JSON metadata: {json_path}")
    print("========================================")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="HealthFirst Diagnostics Week 6 WER evaluation"
    )

    parser.add_argument("--model", default="small.en")
    parser.add_argument(
        "--dataset-version", default="client-pack-v1"
    )
    parser.add_argument("--prompt", default="neutral_medical")
    parser.add_argument(
        "--expected-count", type=int, default=10
    )

    args = parser.parse_args()

    evaluate_batch(
        reference_dir="data/reference_transcripts/generated_spoken",
        hypothesis_dir="outputs/week6/neutral_prompt_transcripts",
        audio_dir="data/audio",
        expected_count=args.expected_count,
        model_name=args.model,
        dataset_version=args.dataset_version,
        prompt_strategy=args.prompt
    )