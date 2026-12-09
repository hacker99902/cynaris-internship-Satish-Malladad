import csv
from pathlib import Path
from src.evaluation import WEREvaluator

def evaluate_batch(
    reference_dir="data/reference_transcripts/generated_spoken",
    output_file="outputs/evaluation_spoken_only.csv",
    hypothesis_dir="outputs/transcripts",
    transcript_suffix="_raw"
):
    reference_dir = Path(reference_dir)
    hypothesis_dir = Path(hypothesis_dir)
    output_file = Path(output_file)

    if not reference_dir.is_dir():
        raise FileNotFoundError(
            f"Reference directory not found: {reference_dir}"
        )

    if not hypothesis_dir.is_dir():
        raise FileNotFoundError(
            f"Hypothesis directory not found: {hypothesis_dir}"
        )

    evaluator = WEREvaluator()
    results = []

    reference_files = sorted(reference_dir.glob("*.txt"))

    for reference_file in reference_files:

        hypothesis_file = (
            hypothesis_dir /
            f"{reference_file.stem}{transcript_suffix}.txt"
        )

        if not hypothesis_file.is_file():
            print(f"Missing hypothesis: {hypothesis_file.name}")
            continue

        reference = reference_file.read_text(encoding="utf-8")
        hypothesis = hypothesis_file.read_text(encoding="utf-8")

        metrics = evaluator.evaluate(reference, hypothesis)

        results.append({
            "file": reference_file.name,
            **metrics
        })

    if not results:
        print("No matching transcript pairs found.")
        return

    # Save individual file evaluation results
    output_file.parent.mkdir(parents=True, exist_ok=True)

    with output_file.open(
        "w",
        newline="",
        encoding="utf-8"
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=results[0].keys()
        )
        writer.writeheader()
        writer.writerows(results)

    # Calculate corpus-level Raw WER
    total_reference_words = sum(
        row["reference_words"] for row in results
    )

    total_errors = sum(
        row["raw_substitutions"]
        + row["raw_deletions"]
        + row["raw_insertions"]
        for row in results
    )

    overall_raw_wer = (
        total_errors / total_reference_words * 100
        if total_reference_words else 0
    )

    # Calculate corpus-level Normalized WER
    total_normalized_reference_words = sum(
        row["normalized_reference_words"] for row in results
    )

    total_normalized_errors = sum(
        row["normalized_substitutions"]
        + row["normalized_deletions"]
        + row["normalized_insertions"]
        for row in results
    )

    overall_normalized_wer = (
        total_normalized_errors / total_normalized_reference_words * 100
        if total_normalized_reference_words else 0
    )

    # Display results
    print("\n========== BATCH WER RESULTS ==========")
    print(f"Files evaluated: {len(results)}")
    print(f"Overall Raw WER: {overall_raw_wer:.2f}%")
    print(f"Overall Normalized WER: {overall_normalized_wer:.2f}%")
    print(f"Results saved to: {output_file}")
    print("=======================================")


if __name__ == "__main__":
    evaluate_batch()
