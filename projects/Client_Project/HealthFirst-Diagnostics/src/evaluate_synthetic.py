import csv
import json
from datetime import datetime, timezone
from pathlib import Path

from src.evaluation import WEREvaluator

REFERENCE_DIR = Path("data/held_out_synthetic/reference_transcripts")
HYPOTHESIS_DIR = Path("outputs/held_out_synthetic/transcripts")
OUTPUT_DIR = Path("outputs/held_out_synthetic")

THRESHOLD = 15.0


def main():
    evaluator = WEREvaluator()
    references = sorted(REFERENCE_DIR.glob("heldout_*.txt"))

    if len(references) != 10:
        raise ValueError(f"Expected 10 references, found {len(references)}")

    results = []

    for ref_file in references:
        stem = ref_file.stem
        hyp_file = HYPOTHESIS_DIR / f"{stem}_raw.txt"

        if not hyp_file.exists():
            raise FileNotFoundError(f"Missing hypothesis: {hyp_file}")

        reference = ref_file.read_text(encoding="utf-8")
        hypothesis = hyp_file.read_text(encoding="utf-8")

        metrics = evaluator.evaluate(reference, hypothesis)

        results.append({
            "file": ref_file.name,
            **metrics,
            "individual_target_met": metrics["raw_wer"] < THRESHOLD
        })

    total_words = sum(r["reference_words"] for r in results)
    total_errors = sum(
        r["raw_substitutions"] +
        r["raw_deletions"] +
        r["raw_insertions"]
        for r in results
    )

    corpus_wer = total_errors / total_words * 100 if total_words else 0
    passing = sum(r["individual_target_met"] for r in results)

    csv_path = OUTPUT_DIR / "synthetic_wer_results.csv"
    json_path = OUTPUT_DIR / "synthetic_evaluation_metadata.json"

    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=results[0].keys())
        writer.writeheader()
        writer.writerows(results)

    metadata = {
        "evaluation_type": "synthetic_audio_evaluation",
        "dataset_status": "synthetic_evaluation",
        "audio_source": "ElevenLabs-generated synthetic speech",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "model": "small",
        "recordings_evaluated": len(results),
        "individual_threshold_percent": THRESHOLD,
        "individual_recordings_passing": passing,
        "individual_recordings_failing": len(results) - passing,
        "all_individual_targets_met": passing == len(results),
        "corpus_raw_wer_percent": round(corpus_wer, 4),
        "individual_results": results,
        "limitations": [
            "This is a synthetic audio evaluation, not a real-world clinical test.",
            "It is separate from the client-provided development dataset.",
            "Synthetic speech may not represent natural clinical dictation."
        ]
    }

    json_path.write_text(json.dumps(metadata, indent=4), encoding="utf-8")

    print("\n========== SYNTHETIC AUDIO WER RESULTS ==========")
    for row in results:
        status = "PASS" if row["individual_target_met"] else "FAIL"
        print(f"{row['file']}: Raw WER = {row['raw_wer']:.2f}% | {status}")

    print("-----------------------------------------------")
    print(f"Individual recordings passing: {passing}/10")
    print(f"Individual recordings failing: {10 - passing}/10")
    print(f"Corpus Raw WER: {corpus_wer:.2f}%")
    print(f"All individual targets met: {passing == 10}")
    print(f"CSV: {csv_path}")
    print(f"JSON: {json_path}")
    print("================================================")


if __name__ == "__main__":
    main()
