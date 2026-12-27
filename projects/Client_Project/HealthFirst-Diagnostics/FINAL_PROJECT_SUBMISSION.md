# HealthFirst Diagnostics

## Week 8 -- Final Project Submission Report

**Internship:** AI/ML Internship, Cynaris Solutions\
**Client project:** HealthFirst Diagnostics\
**Project type:** Medical audio transcription and SOAP note generation\
**Submission:** Week 8

------------------------------------------------------------------------

## 1. Project Overview

HealthFirst Diagnostics is a command-line medical audio processing
pipeline developed as part of the Cynaris Solutions AI/ML internship.

The system accepts medical audio recordings and performs the following
workflow:

1.  Transcribes audio locally using OpenAI Whisper.
2.  Cleans selected medical terminology, abbreviations, and predefined
    spelling errors.
3.  Converts the cleaned transcript into a structured SOAP note using an
    offline, rule-based formatter.
4.  Saves raw transcripts, cleaned transcripts, SOAP notes, and batch
    summaries.
5.  Evaluates transcription performance using Word Error Rate (WER).

The project is a prototype intended to support clinical documentation
workflows. It is not a replacement for clinician review or a validated
clinical system.

## 2. Implemented Features

### 2.1 Local medical audio transcription

-   Uses OpenAI Whisper running locally through the Python application.
-   Supports model selection through the CLI.
-   Supports CPU execution and CUDA acceleration when compatible
    hardware and PyTorch are available.
-   Saves the original Whisper output as a raw transcript.

### 2.2 Medical terminology cleaning

-   Expands selected medical abbreviations.
-   Corrects a predefined set of medical spelling errors.
-   Uses Python rules, regular expressions, and correction dictionaries.
-   Preserves the raw transcript separately from the cleaned transcript.

### 2.3 Offline SOAP note generation

-   Formats cleaned transcripts into Subjective, Objective, Assessment,
    and Plan sections.
-   Uses a deterministic, rule-based Python formatter.
-   Does not call Groq or LangChain to generate SOAP notes in the
    current implementation.
-   Uses "Not mentioned" when information for a section is not available
    in the transcript.
-   Does not intentionally infer missing diagnoses, measurements,
    medications, or treatment plans.

The formatter is rule-based and may misclassify complex or mixed
clinical sentences. Generated notes must be reviewed by qualified
clinical personnel.

### 2.4 Command-line interface

The CLI supports: - Processing one audio file. - Processing all
supported files in a directory using batch mode. - Selecting a Whisper
model. - Choosing a custom output directory.

### 2.5 Evaluation and testing

-   Uses JiWER to calculate Word Error Rate.
-   Retains raw and normalized WER results where available.
-   Includes automated tests using pytest.
-   Includes batch processing summaries in CSV format.

## 3. Technology Stack

  -----------------------------------------------------------------------
  Component                           Technology
  ----------------------------------- -----------------------------------
  Programming language                Python

  Speech recognition                  OpenAI Whisper

  Deep learning framework             PyTorch

  GPU acceleration                    CUDA, when available

  Audio decoding                      FFmpeg

  Medical text cleaning               Python, regular expressions,
                                      predefined dictionaries

  SOAP generation                     Offline rule-based Python formatter

  WER evaluation                      JiWER

  Automated testing                   pytest

  Interface                           Command-line interface (CLI)
  -----------------------------------------------------------------------

**Implementation note:** Earlier project iterations used Groq and
LangChain for SOAP generation. The current Week 8 implementation uses an
offline rule-based formatter. Groq is not required for the current SOAP
generation workflow.

## 4. System Workflow

``` text
                 Medical audio file
                         |
                         v
                   Audio loading
                         |
                         v
                Local Whisper model
                         |
                         v
                  Raw transcript
                         |
                         v
               Medical text cleaner
                         |
                         v
                Cleaned transcript
                         |
                         v
              Offline SOAP formatter
                         |
                         v
                    SOAP note
                         |
                         v
                  Save all outputs
```

### SOAP note structure

  -----------------------------------------------------------------------
  Section                             Purpose
  ----------------------------------- -----------------------------------
  Subjective                          Patient-reported symptoms,
                                      complaints, and history stated in
                                      the transcript

  Objective                           Measurements, examination findings,
                                      and test results explicitly stated

  Assessment                          Clinical assessment or impression
                                      explicitly present in the
                                      transcript

  Plan                                Treatments, investigations,
                                      medications, or follow-up
                                      explicitly stated
  -----------------------------------------------------------------------

When the transcript does not contain information for a section, the
formatter uses "Not mentioned". This is a formatting safeguard, not a
guarantee that every clinical detail is classified correctly.

## 5. Project Structure and Important Deliverables

The principal project files include:

``` text
HealthFirst-Diagnostics/
├── data/
│   ├── audio/
│   └── reference_transcripts/
├── docs/
│   └── week7/
│       └── CRITERIA_AND_GAP_REPORT.md
├── final_results/
│   ├── batch_summary.csv
│   ├── transcripts/
│   │   ├── *_raw.txt
│   │   └── *_cleaned.txt
│   └── soap_notes/
│       └── *_soap.txt
├── outputs/
│   ├── held_out_synthetic/
│   └── week6/
├── src/
│   ├── transcriber.py
│   ├── medical_cleaner.py
│   ├── soap_formatter.py
│   ├── pipeline.py
│   ├── batch_evaluation.py
│   └── evaluate_synthetic.py
├── tests/
├── main.py
├── requirements.txt
├── README.md
└── FINAL_PROJECT_SUBMISSION.md
```

The exact contents of optional folders may vary as experiments and test
outputs are retained.

### Final batch output evidence

The verified `final_results/` directory contains: - 10 raw transcript
files. - 10 cleaned transcript files. - 10 SOAP note files. - 1 batch
summary CSV.

The batch summary lists all 10 recordings with `SUCCESS` status and no
recorded processing errors.

## 6. Installation and Setup

### 6.1 Create and activate a virtual environment

``` bash
python -m venv venv
```

Linux / macOS / WSL:

``` bash
source venv/bin/activate
```

Windows:

``` powershell
venv\Scripts\activate
```

### 6.2 Install dependencies

``` bash
pip install -r requirements.txt
```

Install FFmpeg if it is not already available. On Ubuntu/WSL:

``` bash
sudo apt update
sudo apt install ffmpeg
```

Install a PyTorch build compatible with the machine. For CUDA
acceleration, use a CUDA-enabled PyTorch build compatible with the
installed NVIDIA driver.

### 6.3 Model availability

Whisper model files must be available locally. The first model download
may require internet access. Subsequent local inference can use cached
model files. A fully network-disconnected end-to-end run has not been
separately certified in this report.

## 7. CLI Usage

Display available options:

``` bash
python main.py --help
```

Process one recording:

``` bash
python main.py data/audio/aiml_medical_audio_01.mp3 \
  --model small \
  --output-dir outputs/single_run
```

Batch-process the supplied audio directory:

``` bash
python main.py --batch \
  --audio-dir data/audio \
  --model small \
  --output-dir final_results
```

The batch workflow creates transcript and SOAP-note subdirectories and a
`batch_summary.csv` file in the selected output directory.

### Single-recording output structure

``` text
outputs/single_run/
├── transcripts/
│   ├── aiml_medical_audio_01_raw.txt
│   └── aiml_medical_audio_01_cleaned.txt
└── soap_notes/
    └── aiml_medical_audio_01_soap.txt
```

### Batch output structure

``` text
final_results/
├── batch_summary.csv
├── transcripts/
│   ├── aiml_medical_audio_01_raw.txt
│   ├── aiml_medical_audio_01_cleaned.txt
│   └── ... (remaining recordings)
└── soap_notes/
    ├── aiml_medical_audio_01_soap.txt
    └── ... (remaining recordings)
```

## 8. Week 6 -- Supplied Development Dataset Evaluation

The Week 6 evaluation used 10 supplied medical audio recordings and
their corresponding reference transcripts. The Whisper `small.en` model
was evaluated using the recorded neutral medical prompt experiment.

### Overall results

  Metric                                Result
  ------------------------------- ------------
  Recordings evaluated                      10
  Whisper model                     `small.en`
  Corpus raw WER                        7.767%
  Corpus normalized WER                5.3571%
  Individual raw WER threshold       Below 15%
  Individual recordings passing          10/10
  Individual recordings failing              0

### Individual raw WER results

  Recording     Raw WER Result
  ----------- --------- --------
  Audio 01        6.67% PASS
  Audio 02       10.00% PASS
  Audio 03        6.45% PASS
  Audio 04       13.51% PASS
  Audio 05        9.68% PASS
  Audio 06       12.90% PASS
  Audio 07        7.41% PASS
  Audio 08        6.67% PASS
  Audio 09        3.23% PASS
  Audio 10        0.00% PASS

All 10 recordings in this supplied development evaluation achieved an
individual raw WER below 15%.

### Evidence location

``` text
outputs/week6/neutral_prompt_20261224T143505Z_07ed7f/
├── experiment_metadata.json
└── wer_results.csv
```

The metadata labels this as `development_dataset` and records that it is
not an independent held-out test set.

**Interpretation:** These results show performance on the supplied
development recordings only. The reference transcripts require human
verification against their corresponding audio. The results do not
establish generalization to unseen speakers, accents, devices, or
clinical environments.

## 9. Additional Synthetic Audio Evaluation

An additional experiment used 10 medical dictation recordings generated
using ElevenLabs. This is supplementary synthetic-speech evidence and is
separate from the supplied development dataset.

### Evaluation configuration

  Setting                Value
  ---------------------- ---------------------------------------
  Recordings             10
  Audio source           ElevenLabs-generated synthetic speech
  Whisper model          `small`
  Primary metric         Individual raw WER
  Acceptance threshold   Below 15%

### Individual results

  Recording      Raw WER Result
  ------------ --------- --------
  heldout_01       2.99% PASS
  heldout_02       8.06% PASS
  heldout_03      10.17% PASS
  heldout_04       5.00% PASS
  heldout_05       9.26% PASS
  heldout_06      12.28% PASS
  heldout_07      10.00% PASS
  heldout_08       9.84% PASS
  heldout_09       8.47% PASS
  heldout_10       6.45% PASS

### Overall synthetic results

  Metric                               Result
  ------------------------------- -----------
  Recordings evaluated                     10
  Individual recordings passing         10/10
  Individual recordings failing             0
  Corpus raw WER                        8.12%
  Individual raw WER target         Below 15%

Evidence files:

``` text
src/evaluate_synthetic.py
outputs/held_out_synthetic/
├── synthetic_wer_results.csv
└── synthetic_evaluation_metadata.json
```

**Limitation:** These recordings are generated speech, not independently
collected real-world clinical recordings. This experiment must not be
described as independent clinical validation or as a real-world held-out
clinical test.

## 10. Week 8 Batch CLI Verification

The complete CLI batch workflow was run against the 10 files in
`data/audio/`.

### Verified results

  Metric                                                     Result
  ----------------------------- -----------------------------------
  Audio files discovered                                         10
  Successfully processed                                         10
  Failed                                                          0
  Raw transcripts created                                        10
  Cleaned transcripts created                                    10
  SOAP notes created                                             10
  Batch summary                   `final_results/batch_summary.csv`

The batch summary CSV was inspected. Every recording has `SUCCESS`
status, and the raw transcript, cleaned transcript, and SOAP note paths
are populated.

A separate single-file CLI test also confirmed that `--output-dir`
writes the three generated files to the selected custom output
directory.

## 11. Offline SOAP Verification and Automated Tests

### Offline SOAP implementation

The current SOAP formatter is implemented in Python using deterministic
rules. It does not require a Groq API key or LangChain API call to
format a note.

The pipeline's SOAP stage was executed successfully as part of the
current CLI workflow. A previous CLI check was also run with the Groq
API key unset and completed the transcription, cleaning, and SOAP
stages.

The Whisper model must already be available locally for inference
without a model download. The previous API-key-unset check does not by
itself prove that every part of the application has been tested with all
network access physically disabled.

### Automated test suite

The latest reported regression test result is:

``` text
21 passed in 40.10s
```

The tests cover the medical cleaner, SOAP formatter, and pipeline
behavior. Passing automated tests demonstrate the tested software
behavior; they do not establish clinical accuracy.

## 12. Known Limitations and Responsible Use

-   The supplied 10-recording evaluation is a development dataset, not
    an independently reserved clinical held-out test set.
-   The additional ElevenLabs evaluation uses synthetic speech and is
    not independent real-world clinical validation.
-   Reference transcripts require human verification against the
    corresponding audio.
-   WER measures textual differences and does not measure clinical
    correctness or semantic equivalence.
-   Medical terminology correction is limited to predefined rules and
    may not correct every recognition error.
-   Rule-based SOAP formatting may misclassify complex, ambiguous, or
    mixed sentences.
-   A successful transcription or SOAP generation does not establish
    that the content is medically accurate.
-   Whisper model files must be available locally; the first download
    may require internet access.
-   A fully network-disabled end-to-end run has not been separately
    certified.
-   The current deliverable is a CLI-based prototype, not a multi-user
    clinical deployment platform.
-   No graphical user interface is included in the current CLI
    deliverable.

**Responsible use:** All generated transcripts and SOAP notes must be
reviewed and corrected by qualified clinical personnel before any use in
patient care. The system must not independently diagnose patients or
determine treatment.

## 13. Future Improvements

1.  Evaluate the pipeline on a separately collected and independently
    verified clinical test dataset.
2.  Have qualified clinicians review transcription and SOAP outputs.
3.  Improve medical terminology correction with context-aware validation
    and confidence checks.
4.  Evaluate SOAP section classification using clinician-reviewed
    reference notes.
5.  Add a human review and correction workflow.
6.  Evaluate performance across accents, speakers, microphones, and
    noisy environments.
7.  Add speaker diarization where appropriate.
8.  Conduct a controlled fully offline test with model files pre-cached
    and network access disabled.
9.  Consider a user interface only if it is required for a future
    deployment workflow.

## 14. Reviewer Guide -- Where to Look First

Recommended review order:

1.  **Run the CLI:** `python main.py --help`
2.  **Run one recording:** use the single-file command in Section 7.
3.  **Review final batch evidence:** open
    `final_results/batch_summary.csv`.
4.  **Review generated artifacts:** inspect one raw transcript, its
    cleaned transcript, and the matching SOAP note under
    `final_results/`.
5.  **Review evaluation evidence:** inspect the Week 6 metadata and CSV
    under `outputs/week6/neutral_prompt_20261224T143505Z_07ed7f/`.
6.  **Review synthetic evaluation:** inspect
    `outputs/held_out_synthetic/`.
7.  **Run automated tests:** `pytest -q`.

### Short cover note

The HealthFirst Diagnostics submission contains a local Whisper
transcription pipeline, medical terminology cleaning, an offline
rule-based SOAP formatter, CLI single-file and batch processing,
evaluation evidence, and automated tests. Reviewers are encouraged to
start with the CLI, then inspect `final_results/batch_summary.csv` and
the corresponding transcript and SOAP files. The supplied
development-set and synthetic WER results are reported separately with
their limitations; independent real-world clinical held-out validation
remains pending.

## 15. Final Status

  -----------------------------------------------------------------------
  Deliverable                         Status
  ----------------------------------- -----------------------------------
  Local Whisper transcription         Implemented and exercised
  pipeline

  Medical terminology post-processing Implemented

  Offline SOAP note formatter         Implemented and exercised

  Single-file CLI                     Verified

  Batch CLI on 10 supplied audio      10 successful, 0 failed
  files

  Custom output directory             Verified with a single-file run

  Week 6 development-set WER target   10/10 individual recordings below
                                      15%

  Additional synthetic WER target     10/10 individual recordings below
                                      15%

  Automated regression tests          21 passed

  Independent real-world clinical     Pending
  held-out evaluation

  Clinician validation of generated   Pending
  SOAP notes

  Graphical user interface            Not included; current deliverable
                                      is CLI-based
  -----------------------------------------------------------------------

**Conclusion:** The current implementation provides the requested core
audio-to-transcript-to-SOAP CLI workflow and has been exercised on the
available 10-recording batch. The supplied development-set and
additional synthetic evaluation results meet the stated individual raw
WER threshold on their respective datasets. These results are not
independent clinical validation. Clinical review and evaluation on an
independently collected real-world dataset remain necessary.
