# HealthFirst Diagnostics -- Medical Audio Transcription and Offline SOAP Generation

An AI-powered medical audio processing pipeline built using **Python,
OpenAI Whisper, PyTorch, and JiWER**.

The system converts medical audio recordings into text, cleans selected
medical terminology, generates structured SOAP notes using an **offline
rule-based formatter**, and evaluates transcription performance using
Word Error Rate (WER).

This project was developed as part of the Cynaris Solutions AI/ML
internship client project for HealthFirst Diagnostics.

> **Current implementation:** SOAP note generation is performed locally
> by a deterministic Python formatter. Groq and LangChain were used in
> earlier project iterations but are not required by the current SOAP
> workflow.

------------------------------------------------------------------------

## 1. Project Overview

The objective is to develop a medical audio documentation pipeline that:

-   Transcribes clinical audio recordings using a locally running
    Whisper model.
-   Expands commonly used medical abbreviations.
-   Corrects selected medical spelling errors.
-   Converts cleaned transcripts into structured SOAP notes using an
    offline formatter.
-   Evaluates transcription accuracy against supplied reference
    transcripts.
-   Provides a command-line interface for individual and batch audio
    processing.

The application is a prototype for documentation support. It is not a
diagnostic system and does not replace qualified clinical review.

## 2. Key Features

### Week 1 -- Medical Audio Transcription and Evaluation

-   **Medical Audio Transcription:** Converts audio recordings into text
    using OpenAI Whisper.
-   **Batch Processing:** Processes multiple audio files automatically.
-   **CPU and GPU Support:** Supports CPU execution and CUDA
    acceleration when compatible hardware and PyTorch are available.
-   **Raw and Cleaned Transcripts:** Saves transcription outputs
    separately.
-   **WER Evaluation:** Calculates Word Error Rate using JiWER.
-   **Normalized WER:** Provides supplementary evaluation after text
    normalization.
-   **CSV Reports:** Saves per-recording and aggregate evaluation
    results.

### Week 3 -- Medical Term Cleaning

-   **Abbreviation Expansion:** Expands selected abbreviations such as
    BP, HR, RR, SOB, HTN, DM, and H/O.
-   **Medical Spelling Correction:** Corrects selected known spelling
    errors.
-   **Terminology Normalization:** Handles selected medical terminology
    variations.
-   **Rule-Based Processing:** Uses Python regular expressions and
    predefined correction dictionaries.
-   **Raw Transcript Preservation:** Keeps the original transcript
    separate from cleaned output.

### Week 4 -- SOAP Note Formatter Development

The initial project iteration used Groq through LangChain for LLM-based
SOAP formatting. The current implementation has been changed to an
offline rule-based formatter.

-   **Offline SOAP Formatting:** Uses Python rules to organize
    transcript content.
-   **Structured Documentation:** Produces Subjective, Objective,
    Assessment, and Plan sections.
-   **Missing Information Handling:** Uses `Not mentioned` when
    information is unavailable in the transcript.
-   **No Groq Dependency:** The current SOAP formatter does not require
    a Groq API key or LangChain API call.
-   **Batch Compatibility:** SOAP notes are generated as part of the
    single-file and batch CLI pipeline.
-   **Output Management:** Stores SOAP notes separately from
    transcripts.

The formatter is deterministic, but complex or mixed clinical sentences
may be classified incorrectly. Generated notes require human review.

### Week 5 -- Testing and Integration

-   Unit tests for medical text cleaning.
-   SOAP formatter tests.
-   Pipeline integration tests.
-   Input validation and error handling.
-   Real audio end-to-end pipeline verification.
-   Batch SOAP generation verification.

### Week 6 -- Neutral-Prompt Transcription Evaluation

-   Evaluated 10 supplied recordings using the Whisper `small.en` model.
-   Used the recorded neutral medical prompt experiment.
-   Calculated per-recording and corpus-level raw and normalized WER.
-   Saved experiment-specific CSV results and JSON metadata.
-   Preserved raw transcription outputs for reproducible evaluation.
-   Achieved corpus raw WER of **7.767%** and corpus normalized WER of
    **5.3571%** on the supplied development dataset.
-   All 10 recordings achieved individual raw WER below the 15%
    threshold.

### Week 8 -- Final CLI and Offline SOAP Verification

-   Verified single-recording CLI processing.
-   Verified batch CLI processing on 10 supplied audio recordings.
-   Confirmed 10 successful recordings and 0 failures.
-   Verified generation of 10 raw transcripts, 10 cleaned transcripts,
    and 10 SOAP notes.
-   Verified the custom `--output-dir` option with a single-file run.
-   Confirmed that the current SOAP formatter runs without a Groq API
    call.
-   Latest regression test result: **21 passed**.

## 3. Technology Stack

  Component                 Technology
  ------------------------- ----------------------------------------------------
  Programming Language      Python
  Speech Recognition        OpenAI Whisper
  Deep Learning Framework   PyTorch
  Audio Processing          FFmpeg
  Medical Text Cleaning     Python, Regular Expressions
  SOAP Generation           Offline rule-based Python formatter
  Evaluation                JiWER
  Configuration             python-dotenv, where used by project configuration
  Hardware Acceleration     CPU / CUDA-enabled GPU
  Automated Testing         pytest
  Interface                 Command-Line Interface (CLI)

## 4. Hardware Compatibility

The application supports:

-   **CPU:** Runs on systems without a supported GPU.
-   **GPU:** Uses CUDA acceleration when compatible NVIDIA hardware and
    CUDA-enabled PyTorch are available.

Processing speed depends on the selected Whisper model and available
hardware resources.

Whisper transcription runs locally after the required model files are
available. The first model download may require internet access. The
current SOAP formatting stage is offline and does not require Groq
credentials.

A fully network-disconnected end-to-end execution has not been
separately certified.

## 5. Project Structure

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
├── models/
├── notebooks/
├── outputs/
│   ├── held_out_synthetic/
│   ├── week6/
│   └── other experiment outputs
├── src/
│   ├── audio_loader.py
│   ├── transcriber.py
│   ├── medical_cleaner.py
│   ├── soap_formatter.py
│   ├── pipeline.py
│   ├── evaluation.py
│   ├── batch_evaluation.py
│   ├── batch_transcription.py
│   ├── batch_soap_processing.py
│   ├── batch_soap_formatter.py
│   └── evaluate_synthetic.py
├── tests/
│   ├── conftest.py
│   ├── test_medical_cleaner.py
│   ├── test_soap_formatter.py
│   └── test_pipeline.py
├── main.py
├── requirements.txt
├── .env.example
├── .gitignore
├── README.md
└── FINAL_PROJECT_SUBMISSION.md
```

The tree shows the principal project files. Retained experiment outputs
and optional folders may contain additional files.

## 6. Installation and Setup

### 6.1 Clone the Repository

``` bash
git clone <your-repository-url>
cd HealthFirst-Diagnostics
```

### 6.2 Create a Virtual Environment

``` bash
python -m venv venv
```

Activate it:

**Windows:**

``` powershell
venv\Scripts\activate
```

**Linux / macOS / WSL:**

``` bash
source venv/bin/activate
```

### 6.3 Install Dependencies

``` bash
pip install -r requirements.txt
```

Install FFmpeg if it is not already available.

**Ubuntu / WSL:**

``` bash
sudo apt update
sudo apt install ffmpeg
```

### 6.4 Configure PyTorch

Install a PyTorch build compatible with your system.

For GPU execution, install a CUDA-enabled PyTorch build compatible with
your NVIDIA GPU drivers.

Official instructions:

https://pytorch.org/get-started/locally/

### 6.5 API Configuration

The current offline SOAP formatter does **not** require a Groq API key.
Earlier versions used Groq and LangChain, but those are not part of the
current SOAP generation path.

Do not commit `.env` files or expose API credentials. If other optional
project components require environment variables, configure them locally
and follow their respective instructions.

## 7. Usage

### 7.1 Add Audio Recordings

Place medical audio files inside:

``` text
data/audio/
```

The CLI supports these extensions:

`.wav`, `.mp3`, `.m4a`, `.flac`, `.ogg`, `.webm`, `.mpeg`, `.mpga`

### 7.2 Run the Command-Line Interface

Display available options:

``` bash
python main.py --help
```

### 7.3 Process a Single Audio Recording

``` bash
python main.py data/audio/aiml_medical_audio_01.mp3 \
  --model small \
  --output-dir outputs/single_run
```

This executes:

1.  Local Whisper transcription.
2.  Medical terminology cleaning.
3.  Offline SOAP note formatting.
4.  Saving raw transcript, cleaned transcript, and SOAP note.

Generated files:

``` text
outputs/single_run/
├── transcripts/
│   ├── aiml_medical_audio_01_raw.txt
│   └── aiml_medical_audio_01_cleaned.txt
└── soap_notes/
    └── aiml_medical_audio_01_soap.txt
```

### 7.4 Run Batch Audio-to-SOAP Processing

``` bash
python main.py --batch \
  --audio-dir data/audio \
  --model small \
  --output-dir final_results
```

This performs the complete workflow for each supported audio file:

1.  Transcribes audio using Whisper.
2.  Cleans selected medical terminology.
3.  Generates a SOAP note using the offline formatter.
4.  Saves raw and cleaned transcripts.
5.  Saves the SOAP note.
6.  Writes `batch_summary.csv`.

The verified Week 8 batch run processed 10 recordings successfully with
0 failures.

### 7.5 Choose a Different Output Directory

The `--output-dir` option controls where the pipeline saves its outputs.

Example:

``` bash
python main.py data/audio/aiml_medical_audio_01.mp3 \
  --model small \
  --output-dir outputs/custom_run
```

### 7.6 Run WER Evaluation

The project includes batch evaluation code:

``` bash
python -m src.batch_evaluation
```

The Week 6 evaluation can be reproduced with the recorded experiment
arguments:

``` bash
python -m src.batch_evaluation \
  --model small.en \
  --prompt neutral_medical \
  --dataset-version client-pack-v1 \
  --expected-count 10
```

The saved Week 6 evidence is located at:

``` text
outputs/week6/neutral_prompt_20261224T143505Z_07ed7f/
├── experiment_metadata.json
└── wer_results.csv
```

### 7.7 Run the Automated Tests

``` bash
pytest -q
```

Latest reported result:

``` text
21 passed in 40.10s
```

## 8. System Workflow

### Complete Processing Pipeline

``` text
           Medical Audio File
                   |
                   v
              Audio Loading
                   |
                   v
           Local Whisper Model
                   |
                   v
             Raw Transcript
                   |
                   v
          Medical Text Cleaner
                   |
                   v
           Cleaned Transcript
                   |
                   v
        Offline SOAP Formatter
                   |
                   v
                SOAP Note
                   |
                   v
             Save All Outputs
```

### SOAP Note Structure

  -----------------------------------------------------------------------
  Section                             Description
  ----------------------------------- -----------------------------------
  Subjective                          Patient-reported symptoms,
                                      complaints, and relevant history
                                      stated in the transcript

  Objective                           Explicitly documented measurements,
                                      examination findings, and test
                                      results

  Assessment                          Clinical assessments or impressions
                                      explicitly present in the
                                      transcript

  Plan                                Explicitly documented treatments,
                                      medications, investigations, and
                                      follow-up
  -----------------------------------------------------------------------

If a section has no supported information in the transcript, the
formatter uses **Not mentioned**.

The rule-based formatter does not guarantee correct classification of
every sentence. Human review is required.

## 9. Medical Text Cleaning

The medical text cleaner uses rule-based processing.

### Abbreviation Expansion

  Abbreviation   Expansion
  -------------- ---------------------
  BP             Blood pressure
  HR             Heart rate
  RR             Respiratory rate
  SOB            Shortness of breath
  HTN            Hypertension
  DM             Diabetes mellitus
  H/O            History of
  C/O            Complains of

### Selected Spelling Corrections

  Input          Corrected Term
  -------------- ----------------
  Hypertention   Hypertension
  Tachicardia    Tachycardia
  Diabates       Diabetes
  Pnuemonia      Pneumonia
  Telophibular   Talofibular

These corrections are limited to predefined terms. The cleaner is not a
general medical spell-checker and does not independently verify clinical
facts.

## 10. Transcription Evaluation Methodology

### 10.1 Evaluation Dataset

The Week 6 evaluation used 10 supplied medical audio recordings and
their corresponding reference transcripts.

The reference transcripts have not been independently human-verified
against every audio recording. This is a limitation when interpreting
the WER results.

The supplied dataset is a development dataset. It is not an
independently reserved held-out clinical test set.

### 10.2 Word Error Rate (WER)

Word Error Rate measures the difference between a reference transcript
and the Whisper-generated transcript.

**Formula:**

``` text
WER = ((S + D + I) / N) × 100
```

Where:

-   **S -- Substitutions:** Reference words replaced by incorrect words.
-   **D -- Deletions:** Reference words omitted by the system.
-   **I -- Insertions:** Additional words generated by the system.
-   **N -- Reference Words:** Total number of words in the reference
    transcript.

### 10.3 Raw and Normalized WER

**Raw WER** - Compares the original Whisper transcription with the
reference transcript. - Preserves original textual differences. - Used
as the primary individual-recording acceptance metric.

**Normalized WER** - Compares transcripts after selected text
normalization. - Accounts for selected formatting and representation
differences. - Used as a supplementary diagnostic metric.

Normalized WER does not replace raw WER.

### 10.4 Corpus-Level Calculation

Corpus WER aggregates error counts and reference word counts across all
recordings.

``` text
Corpus WER =
(Total Substitutions + Total Deletions + Total Insertions)
---------------------------------------------------------- × 100
                  Total Reference Words
```

This is not the simple arithmetic average of individual recording WER
percentages.

## 11. Quantitative Evaluation Results

### 11.1 Week 6 -- Final Development Dataset Evaluation

The final Week 6 evaluation used the Whisper `small.en` model on 10
supplied medical audio recordings.

**Experiment settings**

  Setting                 Value
  ----------------------- -----------------------------------
  Whisper Model           `small.en`
  Language                English
  Prompt Strategy         Neutral medical prompt
  Dataset Label           `client-pack-v1`
  Recordings Evaluated    10
  Primary Metric          Individual Raw WER
  Supplementary Metrics   Corpus Raw WER and Normalized WER

**Overall Week 6 results**

  Metric                                                        Result
  ---------------------------------- ---------------------------------
  Recordings Evaluated                                              10
  Individual Recordings Passing                                  10/10
  Individual Recordings Failing                                      0
  Corpus Raw WER                                                7.767%
  Corpus Normalized WER                                        5.3571%
  Individual Acceptance Target                               Below 15%
  Individual Recording Requirement     Met on this development dataset

**Per-recording results**

  Recording     Raw WER   Normalized WER Result
  ----------- --------- ---------------- --------
  Audio 01        6.67%           11.76% PASS
  Audio 02       10.00%            0.00% PASS
  Audio 03        6.45%            2.86% PASS
  Audio 04       13.51%           10.26% PASS
  Audio 05        9.68%            0.00% PASS
  Audio 06       12.90%           12.12% PASS
  Audio 07        7.41%            6.90% PASS
  Audio 08        6.67%            6.25% PASS
  Audio 09        3.23%            3.03% PASS
  Audio 10        0.00%            0.00% PASS

All 10 recordings achieved individual raw WER below 15% in this
evaluation.

**Evidence location**

``` text
outputs/week6/neutral_prompt_20261224T143505Z_07ed7f/
├── experiment_metadata.json
└── wer_results.csv
```

The metadata identifies the dataset as a development dataset and records
that it is not an independent held-out test set.

### 11.2 Additional Synthetic Audio Evaluation

An additional evaluation used 10 medical dictation recordings generated
with ElevenLabs.

**Evaluation configuration**

  Setting                Value
  ---------------------- ---------------------------------------
  Audio Recordings       10
  Audio Source           ElevenLabs-generated synthetic speech
  Whisper Model          `small`
  Primary Metric         Individual Raw WER
  Acceptance Threshold   Below 15%

**Per-recording results**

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

**Overall synthetic evaluation results**

  Metric                               Result
  ------------------------------- -----------
  Recordings Evaluated                     10
  Individual Recordings Passing         10/10
  Individual Recordings Failing             0
  Corpus Raw WER                        8.12%
  Individual Raw WER Target         Below 15%

**Evidence files**

``` text
src/evaluate_synthetic.py
outputs/held_out_synthetic/
├── synthetic_wer_results.csv
└── synthetic_evaluation_metadata.json
```

The recordings were generated synthetically. They are not independently
collected real-world clinical recordings and must not be represented as
independent clinical validation or as a genuine real-world held-out
clinical test set.

### 11.3 Evaluation Limitations

-   The supplied Week 6 dataset is a development dataset.
-   The additional ElevenLabs recordings use synthetic speech.
-   Reference transcripts require human verification against the
    corresponding audio.
-   WER measures textual differences and does not establish medical
    correctness.
-   Results on these recordings do not establish performance on unseen
    speakers, accents, recording devices, or clinical environments.
-   Independent real-world clinical held-out evaluation remains pending.

## 12. SOAP Generation and Testing Results

### 12.1 SOAP Batch Processing

The current offline SOAP formatter is integrated into the CLI pipeline.

The verified Week 8 batch run produced:

  Metric                            Result
  ------------------------------- --------
  Audio recordings processed            10
  Successful processing runs            10
  Failed processing runs                 0
  Raw transcripts generated             10
  Cleaned transcripts generated         10
  SOAP notes generated                  10

The generated files are stored in `final_results/`.

This verifies successful processing and file generation, not independent
clinical accuracy of the notes.

### 12.2 Automated Testing

The latest automated regression test suite result:

``` text
21 passed in 40.10s
```

Tests cover medical text cleaning, SOAP formatting, and pipeline
behavior.

### 12.3 End-to-End CLI Verification

The current pipeline was exercised with a medical audio recording and
through batch processing.

Verified stages:

1.  Whisper transcription.
2.  Medical terminology cleaning.
3.  Offline SOAP note formatting.
4.  Saving raw transcript, cleaned transcript, and SOAP note.
5.  Batch summary generation.

A separate single-file run verified the custom output-directory option.

The offline SOAP formatter does not require a Groq API key. However, the
API-key-unset test does not by itself prove that all application
components have been tested with all network access physically disabled.

## 13. Model and System Limitations

### Speech Recognition Limitations

-   Transcription accuracy depends on audio quality, microphone quality,
    background noise, speaker accent, and speaking speed.
-   Whisper may misrecognize specialized medical terms, abbreviations,
    numbers, and measurement units.
-   Incomplete or unclear spoken phrases may result in incomplete
    transcripts.
-   Performance on the evaluated recordings does not guarantee
    equivalent performance on unseen clinical recordings.
-   The supplied Week 6 dataset is not an independent held-out clinical
    test set.
-   The additional ElevenLabs evaluation uses synthetic speech.

### Medical Cleaning Limitations

-   The medical cleaner only corrects predefined terms.
-   It cannot correct every speech-recognition error.
-   Incorrect automatic substitutions may change the meaning of a
    medical phrase.
-   It does not independently validate medical facts or clinical
    correctness.

### SOAP Generation Limitations

-   The current formatter uses deterministic rules and may misclassify
    complex or mixed sentences.
-   Missing or ambiguous information in the transcript can affect SOAP
    section assignment.
-   The quality of SOAP notes depends on the quality and completeness of
    the input transcript.
-   A successfully generated note does not prove clinical accuracy.

### Deployment and Evaluation Limitations

-   Whisper model files must be available locally; initial model
    downloads may require internet access.
-   A fully network-disabled end-to-end run has not been separately
    certified.
-   WER measures textual differences, not clinical correctness or
    semantic equivalence.
-   The application is a CLI-based processing prototype, not a complete
    multi-user clinical deployment platform.
-   A graphical user interface is not included in the current
    deliverable.
-   Independent real-world clinical evaluation and clinician validation
    remain pending.

**Responsible Use:** All generated transcripts and SOAP notes must be
reviewed by qualified clinical personnel before use in patient care.

## 14. Future Improvements

-   Evaluate the system on a separately reserved, independently verified
    clinical test dataset.
-   Improve medical terminology recognition using domain-specific
    vocabulary.
-   Introduce confidence-based medical spelling correction.
-   Add SOAP quality evaluation using clinician-reviewed reference
    notes.
-   Improve clinical entity extraction and section classification.
-   Add human review and correction functionality.
-   Consider a user-friendly interface if required for a future
    deployment.
-   Explore speaker diarization and structured clinical documentation.
-   Evaluate performance across different accents and recording
    environments.
-   Perform a controlled fully offline test with model files pre-cached
    and network access disabled.

## 15. Reviewer Guide and Acknowledgements

### Where reviewers should look first

1.  Run `python main.py --help` to view CLI options.
2.  Run the single-recording command in Section 7.
3.  Open `final_results/batch_summary.csv` to inspect the 10-recording
    batch result.
4.  Inspect matching raw transcript, cleaned transcript, and SOAP note
    files under `final_results/`.
5.  Inspect Week 6 evaluation metadata and results under
    `outputs/week6/neutral_prompt_20261224T143505Z_07ed7f/`.
6.  Inspect synthetic evaluation evidence under
    `outputs/held_out_synthetic/`.
7.  Run `pytest -q` to execute the automated tests.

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

### Acknowledgements

Developed as part of the AI/ML internship at **Cynaris Solutions**, for
the HealthFirst Diagnostics client project.

**Project Focus:** Medical Speech Recognition, Audio Transcription,
Medical NLP, Medical Terminology Cleaning, SOAP Note Generation, and
Model Evaluation.
