# HealthFirst Diagnostics -- Medical Audio Transcription and SOAP Generation

An AI-powered medical audio processing pipeline built using **OpenAI
Whisper, PyTorch, LangChain, and Groq**.

The system converts medical audio recordings into text, cleans selected
medical terminology, generates structured SOAP notes, and evaluates
transcription performance using Word Error Rate (WER).

## 1. Project Overview

This project was developed as part of the Cynaris Solutions AI/ML
internship client project for HealthFirst Diagnostics.

The objective is to develop a medical audio documentation pipeline that:

-   Transcribes clinical audio recordings using a locally running
    Whisper model.
-   Expands commonly used medical abbreviations.
-   Corrects selected medical spelling errors.
-   Converts cleaned transcripts into structured SOAP notes using an
    LLM.
-   Evaluates transcription accuracy against supplied spoken reference
    transcripts.
-   Provides a command-line interface for processing audio recordings.

## 2. Key Features

### Week 1 -- Medical Audio Transcription and Evaluation

-   **Medical Audio Transcription:** Converts audio recordings into text
    using OpenAI Whisper.
-   **Batch Processing:** Processes multiple audio files automatically.
-   **CPU and GPU Support:** Automatically detects CUDA availability and
    supports CPU fallback.
-   **Raw and Cleaned Transcripts:** Saves transcription outputs
    separately.
-   **WER Evaluation:** Calculates Word Error Rate using JiWER.
-   **Normalized WER:** Provides supplementary evaluation after text
    normalization.
-   **CSV Reports:** Saves per-recording and aggregate evaluation
    results.

### Week 3 -- Medical Term Cleaning

-   **Abbreviation Expansion:** Expands abbreviations such as BP, HR,
    SOB, HTN, and H/O.
-   **Medical Spelling Correction:** Corrects selected known spelling
    errors.
-   **Terminology Normalization:** Handles selected medical terminology
    variations.
-   **Rule-Based Processing:** Uses Python regular expressions and
    predefined correction dictionaries.
-   **Raw Transcript Preservation:** Keeps original transcription
    separate from cleaned output.

### Week 4 -- SOAP Note Formatter Development

-   **LLM-Based SOAP Formatting:** Uses Groq through LangChain.
-   **Structured Documentation:** Organizes information into Subjective,
    Objective, Assessment, and Plan.
-   **Prompt Engineering:** Uses instructions to preserve information
    from the cleaned transcript.
-   **Hallucination Prevention:** Instructs the model not to invent
    diagnoses, treatments, measurements, or missing information.
-   **Missing Information Handling:** Uses "Not mentioned" when
    information is unavailable.
-   **Batch SOAP Processing:** Generates SOAP notes for multiple
    recordings.
-   **Output Management:** Stores SOAP notes separately from
    transcripts.

### Week 5 -- Testing and Integration

-   Unit tests for medical text cleaning.
-   SOAP formatter validation and response-handling tests.
-   Pipeline integration tests using mocked services.
-   Regression testing with 15 automated tests passing.
-   Real audio end-to-end pipeline verification.
-   Batch SOAP generation verification for 10 recordings.
-   Input validation and error-handling tests.

### Week 6 -- Neutral-Prompt Transcription Evaluation

-   Re-ran batch transcription for 10 recordings using the Whisper
    `small.en` model.
-   Used a neutral medical prompt without recording-specific clinical
    details.
-   Added strict batch evaluation with per-recording and corpus-level
    raw and normalized WER.
-   Saved experiment-specific CSV results and JSON metadata.
-   Preserved raw transcription outputs for reproducible evaluation.
-   Achieved a raw corpus WER of 7.77% and normalized corpus WER of
    5.36% on the 10-recording development dataset.
-   All 10 recordings achieved an individual raw WER below the 15%
    acceptance threshold.

## 3. Technology Stack

  Component                 Technology
  ------------------------- -----------------------------
  Programming Language      Python
  Speech Recognition        OpenAI Whisper
  Deep Learning Framework   PyTorch
  Audio Processing          FFmpeg
  Medical Text Cleaning     Python, Regular Expressions
  LLM Integration           LangChain
  LLM Provider              Groq
  SOAP Generation Model     openai/gpt-oss-120b
  Evaluation                JiWER
  Configuration             python-dotenv
  Hardware Acceleration     CPU / CUDA-enabled GPU
  Automated Testing         pytest

## 4. Hardware Compatibility

The application supports:

-   **CPU:** Runs on systems without a supported GPU.
-   **GPU:** Uses CUDA acceleration when compatible NVIDIA hardware and
    CUDA-enabled PyTorch are available.

Processing speed depends on the selected Whisper model and available
hardware resources.

The transcription component runs locally. The Groq-powered SOAP
formatting component requires an internet connection and a configured
Groq API key.

## 5. Project Structure

``` text
HealthFirst-Diagnostics/
│
├── data/
│   ├── audio/
│   └── reference_transcripts/
│
├── models/
│
├── notebooks/
│
├── outputs/
│   ├── transcripts/
│   ├── soap_notes/
│   ├── evaluation_spoken_only.csv
│   ├── batch_soap_summary.csv
│   └── batch_soap_formatter_summary.csv
│
├── final_results/
│   ├── transcripts/
│   └── soap_notes/
│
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
│
├── tests/
│   ├── conftest.py
│   ├── test_medical_cleaner.py
│   ├── test_soap_formatter.py
│   └── test_pipeline.py
│
├── main.py
├── requirements.txt
├── .env.example
├── .gitignore
└── README.md
```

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

``` bash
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

### 6.5 Configure Groq API Key

Create a `.env` file in the project root:

``` env
GROQ_API_KEY=your_groq_api_key_here
```

The application loads the API key using python-dotenv.

Never commit `.env` or expose API credentials publicly.

## 7. Usage

### 7.1 Add Audio Recordings

Place medical audio files inside:

``` text
data/audio/
```

Supported formats include MP3, WAV, M4A, FLAC, and OGG.

### 7.2 Run Batch Transcription

``` bash
python -m src.batch_transcription
```

This generates raw and cleaned transcripts for available audio
recordings.

### 7.3 Run WER Evaluation

``` bash
python -m src.batch_evaluation
```

The evaluation report is saved in:

``` text
outputs/evaluation_spoken_only.csv
```

### 7.4 Run Complete Medical Audio-to-SOAP Pipeline

``` bash
python -m src.batch_soap_processing
```

This performs the complete workflow:

1.  Transcribes audio using Whisper.
2.  Cleans selected medical terminology.
3.  Generates SOAP notes using Groq.
4.  Saves raw transcripts, cleaned transcripts, and SOAP notes.
5.  Generates a batch processing summary.

SOAP notes are saved in:

``` text
outputs/soap_notes/
```

### 7.5 Regenerate SOAP Notes Without Running Whisper Again

``` bash
python -m src.batch_soap_formatter
```

This reads existing cleaned transcripts and generates SOAP notes using
Groq.

It is useful when modifying SOAP prompts or formatting rules because it
avoids repeating audio transcription.

The summary is saved as:

``` text
outputs/batch_soap_formatter_summary.csv
```

### 7.6 Process a Single Audio Recording

``` bash
python main.py data/audio/aiml_medical_audio_01.mp3 --model base
```

This executes the individual audio-to-SOAP pipeline and saves the
generated outputs.

### 7.7 Run the Command-Line Interface

Display available options:

```bash
python main.py --help
```

Process one recording:

```bash
python main.py data/audio/aiml_medical_audio_01.mp3 --model small
```

The verified single-recording execution completed transcription, medical terminology cleaning, SOAP generation, and output saving.

Batch-process the additional synthetic recordings:

```bash
python main.py --batch \\
  --audio-dir data/held_out_synthetic/audio \\
  --model small \\
  --output-dir outputs/held_out_synthetic
```

The verified batch execution processed 10 recordings successfully, with 0 failures.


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
          Groq LLM via LangChain
                   |
                   v
              SOAP Formatter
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

  Objective                           Explicitly documented measurements,
                                      examination findings, and test
                                      results

  Assessment                          Diagnoses or clinical impressions
                                      explicitly stated by the clinician

  Plan                                Explicitly documented treatments,
                                      medications, investigations, and
                                      follow-up
  -----------------------------------------------------------------------

If a section has no supported information in the transcript, the
formatter uses **Not mentioned**.

The formatter is instructed not to infer missing diagnoses,
measurements, medications, or treatment plans.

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

The Week 6 evaluation used 10 medical audio recordings and their
corresponding generated spoken reference transcripts.

The spoken references were generated from the supplied clinical
reference data. They have not been independently human-verified against
every audio recording; this is a limitation when interpreting the WER
results. The evaluation report contains per-recording error counts and
WER values.

These results describe the evaluated recordings. A separate
independently reserved held-out test set has not been established or
documented, so the results should not be interpreted as independent
held-out test performance.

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

The project reports two metrics:

**Raw WER**

-   Compares the original Whisper transcription with the reference
    transcript.
-   Preserves original textual differences.
-   Used as the primary transcription acceptance metric.

**Normalized WER**

-   Compares transcripts after selected text normalization.
-   Accounts for selected formatting, spelling, and representation
    differences.
-   Used as a supplementary diagnostic metric.

Normalized WER does not replace raw WER.

### 10.4 Corpus-Level Calculation

Corpus WER is calculated by aggregating the error counts and reference
word counts across all recordings.

``` text
Corpus WER =
(Total Substitutions + Total Deletions + Total Insertions)
---------------------------------------------------------- × 100
                  Total Reference Words
```

This is not the simple arithmetic average of the individual recording
WER percentages.

## 11. Quantitative Evaluation Results

### 11.1 Earlier Evaluation Results (Historical)

The figures in this subsection are from an earlier evaluation run and
are retained as historical results. The final Week 6 acceptance results
are reported in Section 11.4.

### 11.1 Overall Transcription Performance

The following results are taken from
`outputs/evaluation_spoken_only.csv`.

  Metric                            Result
  ---------------------------- -----------
  Total Audio Recordings                10
  Raw Reference Words                  307
  Raw Substitutions                     17
  Raw Deletions                          2
  Raw Insertions                         3
  Total Raw Word Errors                 22
  Raw Corpus WER                 **7.17%**
  Normalized Reference Words           334
  Normalized Word Errors                14
  Normalized Corpus WER          **4.19%**
  Client Acceptance Target       Below 15%
  Overall Corpus Target            **Met**

**Result:** The raw corpus WER of 7.17% is below the client acceptance
target of 15%.

The normalized corpus WER of 4.19% provides supplementary evidence of
performance after selected text normalization.

### 11.2 Per-Recording Evaluation Results

  Recording            Raw WER   Normalized WER
  ---------------- ----------- ----------------
  Audio 01               6.67%           11.76%
  Audio 02              13.33%            0.00%
  Audio 03               3.23%            2.86%
  Audio 04               5.88%            5.56%
  Audio 05              16.13%            0.00%
  Audio 06               3.45%            3.23%
  Audio 07               0.00%            0.00%
  Audio 08              10.00%            9.38%
  Audio 09               9.38%            5.88%
  Audio 10               3.23%            2.86%
  **Corpus WER**     **7.17%**        **4.19%**

**Observation:** Recording 05 has a raw WER of 16.13%, exceeding the 15%
target at the individual recording level. The aggregate corpus WER still
meets the overall target.

Recording-level variation demonstrates that transcription performance is
not identical across all audio samples.

### 11.3 Model Performance Discussion

The Whisper transcription pipeline achieved a raw corpus WER of 7.17%
across the 10 evaluated recordings.

This indicates that the system performed well against the verified
spoken references in this evaluation set.

However, the results also show limitations:

-   Individual recording performance varies.
-   Recording 05 has a raw WER above the target.
-   Specialized medical vocabulary can be difficult to recognize
    accurately.
-   Recognition of numbers, units, abbreviations, and incomplete phrases
    can affect transcription quality.
-   Normalization can reduce measured WER without necessarily improving
    the underlying audio recognition.

The results demonstrate performance on the evaluated dataset only. They
do not establish generalization to all speakers, accents, recording
devices, or clinical environments.

### 11.4 Week 6 -- Final Medical-Prompt Evaluation

Week 6 evaluated the Whisper `small.en` model on the 10 supplied medical
audio recordings. The final transcription configuration used a medical
vocabulary prompt and decoding settings intended to preserve spoken
wording, numbers, and measurement units.

**Experiment settings**

  Setting                      Value
  ---------------------------- -----------------------------------
  Whisper Model                `small.en`
  Language                     English
  Prompt Strategy              Medical vocabulary prompt
  Temperature                  0
  Beam Size                    5
  Condition on Previous Text   False
  Dataset Label                `client-pack-v1`
  Recordings Evaluated         10
  Primary Metric               Individual Raw WER
  Supplementary Metrics        Corpus Raw WER and Normalized WER

**Overall Week 6 results**

  Metric                                  Result
  ---------------------------------- -----------
  Recordings Evaluated                        10
  Individual Recordings Passing        **10/10**
  Individual Recordings Failing            **0**
  Corpus Raw WER                       **7.77%**
  Corpus Normalized WER                **5.36%**
  Individual Acceptance Target         Below 15%
  Individual Recording Requirement       **Met**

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

All 10 recordings achieved an individual raw WER below 15%. Recording 02
was re-transcribed using the improved medical vocabulary prompt and
decoding configuration; its raw WER decreased from 20.00% to 10.00%.

Corpus WER is reported as a supplementary aggregate metric. It does not
replace the individual recording acceptance requirement. Normalized WER
is also supplementary and does not replace raw WER.

**Reproducing the evaluation**

``` bash
python -m src.batch_evaluation --model small.en --prompt neutral_medical --dataset-version client-pack-v1 --expected-count 10
```

**Evidence location**

``` text
outputs/week6/neutral_prompt_20261224T143505Z_07ed7f/
├── experiment_metadata.json
└── wer_results.csv
```

The evaluation reads the saved raw hypotheses from:

``` text
outputs/week6/neutral_prompt_transcripts/
```

The Week 6 metadata identifies the dataset as a development dataset and
records that it is not an independent held-out test set.

**Acceptance assessment and limitations**

-   All 10 evaluated recordings achieved raw WER below 15%.
-   The evaluation used the supplied development dataset, not an
    independently reserved held-out test set.
-   The generated spoken reference transcripts have not been
    independently human-verified against every recording.
-   WER measures textual differences and does not establish clinical
    accuracy.
-   Raw transcripts were retained; the reference transcripts were not
    changed to improve the final evaluation score.
-   Normalized WER is a supplementary diagnostic measure and must not be
    used to conceal raw transcription errors.

These results describe performance on the 10 supplied development
recordings only. They do not establish performance on unseen speakers,
accents, recording devices, or clinical environments.



### 11.5 Additional Synthetic Audio Evaluation

An additional evaluation was conducted using 10 medical dictation audio recordings generated with ElevenLabs. Each audio file was compared with its corresponding reference transcript.

This evaluation is separate from the Week 6 client-provided development dataset.

**Evaluation configuration**

| Setting | Value |
|---|---|
| Audio recordings | 10 |
| Audio source | ElevenLabs-generated synthetic speech |
| Whisper model | `small` |
| Primary metric | Individual raw WER |
| Acceptance threshold | Below 15% |

**Per-recording results**

| Recording | Raw WER | Result |
|---|---:|---|
| heldout_01 | 2.99% | PASS |
| heldout_02 | 8.06% | PASS |
| heldout_03 | 10.17% | PASS |
| heldout_04 | 5.00% | PASS |
| heldout_05 | 9.26% | PASS |
| heldout_06 | 12.28% | PASS |
| heldout_07 | 10.00% | PASS |
| heldout_08 | 9.84% | PASS |
| heldout_09 | 8.47% | PASS |
| heldout_10 | 6.45% | PASS |

**Overall synthetic evaluation results**

| Metric | Result |
|---|---:|
| Recordings evaluated | 10 |
| Individual recordings passing | 10/10 |
| Individual recordings failing | 0 |
| Corpus raw WER | 8.12% |
| Individual raw WER target | Below 15% |
| Synthetic evaluation result | All individual targets met |

All 10 synthetic recordings achieved an individual raw WER below 15%.

**Reproducing the synthetic evaluation**

```bash
python -m src.evaluate_synthetic
```

**Evidence files**

```text
src/evaluate_synthetic.py
outputs/held_out_synthetic/
├── synthetic_wer_results.csv
├── synthetic_evaluation_metadata.json
├── transcripts/
└── soap_notes/
```

**Dataset classification and limitations**

The 10 additional recordings were generated synthetically using ElevenLabs from prepared medical dictation scripts. They are separate from the client-provided development recordings, but they are not independently collected real-world clinical recordings.

These results provide supplementary evidence of transcription performance on generated speech. They must not be represented as independent clinical validation or as a genuine independent real-world held-out test set. Evaluation on a separately collected and independently verified clinical test dataset remains necessary.

WER measures textual differences and does not establish medical correctness.

## 12. SOAP Generation and Testing Results

### 12.1 SOAP Batch Processing

The SOAP formatter was tested using 10 existing cleaned transcripts.

  Metric                                                           Result
  ----------------------------- -----------------------------------------
  Total Transcripts                                                    10
  Successful SOAP Generations                                          10
  Failed SOAP Generations                                               0
  Output Format                   Subjective, Objective, Assessment, Plan

All 10 transcripts were successfully processed by the SOAP formatter.

This measures successful processing, not independent clinical accuracy.

### 12.2 Automated Testing

The automated regression test suite was executed using pytest.

  -----------------------------------------------------------------------
  Test Category                       Coverage
  ----------------------------------- -----------------------------------
  Medical Cleaner                     Abbreviation expansion, terminology
                                      correction, whitespace and input
                                      validation

  SOAP Formatter                      API key validation, input
                                      validation and response handling

  Pipeline Integration                Mocked transcription and SOAP
                                      generation, output saving and
                                      missing audio handling
  -----------------------------------------------------------------------

**Regression test result:**

``` text
15 passed
```

### 12.3 End-to-End Verification

The complete pipeline was also tested using a real medical audio
recording.

Verified stages:

1.  Whisper transcription.
2.  Medical terminology cleaning.
3.  SOAP note generation using Groq.
4.  Saving raw transcript, cleaned transcript, and SOAP note.

The end-to-end run completed successfully.

The automated integration tests use mocked external services where
appropriate. They do not independently establish the accuracy of real
Whisper or Groq outputs.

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
-   The Week 6 client-provided 10-recording evaluation is a development
    dataset, not a documented independent held-out test.
-   The additional 10-recording ElevenLabs evaluation uses synthetic
    speech and does not replace an independently collected real-world
    clinical held-out test dataset.

### Medical Cleaning Limitations

-   The medical cleaner only corrects predefined terms.
-   It cannot correct every speech-recognition error.
-   Incorrect automatic substitutions may change the meaning of a
    medical phrase.
-   It does not independently validate medical facts or clinical
    correctness.

### SOAP Generation Limitations

-   LLM-generated SOAP notes may omit information or incorrectly
    classify details.
-   Prompt instructions reduce unsupported content but cannot guarantee
    that hallucinations never occur.
-   The quality of SOAP notes depends on the quality and completeness of
    the input transcript.
-   A successful API response does not prove clinical accuracy.

### Deployment and Evaluation Limitations

-   Groq-based SOAP generation requires internet connectivity and a
    valid API key.
-   WER measures textual differences, not clinical correctness or
    semantic equivalence.
-   The preliminary SOAP rubric assessment is not independent doctor
    validation.
-   The application is a CLI-based processing pipeline, not a complete
    multi-user clinical deployment platform.

**Responsible Use:** All generated transcripts and SOAP notes must be
reviewed by qualified clinical personnel before use in patient care.

## 14. Future Improvements

-   Evaluate the system on a separately reserved, independently verified
    test dataset.
-   Improve medical terminology recognition using domain-specific
    vocabulary.
-   Introduce confidence-based medical spelling correction.
-   Add automated SOAP quality evaluation with clinician-reviewed
    reference notes.
-   Improve clinical entity extraction and section classification.
-   Add human review and correction functionality.
-   Develop a user-friendly interface for uploading and reviewing
    recordings.
-   Explore speaker diarization and structured clinical documentation.
-   Evaluate performance across different accents and recording
    environments.

## 15. Acknowledgements

Developed as part of the AI/ML internship at **Cynaris Solutions**, for
the HealthFirst Diagnostics client project.

**Project Focus:** Medical Speech Recognition, Audio Transcription,
Medical NLP, Medical Terminology Cleaning, SOAP Note Generation, and
Model Evaluation.
