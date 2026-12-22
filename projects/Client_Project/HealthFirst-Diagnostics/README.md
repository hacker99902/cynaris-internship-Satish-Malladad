# HealthFirst Diagnostics – Medical Audio Transcription and SOAP Generation

An AI-powered medical audio processing pipeline built using **OpenAI Whisper, PyTorch, LangChain, and Groq**.

The system converts medical audio recordings into text, cleans selected medical terminology, generates structured SOAP notes, and evaluates transcription performance using Word Error Rate (WER).

## 1. Project Overview

This project was developed as part of the Cynaris Solutions AI/ML internship client project for HealthFirst Diagnostics.

The objective is to develop a medical audio documentation pipeline that:

- Transcribes clinical audio recordings using a locally running Whisper model.
- Expands commonly used medical abbreviations.
- Corrects selected medical spelling errors.
- Converts cleaned transcripts into structured SOAP notes using an LLM.
- Evaluates transcription accuracy against supplied spoken reference transcripts.
- Provides a command-line interface for processing audio recordings.

## 2. Key Features

### Week 1 – Medical Audio Transcription and Evaluation

- **Medical Audio Transcription:** Converts audio recordings into text using OpenAI Whisper.
- **Batch Processing:** Processes multiple audio files automatically.
- **CPU and GPU Support:** Automatically detects CUDA availability and supports CPU fallback.
- **Raw and Cleaned Transcripts:** Saves transcription outputs separately.
- **WER Evaluation:** Calculates Word Error Rate using JiWER.
- **Normalized WER:** Provides supplementary evaluation after text normalization.
- **CSV Reports:** Saves per-recording and aggregate evaluation results.

### Week 3 – Medical Term Cleaning

- **Abbreviation Expansion:** Expands abbreviations such as BP, HR, SOB, HTN, and H/O.
- **Medical Spelling Correction:** Corrects selected known spelling errors.
- **Terminology Normalization:** Handles selected medical terminology variations.
- **Rule-Based Processing:** Uses Python regular expressions and predefined correction dictionaries.
- **Raw Transcript Preservation:** Keeps original transcription separate from cleaned output.

### Week 4 – SOAP Note Formatter Development

- **LLM-Based SOAP Formatting:** Uses Groq through LangChain.
- **Structured Documentation:** Organizes information into Subjective, Objective, Assessment, and Plan.
- **Prompt Engineering:** Uses instructions to preserve information from the cleaned transcript.
- **Hallucination Prevention:** Instructs the model not to invent diagnoses, treatments, measurements, or missing information.
- **Missing Information Handling:** Uses "Not mentioned" when information is unavailable.
- **Batch SOAP Processing:** Generates SOAP notes for multiple recordings.
- **Output Management:** Stores SOAP notes separately from transcripts.

### Week 5 – Testing and Integration

- Unit tests for medical text cleaning.
- SOAP formatter validation and response-handling tests.
- Pipeline integration tests using mocked services.
- Regression testing with 15 automated tests passing.
- Real audio end-to-end pipeline verification.
- Batch SOAP generation verification for 10 recordings.
- Input validation and error-handling tests.


### Week 6 – Neutral-Prompt Transcription Evaluation

- Re-ran batch transcription for 10 recordings using the Whisper `small.en` model.
- Used a neutral medical prompt without recording-specific clinical details.
- Added strict batch evaluation with per-recording and corpus-level raw and normalized WER.
- Saved experiment-specific CSV results and JSON metadata.
- Preserved raw transcription outputs for reproducible evaluation.
- Achieved a raw corpus WER of 7.49% on the 10-recording development dataset.

## 3. Technology Stack

| Component | Technology |
|---|---|
| Programming Language | Python |
| Speech Recognition | OpenAI Whisper |
| Deep Learning Framework | PyTorch |
| Audio Processing | FFmpeg |
| Medical Text Cleaning | Python, Regular Expressions |
| LLM Integration | LangChain |
| LLM Provider | Groq |
| SOAP Generation Model | openai/gpt-oss-120b |
| Evaluation | JiWER |
| Configuration | python-dotenv |
| Hardware Acceleration | CPU / CUDA-enabled GPU |
| Automated Testing | pytest |

## 4. Hardware Compatibility

The application supports:

- **CPU:** Runs on systems without a supported GPU.
- **GPU:** Uses CUDA acceleration when compatible NVIDIA hardware and CUDA-enabled PyTorch are available.

Processing speed depends on the selected Whisper model and available hardware resources.

The transcription component runs locally. The Groq-powered SOAP formatting component requires an internet connection and a configured Groq API key.

## 5. Project Structure

```text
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
│   └── batch_soap_formatter.py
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

```bash
git clone <your-repository-url>
cd HealthFirst-Diagnostics
```

### 6.2 Create a Virtual Environment

```bash
python -m venv venv
```

Activate it:

**Windows:**

```bash
venv\Scripts\activate
```

**Linux / macOS / WSL:**

```bash
source venv/bin/activate
```

### 6.3 Install Dependencies

```bash
pip install -r requirements.txt
```

Install FFmpeg if it is not already available.

**Ubuntu / WSL:**

```bash
sudo apt update
sudo apt install ffmpeg
```

### 6.4 Configure PyTorch

Install a PyTorch build compatible with your system.

For GPU execution, install a CUDA-enabled PyTorch build compatible with your NVIDIA GPU drivers.

Official instructions:

https://pytorch.org/get-started/locally/

### 6.5 Configure Groq API Key

Create a `.env` file in the project root:

```env
GROQ_API_KEY=your_groq_api_key_here
```

The application loads the API key using python-dotenv.

Never commit `.env` or expose API credentials publicly.

## 7. Usage

### 7.1 Add Audio Recordings

Place medical audio files inside:

```text
data/audio/
```

Supported formats include MP3, WAV, M4A, FLAC, and OGG.

### 7.2 Run Batch Transcription

```bash
python -m src.batch_transcription
```

This generates raw and cleaned transcripts for available audio recordings.

### 7.3 Run WER Evaluation

```bash
python -m src.batch_evaluation
```

The evaluation report is saved in:

```text
outputs/evaluation_spoken_only.csv
```

### 7.4 Run Complete Medical Audio-to-SOAP Pipeline

```bash
python -m src.batch_soap_processing
```

This performs the complete workflow:

1. Transcribes audio using Whisper.
2. Cleans selected medical terminology.
3. Generates SOAP notes using Groq.
4. Saves raw transcripts, cleaned transcripts, and SOAP notes.
5. Generates a batch processing summary.

SOAP notes are saved in:

```text
outputs/soap_notes/
```

### 7.5 Regenerate SOAP Notes Without Running Whisper Again

```bash
python -m src.batch_soap_formatter
```

This reads existing cleaned transcripts and generates SOAP notes using Groq.

It is useful when modifying SOAP prompts or formatting rules because it avoids repeating audio transcription.

The summary is saved as:

```text
outputs/batch_soap_formatter_summary.csv
```

### 7.6 Process a Single Audio Recording

```bash
python main.py data/audio/aiml_medical_audio_01.mp3 --model base
```

This executes the individual audio-to-SOAP pipeline and saves the generated outputs.

## 8. System Workflow

### Complete Processing Pipeline

```text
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

| Section | Description |
|---|---|
| Subjective | Patient-reported symptoms, complaints, and relevant history |
| Objective | Explicitly documented measurements, examination findings, and test results |
| Assessment | Diagnoses or clinical impressions explicitly stated by the clinician |
| Plan | Explicitly documented treatments, medications, investigations, and follow-up |

If a section has no supported information in the transcript, the formatter uses **Not mentioned**.

The formatter is instructed not to infer missing diagnoses, measurements, medications, or treatment plans.

## 9. Medical Text Cleaning

The medical text cleaner uses rule-based processing.

### Abbreviation Expansion

| Abbreviation | Expansion |
|---|---|
| BP | Blood pressure |
| HR | Heart rate |
| RR | Respiratory rate |
| SOB | Shortness of breath |
| HTN | Hypertension |
| DM | Diabetes mellitus |
| H/O | History of |
| C/O | Complains of |

### Selected Spelling Corrections

| Input | Corrected Term |
|---|---|
| Hypertention | Hypertension |
| Tachicardia | Tachycardia |
| Diabates | Diabetes |
| Pnuemonia | Pneumonia |
| Telophibular | Talofibular |

These corrections are limited to predefined terms. The cleaner is not a general medical spell-checker and does not independently verify clinical facts.

## 10. Transcription Evaluation Methodology

### 10.1 Evaluation Dataset

The Week 6 evaluation used 10 medical audio recordings and their corresponding generated spoken reference transcripts.

The spoken references were generated from the supplied clinical reference data. They have not been independently human-verified against every audio recording; this is a limitation when interpreting the WER results. The evaluation report contains per-recording error counts and WER values.

These results describe the evaluated recordings. A separate independently reserved held-out test set has not been established or documented, so the results should not be interpreted as independent held-out test performance.

### 10.2 Word Error Rate (WER)

Word Error Rate measures the difference between a reference transcript and the Whisper-generated transcript.

**Formula:**

```text
WER = ((S + D + I) / N) × 100
```

Where:

- **S – Substitutions:** Reference words replaced by incorrect words.
- **D – Deletions:** Reference words omitted by the system.
- **I – Insertions:** Additional words generated by the system.
- **N – Reference Words:** Total number of words in the reference transcript.

### 10.3 Raw and Normalized WER

The project reports two metrics:

**Raw WER**

- Compares the original Whisper transcription with the reference transcript.
- Preserves original textual differences.
- Used as the primary transcription acceptance metric.

**Normalized WER**

- Compares transcripts after selected text normalization.
- Accounts for selected formatting, spelling, and representation differences.
- Used as a supplementary diagnostic metric.

Normalized WER does not replace raw WER.

### 10.4 Corpus-Level Calculation

Corpus WER is calculated by aggregating the error counts and reference word counts across all recordings.

```text
Corpus WER =
(Total Substitutions + Total Deletions + Total Insertions)
---------------------------------------------------------- × 100
                  Total Reference Words
```

This is not the simple arithmetic average of the individual recording WER percentages.

## 11. Quantitative Evaluation Results

### 11.1 Overall Transcription Performance

The following results are taken from `outputs/evaluation_spoken_only.csv`.

| Metric | Result |
|---|---:|
| Total Audio Recordings | 10 |
| Raw Reference Words | 307 |
| Raw Substitutions | 17 |
| Raw Deletions | 2 |
| Raw Insertions | 3 |
| Total Raw Word Errors | 22 |
| Raw Corpus WER | **7.17%** |
| Normalized Reference Words | 334 |
| Normalized Word Errors | 14 |
| Normalized Corpus WER | **4.19%** |
| Client Acceptance Target | Below 15% |
| Overall Corpus Target | **Met** |

**Result:** The raw corpus WER of 7.17% is below the client acceptance target of 15%.

The normalized corpus WER of 4.19% provides supplementary evidence of performance after selected text normalization.

### 11.2 Per-Recording Evaluation Results

| Recording | Raw WER | Normalized WER |
|---|---:|---:|
| Audio 01 | 6.67% | 11.76% |
| Audio 02 | 13.33% | 0.00% |
| Audio 03 | 3.23% | 2.86% |
| Audio 04 | 5.88% | 5.56% |
| Audio 05 | 16.13% | 0.00% |
| Audio 06 | 3.45% | 3.23% |
| Audio 07 | 0.00% | 0.00% |
| Audio 08 | 10.00% | 9.38% |
| Audio 09 | 9.38% | 5.88% |
| Audio 10 | 3.23% | 2.86% |
| **Corpus WER** | **7.17%** | **4.19%** |

**Observation:** Recording 05 has a raw WER of 16.13%, exceeding the 15% target at the individual recording level. The aggregate corpus WER still meets the overall target.

Recording-level variation demonstrates that transcription performance is not identical across all audio samples.

### 11.3 Model Performance Discussion

The Whisper transcription pipeline achieved a raw corpus WER of 7.17% across the 10 evaluated recordings.

This indicates that the system performed well against the verified spoken references in this evaluation set.

However, the results also show limitations:

- Individual recording performance varies.
- Recording 05 has a raw WER above the target.
- Specialized medical vocabulary can be difficult to recognize accurately.
- Recognition of numbers, units, abbreviations, and incomplete phrases can affect transcription quality.
- Normalization can reduce measured WER without necessarily improving the underlying audio recognition.

The results demonstrate performance on the evaluated dataset only. They do not establish generalization to all speakers, accents, recording devices, or clinical environments.


### 11.4 Week 6 – Neutral-Prompt Evaluation

Week 6 introduced a separate evaluation run using the Whisper `small.en` model and a neutral medical prompt. The prompt did not include recording-specific clinical details.

**Experiment settings**

| Setting | Value |
|---|---|
| Whisper Model | `small.en` |
| Language | English |
| Prompt Strategy | Neutral medical prompt |
| Temperature | 0 |
| Condition on Previous Text | False |
| Dataset Label | `client-pack-v1` |
| Recordings Evaluated | 10 |
| Primary Metric | Raw Corpus WER |
| Supplementary Metric | Normalized Corpus WER |

**Overall Week 6 results**

| Metric | Result |
|---|---:|
| Recordings Evaluated | 10 |
| Raw Corpus WER | **7.49%** |
| Normalized Corpus WER | **4.19%** |
| Acceptance Target | Below 15% |
| Corpus-Level Raw WER Target | **Met** |

The raw corpus WER of 7.49% is below the 15% corpus-level target on this development dataset. Normalized WER is supplementary and does not replace raw WER.

**Per-recording results**

| Recording | Raw WER | Normalized WER |
|---|---:|---:|
| Audio 01 | 6.67% | 11.76% |
| Audio 02 | 20.00% | 6.06% |
| Audio 03 | 6.45% | 2.86% |
| Audio 04 | 5.88% | 2.78% |
| Audio 05 | 12.90% | 3.03% |
| Audio 06 | 6.90% | 6.45% |
| Audio 07 | 3.45% | 0.00% |
| Audio 08 | 6.67% | 6.25% |
| Audio 09 | 6.25% | 2.94% |
| Audio 10 | 0.00% | 0.00% |

Recording 02 has a raw WER of 20.00%, which is above the 15% individual-recording threshold. Therefore, the result meets the target at the **aggregate corpus level**, not for every individual recording.

**Reproducing the evaluation**

```bash
python -m src.batch_evaluation --model small.en --prompt neutral_medical --dataset-version client-pack-v1 --expected-count 10
```

**Evidence location**

```text
outputs/week6/neutral_prompt_20261221T170500Z_eb39f5/
├── experiment_metadata.json
└── wer_results.csv
```

Raw and cleaned transcription outputs are stored in:

```text
outputs/week6/neutral_prompt_transcripts/
```

**Acceptance assessment and limitations**

- The corpus-level raw WER target of below 15% was met on this 10-recording development dataset.
- Recording 02 remains above 15% raw WER at the individual level.
- The dataset is not an independently reserved held-out test set.
- The generated spoken references have not been independently human-verified against every recording.
- WER measures textual differences and does not establish clinical accuracy.
- Raw transcripts were retained; they were not manually edited to improve the evaluation score.
- Normalized WER is a supplementary diagnostic measure and must not be used to conceal raw transcription errors.

The Week 6 result is evidence for this evaluation run only. It does not establish performance on unseen speakers, accents, recording devices, or clinical environments.

## 12. SOAP Generation and Testing Results

### 12.1 SOAP Batch Processing

The SOAP formatter was tested using 10 existing cleaned transcripts.

| Metric | Result |
|---|---:|
| Total Transcripts | 10 |
| Successful SOAP Generations | 10 |
| Failed SOAP Generations | 0 |
| Output Format | Subjective, Objective, Assessment, Plan |

All 10 transcripts were successfully processed by the SOAP formatter.

This measures successful processing, not independent clinical accuracy.

### 12.2 Automated Testing

The automated regression test suite was executed using pytest.

| Test Category | Coverage |
|---|---|
| Medical Cleaner | Abbreviation expansion, terminology correction, whitespace and input validation |
| SOAP Formatter | API key validation, input validation and response handling |
| Pipeline Integration | Mocked transcription and SOAP generation, output saving and missing audio handling |

**Regression test result:**

```text
15 passed
```

### 12.3 End-to-End Verification

The complete pipeline was also tested using a real medical audio recording.

Verified stages:

1. Whisper transcription.
2. Medical terminology cleaning.
3. SOAP note generation using Groq.
4. Saving raw transcript, cleaned transcript, and SOAP note.

The end-to-end run completed successfully.

The automated integration tests use mocked external services where appropriate. They do not independently establish the accuracy of real Whisper or Groq outputs.

## 13. Model and System Limitations

### Speech Recognition Limitations

- Transcription accuracy depends on audio quality, microphone quality, background noise, speaker accent, and speaking speed.
- Whisper may misrecognize specialized medical terms, abbreviations, numbers, and measurement units.
- Incomplete or unclear spoken phrases may result in incomplete transcripts.
- Performance on the evaluated recordings does not guarantee equivalent performance on unseen clinical recordings.
- The 10-recording evaluation does not constitute a documented independent held-out test.

### Medical Cleaning Limitations

- The medical cleaner only corrects predefined terms.
- It cannot correct every speech-recognition error.
- Incorrect automatic substitutions may change the meaning of a medical phrase.
- It does not independently validate medical facts or clinical correctness.

### SOAP Generation Limitations

- LLM-generated SOAP notes may omit information or incorrectly classify details.
- Prompt instructions reduce unsupported content but cannot guarantee that hallucinations never occur.
- The quality of SOAP notes depends on the quality and completeness of the input transcript.
- A successful API response does not prove clinical accuracy.

### Deployment and Evaluation Limitations

- Groq-based SOAP generation requires internet connectivity and a valid API key.
- WER measures textual differences, not clinical correctness or semantic equivalence.
- The preliminary SOAP rubric assessment is not independent doctor validation.
- The application is a CLI-based processing pipeline, not a complete multi-user clinical deployment platform.

**Responsible Use:** All generated transcripts and SOAP notes must be reviewed by qualified clinical personnel before use in patient care.

## 14. Future Improvements

- Evaluate the system on a separately reserved, independently verified test dataset.
- Improve medical terminology recognition using domain-specific vocabulary.
- Introduce confidence-based medical spelling correction.
- Add automated SOAP quality evaluation with clinician-reviewed reference notes.
- Improve clinical entity extraction and section classification.
- Add human review and correction functionality.
- Develop a user-friendly interface for uploading and reviewing recordings.
- Explore speaker diarization and structured clinical documentation.
- Evaluate performance across different accents and recording environments.

## 15. Acknowledgements

Developed as part of the AI/ML internship at **Cynaris Solutions**, for the HealthFirst Diagnostics client project.

**Project Focus:** Medical Speech Recognition, Audio Transcription, Medical NLP, Medical Terminology Cleaning, SOAP Note Generation, and Model Evaluation.


## 16. Week 7 – Synthetic Held-Out Transcription Evaluation

### 16.1 Objective

A separate held-out evaluation workflow was added to assess transcription performance on audio recordings that were not used in the Week 6 development evaluation run.

The workflow:
- Processes held-out audio recordings using Whisper `small.en`.
- Compares raw Whisper transcripts with their corresponding reference transcripts.
- Calculates per-recording and corpus-level raw and normalized WER.
- Records SHA-256 hashes for audio files, reference transcripts, and hypotheses.
- Saves evaluation results in CSV format and experiment details in JSON.
- Prefers MP3 audio when multiple supported formats with the same recording name are present.

### 16.2 Run Held-Out Batch Transcription

Place held-out audio files in `data/heldout/audio/` and their reference transcripts in `data/heldout/references/`.

Run batch transcription:

```bash
python main.py --batch --audio-dir data/heldout/audio --model small.en --output-dir outputs/heldout
```

Run the held-out evaluation:

```bash
python -m src.heldout_evaluation --model small.en --expected-count 10
```

### 16.3 Held-Out Evaluation Results

| Metric | Result |
|---|---:|
| Recordings Evaluated | 10 |
| Raw Corpus WER | **20.09%** |
| Normalized Corpus WER | **14.57%** |
| Raw WER Acceptance Target | Below 15% |
| Raw WER Target | **Not met** |

The raw corpus WER of 20.09% is above the required threshold of 15%. The normalized WER of 14.57% is supplementary and does not change the raw-WER acceptance result.

### 16.4 Development and Held-Out Results

| Dataset | Recordings | Raw Corpus WER | Normalized Corpus WER |
|---|---:|---:|---:|
| Week 6 development evaluation | 10 | 7.49% | 4.19% |
| Week 7 synthetic held-out evaluation | 10 | 20.09% | 14.57% |

The difference shows that performance on the development dataset did not transfer at the same level to this held-out evaluation.

### 16.5 Per-Recording Held-Out Results

| Recording | Raw WER | Normalized WER |
|---|---:|---:|
| heldout_01 | 25.58% | 20.93% |
| heldout_02 | 20.45% | 18.18% |
| heldout_03 | 22.92% | 14.58% |
| heldout_04 | 16.67% | 8.33% |
| heldout_05 | 25.53% | 21.28% |
| heldout_06 | 18.92% | 13.51% |
| heldout_07 | 25.49% | 21.57% |
| heldout_08 | 9.76% | 4.88% |
| heldout_09 | 9.30% | 4.65% |
| heldout_10 | 23.53% | 15.69% |
| **Corpus WER** | **20.09%** | **14.57%** |

### 16.6 Evaluation Artifacts

The held-out evaluation creates:

```text
outputs/heldout/
└── evaluation/
    ├── heldout_wer_results.csv
    └── heldout_experiment_metadata.json
```

The CSV contains per-recording WER results. The JSON records experiment configuration, environment details, dataset information, hashes, and evaluation limitations.

Synthetic audio files and generated transcripts are excluded from version control through `.gitignore`. Reference transcripts and evaluation reports are maintained as evaluation evidence.

### 16.7 Dataset Limitations and Interpretation

The held-out audio files were generated using ElevenLabs text-to-speech from the reference texts. They are synthetic speech samples, not independently recorded real-world clinical audio.

Therefore:
- This is an additional controlled evaluation, not real-world clinical validation.
- Synthetic speech may differ from clinical dictation in accent, pronunciation, speaking style, background noise, and recording conditions.
- The results do not establish performance across real patients, clinicians, accents, or clinical environments.
- The references were generated from text and should not be treated as independently clinician-verified ground truth.
- WER measures textual differences; it does not establish clinical correctness or semantic safety.

The raw WER target was not met on this synthetic held-out set. Further evaluation using independently recorded, appropriately consented, and clinically reviewed audio is needed before making claims about real-world performance.

### 16.8 Latest Automated Test Status

The latest regression test run completed with:

```text
18 passed
```

The test suite includes medical cleaner tests, SOAP formatter tests, pipeline integration tests, and held-out evaluation tests covering MP3 preference and missing-audio handling.

## 17. Current Project Status

- Local Whisper transcription and batch processing are implemented.
- Medical terminology cleaning and SOAP note generation are integrated.
- SOAP generation uses Groq and requires internet connectivity; consequently, the complete audio-to-SOAP workflow is not fully offline.
- Development evaluation achieved 7.49% raw corpus WER.
- Synthetic held-out evaluation achieved 20.09% raw corpus WER; the below-15% raw-WER target was not met on this dataset.
- The latest automated regression suite completed with 18 passing tests.
- Synthetic held-out results should not be represented as real-world clinical validation.

**Responsible Use:** Generated transcripts and SOAP notes must be reviewed by qualified clinical personnel before use in patient care.
