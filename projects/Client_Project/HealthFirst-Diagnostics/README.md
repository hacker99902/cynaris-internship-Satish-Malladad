# HealthFirst Diagnostics – Medical Audio Transcription and SOAP Generation

An AI-powered medical audio processing pipeline built using **OpenAI Whisper**, **PyTorch**, **LangChain**, and **Groq**.

The system converts medical audio recordings into text, cleans medical terminology, generates structured SOAP notes, and evaluates transcription accuracy using Word Error Rate (WER).

## Project Overview

This project was developed as part of the Cynaris Solutions AI/ML internship client project for HealthFirst Diagnostics.

The objective is to build a medical audio documentation pipeline that:

- Transcribes clinical audio recordings using a locally running Whisper model.
- Expands commonly used medical abbreviations.
- Corrects selected high-confidence medical spelling errors.
- Converts cleaned transcripts into structured SOAP notes using an LLM.
- Evaluates transcription accuracy against reference transcripts.

## Key Features

### Week 1 – Medical Audio Transcription and Evaluation

- **Medical Audio Transcription:** Converts audio recordings into text using OpenAI Whisper.
- **Batch Processing:** Processes multiple audio files automatically.
- **CPU and GPU Support:** Automatically detects CUDA availability and falls back to CPU.
- **Raw and Cleaned Transcripts:** Saves transcription outputs separately.
- **WER Evaluation:** Calculates Word Error Rate using JiWER.
- **Normalized WER:** Provides an additional diagnostic evaluation after text normalization.
- **CSV Reports:** Saves transcription evaluation results in CSV format.

### Week 3 – Medical Term Cleaning and SOAP Generation

- **Medical Abbreviation Expansion:** Expands abbreviations such as BP, HR, SOB, HTN, and H/O.
- **Medical Spelling Correction:** Corrects selected known spelling errors such as Hypertention → Hypertension and Tachicardia → Tachycardia.
- **LLM-Based SOAP Formatting:** Uses Groq through LangChain to convert cleaned transcripts into structured clinical notes.
- **Structured Documentation:** Organizes information into Subjective, Objective, Assessment, and Plan.
- **Clinical Accuracy Rules:** Instructs the LLM not to invent diagnoses, treatments, measurements, or missing information.
- **Batch SOAP Processing:** Generates SOAP notes for multiple recordings.
- **Separate Output Directories:** Stores transcripts and SOAP notes independently.

## Technology Stack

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

## Hardware Compatibility

The application supports:

- **CPU:** Runs on systems without a supported GPU.
- **GPU:** Uses CUDA acceleration when a compatible NVIDIA GPU and CUDA-enabled PyTorch installation are available.

Processing speed depends on the selected Whisper model and available hardware resources.

The Groq-powered SOAP formatting component requires an internet connection and a configured Groq API key.

## Project Structure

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
│   │   ├── *_raw.txt
│   │   └── *_cleaned.txt
│   │
│   ├── soap_notes/
│   │   └── *_soap.txt
│   │
│   ├── evaluation_spoken_only.csv
│   ├── batch_soap_summary.csv
│   └── batch_soap_formatter_summary.csv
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
│   └── prepare_references.py
│
├── main.py
├── requirements.txt
├── .env
├── .gitignore
└── README.md
```

## Installation and Setup

### 1. Clone the Repository

```bash
git clone <your-repository-url>
cd HealthFirst-Diagnostics
```

### 2. Create a Virtual Environment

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

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

Install FFmpeg if it is not already available.

**Ubuntu / WSL:**
```bash
sudo apt update
sudo apt install ffmpeg
```

### 4. Configure PyTorch

Install a PyTorch build compatible with your system.

For GPU execution, install a CUDA-enabled PyTorch build compatible with your NVIDIA GPU drivers.

Official instructions:

https://pytorch.org/get-started/locally/

### 5. Configure Groq API Key

Create a `.env` file in the project root:

```env
GROQ_API_KEY=your_groq_api_key_here
```

The application loads the API key using `python-dotenv`.

Never commit the `.env` file or expose your API key publicly.

## Usage

### 1. Add Audio Recordings

Place medical audio files inside:

```text
data/audio/
```

Supported formats include MP3, WAV, M4A, FLAC, and OGG.

### 2. Run Batch Transcription

```bash
python -m src.batch_transcription
```

This generates raw and cleaned transcripts for the available audio recordings.

### 3. Run WER Evaluation

```bash
python -m src.batch_evaluation
```

The evaluation report is saved in:

```text
outputs/evaluation_spoken_only.csv
```

### 4. Run Complete Medical Audio-to-SOAP Pipeline

```bash
python -m src.batch_soap_processing
```

This performs the complete workflow:

1. Transcribes audio using Whisper.
2. Cleans medical terminology.
3. Generates SOAP notes using Groq.
4. Saves raw transcripts, cleaned transcripts, and SOAP notes.
5. Generates a batch processing summary.

SOAP notes are saved in:

```text
outputs/soap_notes/
```

### 5. Regenerate SOAP Notes Without Running Whisper Again

```bash
python -m src.batch_soap_formatter
```

This reads the existing cleaned transcripts and generates SOAP notes using Groq.

It is useful when modifying the SOAP prompt or improving formatting rules because it avoids repeating audio transcription.

The summary is saved as:

```text
outputs/batch_soap_formatter_summary.csv
```

## System Workflow

### Complete Processing Pipeline

```text
         Medical Audio Files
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

## Medical Text Cleaning

The medical text cleaner uses rule-based processing.

Examples of abbreviation expansion:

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

Examples of spelling correction:

| Input | Corrected Term |
|---|---|
| Hypertention | Hypertension |
| Tachicardia | Tachycardia |
| Diabates | Diabetes |
| Pnuemonia | Pneumonia |

These corrections are limited to predefined terms. Uncertain clinical terminology should be verified against the original recording.

## Evaluation Methodology

The system uses **Word Error Rate (WER)** to measure transcription accuracy.

The formula is:

\[
WER = \frac{S + D + I}{N}
\]

Where:

- **S:** Number of substitutions
- **D:** Number of deletions
- **I:** Number of insertions
- **N:** Total number of words in the reference transcript

The project reports:

1. **Raw WER:** Evaluates the original transcription output.
2. **Normalized WER:** Evaluates text after normalization to account for selected formatting and textual variations.

Raw WER is used as the primary transcription acceptance metric.

## Project Results

### Week 1 – Transcription Evaluation

The system was evaluated using 10 medical audio recordings.

| Metric | Result |
|---|---:|
| Total Audio Files | 10 |
| Successful Transcriptions | 10 |
| Failed Transcriptions | 0 |
| Overall Raw WER | **6.19%** |
| Overall Normalized WER | **5.09%** |
| Client Acceptance Target | Below 15% |

**Result:** The achieved Raw WER of 6.19% is below the client acceptance threshold of 15%.

### Week 3 – SOAP Processing

The SOAP formatter was tested using 10 existing cleaned transcripts.

| Metric | Result |
|---|---:|
| Total Transcripts | 10 |
| Successful SOAP Generations | 10 |
| Failed SOAP Generations | 0 |
| SOAP Output Format | Subjective, Objective, Assessment, Plan |

All 10 transcripts were successfully processed by the SOAP formatter.

This result measures successful processing, not independent clinical accuracy. Generated notes still require review against the original audio.

### Week 4 – SOAP Note Formatter Development

- **SOAP Note Generation:** Implemented an LLM-powered SOAP note formatter using Groq and LangChain.
- **Structured Clinical Documentation:** Converts cleaned medical transcripts into four sections: Subjective, Objective, Assessment, and Plan.
- **Prompt Engineering:** Designed instructions to preserve information from the original transcript.
- **Hallucination Prevention:** Instructed the model not to invent diagnoses, medications, measurements, or treatment plans.
- **Missing Information Handling:** Uses "Not mentioned" when information for a SOAP section is not available.
- **Batch SOAP Generation:** Implemented processing of multiple cleaned transcripts.
- **Output Management:** Saves generated SOAP notes separately from raw and cleaned transcripts.

### Week 5 – Testing and Integration

- **Unit Testing:** Created automated tests for medical text cleaning and SOAP formatter functionality.
- **Pipeline Integration Testing:** Tested the integration of transcription, medical cleaning, and SOAP generation using mocked services.
- **Regression Testing:** Successfully passed all 15 automated tests.
- **End-to-End Testing:** Verified the complete pipeline using a real medical audio recording.
- **Output Verification:** Confirmed successful generation and saving of raw transcripts, cleaned transcripts, and SOAP notes.
- **Batch Processing Verification:** Successfully generated SOAP notes for all 10 medical transcripts with zero processing failures.
- **Error Handling:** Tested invalid inputs, empty transcripts, and missing audio files.

## Limitations

- Transcription accuracy depends on audio quality, pronunciation, recording conditions, and medical vocabulary.
- Whisper may misrecognize specialized medical terms, abbreviations, numbers, and measurement units.
- The medical cleaner only corrects predefined terms and does not independently validate clinical information.
- LLM-generated SOAP notes may contain classification or formatting errors despite strict prompting.
- Unclear or incomplete audio may result in incomplete documentation.
- Groq-based SOAP generation requires internet connectivity and an API key.
- WER measures textual differences and does not independently establish medical correctness.
- Generated transcripts and SOAP notes should be reviewed by qualified clinical personnel before use in clinical workflows.

## Future Improvements

- Improve medical terminology recognition using domain-specific vocabulary.
- Introduce confidence-based medical spelling correction.
- Add automated SOAP quality evaluation.
- Improve clinical entity extraction and section classification.
- Add human review and correction functionality.
- Develop a user-friendly interface for uploading and reviewing recordings.
- Explore speaker diarization and structured clinical documentation.

## Acknowledgements

Developed as part of the AI/ML internship at **Cynaris Solutions**, for the HealthFirst Diagnostics client project.

**Project Focus:** Medical Speech Recognition, Audio Transcription, Medical NLP, Medical Terminology Cleaning, SOAP Note Generation, and Model Evaluation.