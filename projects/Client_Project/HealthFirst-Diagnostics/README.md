# HealthFirst Diagnostics – Medical Audio Transcription

An AI-powered medical audio transcription and evaluation pipeline built using **OpenAI Whisper** and **JiWER**. The system converts medical audio recordings into text, applies basic medical terminology cleaning, and evaluates transcription accuracy using Word Error Rate (WER).

## Project Overview

This project was developed as part of the Cynaris Solutions internship client project for HealthFirst Diagnostics.

The objective is to build a reliable medical audio transcription pipeline that can process clinical recordings, generate text transcripts, and measure transcription accuracy against reference transcripts.

The system processes multiple audio recordings in batch and generates both raw and cleaned transcripts along with evaluation reports.

## Key Features

- **Medical Audio Transcription:** Converts medical audio recordings into text using OpenAI Whisper.
- **Batch Processing:** Processes multiple audio files automatically.
- **CPU and GPU Support:** Automatically detects available CUDA-enabled GPU hardware and falls back to CPU when GPU acceleration is unavailable.
- **Medical Text Cleaning:** Expands commonly used medical abbreviations.
- **WER Evaluation:** Calculates Word Error Rate using JiWER.
- **Normalized WER:** Provides an additional diagnostic evaluation after text normalization.
- **CSV Reports:** Saves individual transcription evaluation results in CSV format.
- **Modular Architecture:** Separates transcription, text cleaning, audio processing, and evaluation logic.

## Technology Stack

| Component | Technology |
|---|---|
| Programming Language | Python |
| Speech Recognition | OpenAI Whisper |
| Deep Learning Framework | PyTorch |
| Evaluation | JiWER |
| Audio Processing | FFmpeg |
| Data Handling | Pandas |
| Hardware Acceleration | CPU / CUDA-enabled GPU |

## Hardware Compatibility

The application supports execution on:

- **CPU:** Runs on systems without a supported GPU.
- **GPU:** Uses CUDA acceleration when a compatible NVIDIA GPU and CUDA-enabled PyTorch installation are available.

The application automatically selects the available execution device.

No specific GPU model is required. Processing speed depends on the selected Whisper model and available hardware resources.

## Project Structure

```text
HealthFirst-Diagnostics/
│
├── data/
│   ├── audio/
│   │   ├── aiml_medical_audio_01.mp3
│   │   └── ...
│   │
│   └── reference_transcripts/
│       ├── aiml_medical_transcripts_reference.json
│       ├── generated/
│       └── generated_spoken/
│
├── models/
│
├── notebooks/
│
├── outputs/
│   ├── transcripts/
│   │   ├── aiml_medical_audio_01_raw.txt
│   │   ├── aiml_medical_audio_01_cleaned.txt
│   │   └── ...
│   │
│   └── evaluation_spoken_only.csv
│
├── src/
│   ├── audio_loader.py
│   ├── transcriber.py
│   ├── medical_cleaner.py
│   ├── pipeline.py
│   ├── evaluation.py
│   ├── batch_evaluation.py
│   ├── prepare_references.py
│   └── batch_transcription.py
│
├── main.py
├── requirements.txt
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

**Windows:**

Install FFmpeg and ensure it is added to your system PATH.

### 4. Configure PyTorch

Install a PyTorch build compatible with your system.

For CPU execution, install the CPU version of PyTorch.

For GPU execution, install a CUDA-enabled PyTorch build compatible with your NVIDIA GPU drivers and system configuration.

Official installation instructions:

https://pytorch.org/get-started/locally/

## Usage

### 1. Add Audio Recordings

Place the audio files inside:

```text
data/audio/
```

Supported audio formats include:

- MP3
- WAV
- M4A
- FLAC
- OGG
- MPEG
- WebM

### 2. Run Batch Transcription

From the project root, execute:

```bash
python -m src.batch_transcription
```

The default Whisper model is `small.en`.

To select another supported model:

```bash
python -m src.batch_transcription --model base
```

Available models:

- tiny
- base
- small
- small.en
- medium

Whisper automatically downloads the selected model if it is not already available locally.

### 3. Generated Transcripts

The transcription pipeline generates two files for every audio recording:

**Raw transcript:**
```text
aiml_medical_audio_01_raw.txt
```

**Cleaned transcript:**
```text
aiml_medical_audio_01_cleaned.txt
```

All generated transcripts are saved in:

```text
outputs/transcripts/
```

### 4. Run WER Evaluation

Execute:

```bash
python -m src.batch_evaluation
```

The evaluation script compares the generated raw transcripts against the audio-aligned reference transcripts.

The final evaluation report is saved as:

```text
outputs/evaluation_spoken_only.csv
```

## System Workflow

```text
       Medical Audio Files
                |
                v
         Audio Loading
                |
                v
       Whisper Transcription
                |
                v
         Raw Transcript
                |
                v
       Medical Text Cleaning
                |
                v
       Cleaned Transcript
                |
                v
          Save Outputs
                |
                v
       Reference Comparison
                |
                v
          WER Evaluation
                |
                v
         Evaluation CSV
```

## Evaluation Methodology

The system uses **Word Error Rate (WER)** to measure transcription accuracy.

WER measures the number of word-level substitutions, deletions, and insertions relative to the reference transcript.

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

Raw WER is used as the primary acceptance metric.

## Project Results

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

## Limitations

- Transcription accuracy depends on audio quality, pronunciation, recording conditions, and medical vocabulary.
- Whisper may misrecognize specialized medical terms, abbreviations, numbers, and measurement units.
- The medical text cleaner performs rule-based abbreviation expansion; it does not independently validate clinical information.
- Generated transcripts should be reviewed by a qualified person before being used in clinical workflows.
- WER measures textual differences and does not independently establish medical correctness.

## Future Improvements

- Improve medical terminology recognition using domain-specific vocabulary.
- Introduce more advanced medical text normalization.
- Add confidence-based transcription review.
- Evaluate additional Whisper model configurations.
- Develop a user-friendly interface for uploading and reviewing recordings.
- Explore speaker diarization and structured clinical note generation.

## Acknowledgements

Developed as part of the AI/ML internship at **Cynaris Solutions**, for the HealthFirst Diagnostics client project.

**Project Focus:** Medical Speech Recognition, Audio Transcription, Natural Language Processing, and Model Evaluation.