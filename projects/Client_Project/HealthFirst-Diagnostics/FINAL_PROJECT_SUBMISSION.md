# HealthFirst Diagnostics
## Final Project Submission Report

### 1. Project Overview
HealthFirst Diagnostics is an AI-powered medical audio processing pipeline developed as part of the Cynaris Solutions AI/ML internship.

The system converts medical audio recordings into text, cleans selected medical terminology, and generates structured SOAP notes.

### 2. Implemented Features

- **Medical Audio Transcription:** Uses OpenAI Whisper locally to transcribe medical recordings.
- **Batch Processing:** Processes the 10 supplied medical audio recordings.
- **Medical Terminology Cleaning:** Expands selected abbreviations and corrects predefined spelling errors.
- **SOAP Note Generation:** Uses Groq through LangChain to generate Subjective, Objective, Assessment, and Plan sections.
- **CLI:** Supports individual audio processing and batch processing.
- **WER Evaluation:** Evaluates transcription performance using JiWER.

### 3. Technology Stack

- Python
- OpenAI Whisper
- PyTorch
- CUDA
- FFmpeg
- LangChain
- Groq API
- JiWER
- pytest

### 4. Evaluation Results

**Week 6 neutral-prompt evaluation**

| Metric | Result |
|---|---:|
| Recordings evaluated | 10 |
| Whisper model | small.en |
| Raw corpus WER | 7.49% |
| Normalized corpus WER | 4.19% |
| Acceptance threshold | Below 15% |
| Corpus-level target | Met |

The raw corpus WER meets the 15% target on the current development dataset.

Recording 02 has an individual raw WER of 20%, exceeding the threshold.

### 5. SOAP Generation Results

| Metric | Result |
|---|---:|
| Transcripts processed | 10 |
| Successful SOAP generations | 10 |
| Failed generations | 0 |

All generated notes contain the four SOAP sections. Unsupported information is marked as "Not mentioned" rather than invented.

### 6. Automated Testing

The complete pytest regression suite was executed.

**Result: 15 passed in 43.97 seconds.**

Test coverage includes:
- Medical abbreviation expansion.
- Medical terminology correction.
- Input validation.
- Pipeline output generation.
- Missing audio handling.
- SOAP formatter initialization and response handling.

### 7. Known Limitations

- Recording 02 exceeds the individual 15% raw WER threshold.
- The 10-recording dataset is not an independent held-out test set.
- Spoken reference transcripts have not been independently human-verified against every recording.
- Medical terminology correction is dictionary-based and limited to predefined terms.
- Groq SOAP generation requires internet connectivity and a valid API key.
- SOAP notes require qualified clinical review before use in patient care.

### 8. Final Status

The implemented transcription, terminology cleaning, SOAP generation, CLI, and evaluation workflows have been verified.

All 15 automated regression tests passed. The Week 6 corpus-level raw WER target was met on the development dataset.

**Project implementation and testing status: Complete.**