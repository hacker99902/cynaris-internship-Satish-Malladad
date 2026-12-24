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

**Final Week 6 transcription evaluation**

| Metric | Result |
|---|---:|
| Recordings evaluated | 10 |
| Whisper model | small.en |
| Corpus raw WER | 7.77% |
| Corpus normalized WER | 5.36% |
| Individual acceptance threshold | Below 15% |
| Individual recordings passing | 10/10 |
| Individual recordings failing | 0 |
| Corpus-level raw WER target | Met |

All 10 evaluated recordings achieved an individual raw WER below 15%.

Recording 02 was re-transcribed using an improved medical vocabulary prompt and decoding configuration. Its raw WER decreased from 20.00% to 10.00%.

The evaluation was conducted using the supplied development dataset. Corpus-level WER is supplementary; acceptance is based on the individual raw WER of every recording.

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

- The 10-recording dataset is a development dataset, not an independent held-out test set.
- Reference transcripts require human verification against the corresponding audio recordings.
- Medical terminology correction is dictionary-based and limited to predefined terms.
- Groq SOAP generation requires internet connectivity and a valid API key.
- SOAP notes require qualified clinical review before use in patient care.

### 8. Final Status

The transcription evaluation achieved the required individual raw WER threshold on all 10 supplied recordings.

The transcription, terminology cleaning, SOAP generation, CLI, and evaluation workflows have been implemented and tested.

All 15 automated regression tests passed.

**Week 6 transcription acceptance criteria: Met on the supplied development dataset.**