# HealthFirst Diagnostics
## Final Project Submission Report

### 1. Project Overview

HealthFirst Diagnostics is an AI-powered medical audio processing pipeline developed as part of the Cynaris Solutions AI/ML internship.

The system converts medical audio recordings into text, cleans selected medical terminology, and generates structured SOAP notes using artificial intelligence.

### 2. Implemented Features

- **Medical Audio Transcription:** Uses OpenAI Whisper locally to transcribe medical recordings.
- **Batch Processing:** Supports processing multiple medical audio recordings.
- **Medical Terminology Cleaning:** Expands selected abbreviations and corrects predefined spelling errors.
- **SOAP Note Generation:** Uses Groq through LangChain to generate Subjective, Objective, Assessment, and Plan sections.
- **Command-Line Interface (CLI):** Supports individual audio processing, batch processing, model selection, and custom output directories.
- **WER Evaluation:** Evaluates transcription performance using JiWER.
- **Automated Testing:** Uses pytest to test the application modules and processing pipeline.

### 3. Technology Stack

| Component | Technology |
|---|---|
| Programming Language | Python |
| Speech Recognition | OpenAI Whisper |
| Deep Learning Framework | PyTorch |
| GPU Acceleration | CUDA |
| Audio Processing | FFmpeg |
| Medical Text Processing | Python, Regular Expressions |
| LLM Integration | LangChain |
| LLM Provider | Groq API |
| Evaluation | JiWER |
| Testing | pytest |

### 4. Week 6 – Development Dataset Evaluation

The final Week 6 evaluation was performed using the 10 supplied development recordings and the Whisper `small.en` model.

| Metric | Result |
|---|---:|
| Recordings evaluated | 10 |
| Whisper model | small.en |
| Corpus raw WER | 7.77% |
| Corpus normalized WER | 5.36% |
| Individual acceptance threshold | Below 15% |
| Individual recordings passing | 10/10 |
| Individual recordings failing | 0 |
| Individual acceptance result | Met |

All 10 evaluated recordings achieved an individual raw WER below 15%.

Recording 02 was re-transcribed using an improved medical vocabulary prompt and decoding configuration. Its raw WER decreased from 20.00% to 10.00%.

The evaluation used the supplied development dataset. Corpus-level WER is supplementary; the individual raw WER threshold is the primary acceptance criterion.

### 5. Additional Synthetic Audio Evaluation

To conduct an additional evaluation, 10 medical dictation recordings were generated using ElevenLabs.

Each audio recording was compared against its corresponding reference transcript.

**Evaluation configuration:**
- Number of recordings: 10
- Whisper model: `small`
- Audio source: ElevenLabs-generated synthetic speech
- Primary metric: Raw Word Error Rate
- Acceptance threshold: Below 15%

#### Per-recording results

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

#### Overall synthetic evaluation

| Metric | Result |
|---|---:|
| Recordings evaluated | 10 |
| Individual recordings passing | 10/10 |
| Individual recordings failing | 0 |
| Corpus raw WER | 8.12% |
| Individual raw WER target | Below 15% |
| Synthetic evaluation result | All individual targets met |

All 10 synthetic recordings achieved an individual raw WER below 15%.

**Evidence files:**

- `src/evaluate_synthetic.py`
- `outputs/held_out_synthetic/synthetic_wer_results.csv`
- `outputs/held_out_synthetic/synthetic_evaluation_metadata.json`

The raw and cleaned transcripts and generated SOAP notes are also retained in the corresponding output directories.

### 6. Functional CLI Verification

The command-line interface was verified successfully.

Display available CLI options:

```bash
python main.py --help
```

Run a single audio recording:

```bash
python main.py data/audio/aiml_medical_audio_01.mp3 --model small
```

The execution successfully completed:

1. Audio transcription using Whisper.
2. Medical terminology cleaning.
3. SOAP note generation using Groq.
4. Saving the generated outputs.

Generated files:

```text
outputs/
├── transcripts/
│   ├── aiml_medical_audio_01_raw.txt
│   └── aiml_medical_audio_01_cleaned.txt
└── soap_notes/
    └── aiml_medical_audio_01_soap.txt
```

Batch processing of the additional synthetic recordings was also verified:

```bash
python main.py --batch \
  --audio-dir data/held_out_synthetic/audio \
  --model small \
  --output-dir outputs/held_out_synthetic
```

**Batch execution result:**
- Successful recordings: 10
- Failed recordings: 0

### 7. SOAP Generation Results

The SOAP formatter was tested using 10 transcripts.

| Metric | Result |
|---|---:|
| Transcripts processed | 10 |
| Successful SOAP generations | 10 |
| Failed generations | 0 |

All generated notes contain the four SOAP sections: Subjective, Objective, Assessment, and Plan.

Unsupported information is marked as "Not mentioned" rather than invented.

### 8. Automated Testing

The complete pytest regression suite was executed.

**Result: 15 passed in 43.97 seconds.**

Test coverage includes:

- Medical abbreviation expansion.
- Medical terminology correction.
- Input validation.
- Pipeline output generation.
- Missing audio handling.
- SOAP formatter initialization and response handling.

### 9. Known Limitations

- The Week 6 client-provided recordings form a development dataset, not an independent held-out test set.
- The additional ElevenLabs recordings are synthetic speech and do not represent independently collected real-world clinical recordings.
- Synthetic evaluation results must not be interpreted as independent clinical validation.
- Reference transcripts require human verification against their corresponding audio recordings.
- Medical terminology correction is dictionary-based and limited to predefined terms.
- Groq SOAP generation requires internet connectivity and a valid API key.
- WER measures textual differences and does not establish medical correctness.
- Generated transcripts and SOAP notes require qualified clinical review before use in patient care.

### 10. Final Status

The medical audio transcription, terminology cleaning, SOAP generation, CLI, and evaluation workflows have been implemented and tested.

The Week 6 development evaluation achieved the required individual raw WER threshold on all 10 supplied recordings.

The additional synthetic evaluation also achieved individual raw WER below 15% on all 10 recordings, with a corpus raw WER of 8.12%.

The CLI was successfully demonstrated for individual and batch audio processing, and all 15 automated regression tests passed.

**Week 6 transcription acceptance criteria: Met on the supplied development dataset.**

**Additional synthetic evaluation: All 10 individual recording targets met.**

**Independent real-world clinical held-out evaluation: Still pending.**