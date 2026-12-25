# Week 8 Project Reflection

## HealthFirst Diagnostics --- Medical Audio Transcription and Offline SOAP Note Generation

### 1. Project Overview

During this project, I worked on a medical audio processing workflow for
HealthFirst Diagnostics. The objective was to build a command-line
application that takes a medical audio recording, converts speech into
text using a locally run Whisper model, applies medical terminology
post-processing, and organizes the cleaned transcript into a draft SOAP
note.

The project helped me understand how speech recognition and natural
language processing can support clinical documentation. I also learned
that a healthcare-related system must be designed carefully: the output
should preserve what was said, avoid inventing clinical information, and
remain subject to review by a qualified clinician.

### 2. What Worked Well

Several parts of the implementation worked as intended:

-   **Local speech recognition:** I integrated Whisper so that audio
    transcription can be performed using a model running locally once
    the model is available on the machine.
-   **Medical text post-processing:** I implemented a cleaning stage to
    handle selected medical terminology and abbreviations after
    transcription.
-   **Offline SOAP formatting:** I updated the SOAP generation stage to
    use deterministic Python rules rather than depending on a Groq API
    call. The current SOAP formatter therefore does not require a Groq
    API key.
-   **Command-line workflow:** The application supports processing an
    individual audio file and processing a directory of audio files in
    batch mode.
-   **Batch execution:** The final batch run processed 10 recordings
    successfully, with 10 successful entries and no processing failures
    in the batch summary.
-   **Automated testing:** The latest test run completed with 21 tests
    passing.

These results show that the main application workflow is implemented and
can process the supplied project recordings. They are engineering
verification results and should not be interpreted as proof of clinical
readiness.

### 3. Challenges Faced

One important challenge was making SOAP generation independent of an
external language-model API. An API-dependent approach would require
network access and a configured key. I changed the formatter to use
local, deterministic Python rules so that the current SOAP generation
stage does not require a Groq API key.

Another challenge was evaluating transcription quality. Word Error Rate
(WER) provides a measurable way to compare a generated transcript with a
reference transcript, but it does not establish whether the clinical
meaning is correct. The available development evaluation reported a
corpus raw WER of 7.767% and a normalized WER of 5.3571%. A separate
synthetic-audio evaluation reported a corpus raw WER of approximately
8.12%. These are useful development results, but neither replaces
evaluation on an independent, held-out set of real clinical recordings.

I also learned that rule-based SOAP formatting has limitations. A
sentence may contain information that does not fit neatly into one
section, and a rule may place it in an imperfect section. The generated
note therefore needs careful human review.

### 4. Skills and Knowledge Improved

This project helped me improve my skills in the following areas:

-   **Automatic Speech Recognition (ASR):** Understanding how Whisper
    converts recorded speech into text and how model selection affects
    processing.
-   **Python development:** Building and connecting modules into a
    command-line application.
-   **Natural Language Processing:** Applying post-processing to clean
    transcripts and handle medical terminology.
-   **Healthcare text processing:** Understanding the purpose of SOAP
    documentation and the importance of preserving the information
    actually stated.
-   **Testing and evaluation:** Running automated tests, reviewing batch
    results, and using WER to measure transcription differences.
-   **Debugging and integration:** Connecting transcription, cleaning,
    formatting, file handling and batch processing into one workflow.

### 5. What I Would Change or Improve

If I continued developing the project, I would focus on improving
reliability and evaluation before adding more features.

1.  **Improve SOAP extraction:** Expand the formatter and test it
    against a wider range of sentence structures, including sentences
    that contain information relevant to multiple SOAP sections.
2.  **Strengthen medical terminology handling:** Build a larger,
    carefully reviewed terminology and abbreviation resource, while
    avoiding automatic changes that could alter clinical meaning.
3.  **Add independent evaluation:** Test the system on an appropriately
    governed, independent set of real clinical recordings with reference
    transcripts verified by qualified reviewers.
4.  **Review output with clinicians:** Ask healthcare professionals to
    assess transcript accuracy, SOAP section placement, readability and
    usefulness in their workflow.
5.  **Test offline operation more thoroughly:** Verify the complete
    application in a network-disabled environment after all required
    Whisper model files and dependencies have been installed.
6.  **Improve error handling and reporting:** Make it easier to identify
    failed files, missing inputs and incomplete outputs during batch
    processing.

### 6. Recommendations for HealthFirst Diagnostics

For a healthcare organization, I would recommend treating this
application as a documentation-assistance prototype rather than a system
that creates final clinical records automatically.

Before considering operational use, HealthFirst Diagnostics should:

-   Conduct a controlled pilot with appropriate consent, privacy
    safeguards and clinician supervision.
-   Have clinicians verify transcripts and SOAP notes before they are
    used in patient records.
-   Evaluate the system using representative clinical recordings and
    independently checked reference transcripts.
-   Review how errors, uncertain terms and missing information are
    displayed.
-   Establish appropriate access controls, secure storage and retention
    practices for audio recordings and generated notes.

The system should not independently diagnose conditions or recommend
treatment. Its role should remain limited to transcribing and organizing
information for human review.

### 7. Conclusion

Overall, this project gave me practical experience in building an
end-to-end healthcare audio processing application. I was able to
integrate local Whisper transcription, medical text cleaning, offline
rule-based SOAP formatting, command-line execution and batch processing.
The final batch run processed all 10 supplied recordings successfully,
and the latest automated test run passed 21 tests.

The project also taught me that successful execution and a good WER
result are not enough to establish clinical reliability. Independent
real-world evaluation, clinician validation, privacy safeguards and
careful human review are still required.

The most important learning from this project is that AI can assist
healthcare documentation, but accuracy, transparency and clinical
oversight must remain central to the design.
