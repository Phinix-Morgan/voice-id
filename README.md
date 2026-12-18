# Voice ID

**Speaker-aware audio intelligence: turn a recording into a timestamped, speaker-attributed transcript, structured notes, and an interactive question-answering workspace.**

Voice ID combines local speech recognition and speaker embeddings with optional language-model assistance. It is designed for lectures, meetings, interviews and other recordings where understanding *who said what, when* matters.

![Voice ID analysis workspace](docs/screenshots/analysis.png)

## Capabilities

- Upload a recording or record audio in the browser; normalize it to mono 16 kHz audio.
- Transcribe speech locally with faster-whisper and identify speaker turns using SpeechBrain ECAPA-TDNN embeddings.
- Match enrolled voices against known speaker profiles, and cluster unfamiliar voices under anonymous speaker labels.
- Align speaker turns with timestamped transcript segments.
- Generate structured notes, topics, concepts, action items and diagrams; expand topics into deeper explanations and export notes as Markdown.
- Ask questions about an analysis using a transcript-aware assistant with evidence timestamps, streamed responses, optional spoken questions and text-to-speech playback.

## Architecture

```mermaid
flowchart LR
    A[Audio upload or recording] --> B[FFmpeg normalization]
    B --> C[ECAPA-TDNN speaker embeddings]
    B --> D[faster-whisper transcription]
    C --> E[Speaker matching and diarization]
    D --> F[Timestamp alignment]
    E --> F
    F --> G[Speaker-attributed transcript]
    G --> H[Notes and topic deep dives]
    G --> I[Retrieval and assistant]
    H --> I
    I --> J[Optional local TTS]
```

| Layer | Implementation |
| --- | --- |
| Web application | Flask, HTML/CSS/JavaScript |
| Speech recognition | faster-whisper small, CPU INT8; voice activity detection |
| Speaker recognition | SpeechBrain ECAPA-TDNN, PyTorch, cosine-similarity matching |
| Notes | Gemini with Groq fallback |
| Assistant | Lexical transcript retrieval, Ollama-first generation, optional Gemini/Groq fallback |
| Audio | FFmpeg, torchaudio, soundfile; optional external local TTS |
| Dependencies | Python 3.12, uv and committed lockfile |

## Quick start

### Prerequisites

- Git, [uv](https://docs.astral.sh/uv/) and Python 3.12 (uv can install it).
- FFmpeg in your system PATH; a working audio/PyTorch runtime for your platform.
- Internet access on the initial run to download pretrained ECAPA-TDNN and Whisper weights.
- Sufficient RAM and disk space for the models. A CUDA-compatible GPU is optional for speaker embedding extraction; the implemented Whisper path runs on CPU.

Install FFmpeg with your system package manager (for example, `sudo pacman -S ffmpeg` on Arch Linux or `sudo apt install ffmpeg` on Debian/Ubuntu).

### Install and run

From a terminal:

```bash
git clone https://github.com/Phinix-Morgan/voice-id.git
cd voice-id
uv python install 3.12
uv sync --locked
ffmpeg -version
uv run python web/app.py
```

Open **http://localhost:5000**. No language-model API key is required for the core audio analysis. The first analysis can take longer while models download and initialize. If you encounter PyTorch wheel or CUDA compatibility errors, use a supported platform/runtime for the versions in `pyproject.toml` and `uv.lock`; modifying them may require regenerating the lockfile.

### Use the application

1. Upload a WAV, MP3, M4A, AAC, FLAC, OGG or WebM file (maximum request size is 200 MiB), or use the recording option. Microphone access requires browser permission and localhost or HTTPS.
2. Run analysis and inspect the speakers, transcript and timestamps.
3. Configure a notes provider if you want generated notes and topic deep dives.
4. Configure Ollama or cloud fallback for the assistant, then ask questions about the transcript or selected topic.
5. Export generated notes before restarting the server. The current application stores up to 20 analyses and their generated content in process memory; old analyses are evicted, and restarts clear the store.

## Optional services and configuration

Create a local `.env` at the repository root for the features you intend to use. Do not commit credentials.

| Variable | Purpose / default |
| --- | --- |
| `GEMINI_API_KEY` | Gemini notes and cloud assistant access |
| `NOTES_MODEL` | Notes model; default `gemini-3.5-flash` |
| `GROQ_API_KEY` | Optional fallback for notes and assistant |
| `GROQ_NOTES_MODEL` | Override the Groq notes model |
| `OLLAMA_BASE_URL` | Local Ollama endpoint; default `http://localhost:11434` |
| `OLLAMA_MODEL` | Local assistant model; default `qwen3:4b-instruct` |
| `ASSISTANT_GENERAL_KNOWLEDGE` | Set to `0` for transcript-focused answers rather than general explanations |
| `ASSISTANT_STT_MODEL` | Speech-question Whisper model; default `small` |
| `LOCAL_TTS_URL` | External local TTS service; default `http://127.0.0.1:5056` |

Set the server port with the shell environment variable `PORT` (default 5000). Model availability depends on the installed Ollama models and provider account; override model identifiers when needed.

### Local assistant

Install [Ollama](https://ollama.com/), start its service (or run `ollama serve` in a separate terminal), and make a compatible instruction model available:

```bash
ollama list
# Pull the configured model if available, or select an installed model via OLLAMA_MODEL.
ollama pull qwen3:4b-instruct
```

The assistant retrieves transcript passages and can use the generated notes and selected topic for context. Its evidence timestamps indicate retrieved passages, not independently verified answers. Cloud fallbacks may send transcript context and questions to the configured external provider.

### Speech playback

Text-to-speech is optional. The app expects an independently running service at `LOCAL_TTS_URL`, providing `GET /health` and `POST /tts` with JSON `{"text":"..."}` and WAV audio in response. No TTS model server is bundled in this repository. Speech questions use local faster-whisper and do not require the TTS service.

## Speaker enrollment (optional)

Place clean, consented WAV samples for each known speaker under `data/processed/known/<speaker>/`. From the repository root:

```bash
mkdir -p data/processed/known/speaker_01
# Copy one or more speaker-only WAV samples into that directory first.
uv run python -m voice_id.embeddings known speaker_01
```

The enrollment CLI saves one `.pt` embedding per sample in the speaker's `embeddings/` directory. The diarization pipeline uses these profiles for known-speaker matching; without enrollments, anonymous speaker labels can still be produced. Accuracy depends on sample quality, overlap, noise and similarity between speakers.

For command-line analysis, normalize the source and pass the resulting WAV path to the pipeline:

```bash
uv run python -m voice_id.audio "path/to/recording.mp3"
uv run python -m voice_id.pipeline "path/to/normalized.wav"
```

Use the actual output path printed by the first command.

## API

All routes are relative to the Flask server. The analysis ID returned by the upload endpoint is used by downstream requests.

| Method and endpoint | Request / result |
| --- | --- |
| `GET /` | Web interface |
| `POST /api/analyze` | Multipart field `audio`; returns analysis ID, speakers, transcription, diarization and aligned transcript |
| `POST /api/notes` | JSON `analysis_id`; generates/caches structured notes |
| `POST /api/deepdive` | JSON `analysis_id`, topic `name` and optional `start`; requires generated notes |
| `GET /api/notes/<analysis_id>/export` | Markdown export |
| `GET /api/assistant/health` | Local Ollama and speech service reachability |
| `POST /api/assistant/ask` | JSON `analysis_id`, `question`, optional `topic` and `history`; answer and evidence |
| `POST /api/assistant/ask_stream` | Same request, streamed newline-delimited JSON events |
| `POST /api/assistant/transcribe` | Multipart field `audio`; transcribes a spoken question |
| `POST /api/assistant/tts` | JSON `text`; returns WAV audio when TTS service is available |

Example:

```bash
curl -F 'audio=@recording.wav' http://localhost:5000/api/analyze
curl -H 'Content-Type: application/json' \
  -d '{"analysis_id":"REPLACE_WITH_ANALYSIS_ID","question":"What were the main decisions?"}' \
  http://localhost:5000/api/assistant/ask
```

## Repository layout

```text
voice-id/
├── src/voice_id/          # Audio preprocessing, embeddings, diarization, transcription,
│                         # pipeline, notes and assistant
├── web/                  # Flask server, templates and browser assets
├── tests/                # Speech segmentation, retrieval, context and streaming tests
├── docs/screenshots/     # Application previews
├── pyproject.toml        # Python project metadata and dependencies
├── uv.lock               # Dependency lockfile
└── Dockerfile            # CPU-oriented container definition
```

## Testing

```bash
uv run python -m unittest discover -s tests
```

The included unit tests cover assistant speech chunking, evidence retrieval, context budgets and streaming behavior. They do not establish diarization accuracy or end-to-end deployment readiness. For a manual smoke test, upload a short consented recording with two distinguishable speakers, inspect timestamps and labels, then exercise notes and assistant features with the appropriate services configured.

## Deployment and operational considerations

The repository includes a CPU-oriented Dockerfile, but its manually maintained dependency list does not include all current application dependencies (including the explicit HTTP/LLM and validation dependencies in `pyproject.toml`). Use the locked local installation above as the primary setup, and reconcile the container dependency list and validate the build before relying on it. Ollama, TTS and speaker enrollment data need separate provisioning in a container deployment.

The current Flask entry point binds to `0.0.0.0` and uses the development server. Before exposing it publicly, provide authentication and authorization, HTTPS, upload quotas, request timeouts, persistent/shared analysis storage, and a production WSGI deployment strategy. Multiple workers do not share the in-memory analysis store. Use consented recordings and protect speaker embeddings; temporary-file cleanup is not a comprehensive retention policy. Review cloud-provider data handling before enabling notes or fallback generation.

## Limitations

- Overlapping speakers, unusual acoustic conditions and similar voices can reduce diarization and identification quality. This is not a biometric security or identity-verification system.
- Transcription and AI-generated notes or answers can be incomplete or incorrect; inspect the original recording and timestamps for consequential decisions.
- The repository does not include a maintained end-to-end benchmark, accuracy guarantee or production deployment certification.
- Generated analysis records are currently temporary, not durable user workspaces.

## License

Copyright © 2026 Phinix-Morgan. All rights reserved. As stated in the previous README, this repository does not currently grant an open-source license. Public source visibility does not grant permission to use, copy, modify, distribute, sublicense or sell the software without explicit authorization from the copyright holder.
