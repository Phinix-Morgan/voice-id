from __future__ import annotations

import json
import sys
import uuid
from pathlib import Path

from flask import (
    Flask,
    Response,
    jsonify,
    render_template,
    request,
    stream_with_context,
)
from werkzeug.utils import secure_filename

import os

# ---------------------------------------------------------------------------
# Project paths
# ---------------------------------------------------------------------------

ROOT_DIR = Path(__file__).resolve().parent.parent

SRC_DIR = ROOT_DIR / "src"
UPLOAD_DIR = ROOT_DIR / "data" / "evaluation" / "uploads"

UPLOAD_DIR.mkdir(
    parents=True,
    exist_ok=True,
)


if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))


from voice_id.audio import normalize_audio  # noqa: E402
from voice_id.pipeline import process_audio  # noqa: E402
from voice_id.notes import (  # noqa: E402
    NotesContentError,
    NotesError,
    NotesQuotaError,
    generate_deep_dive,
    generate_notes,
)
from voice_id.assistant import (  # noqa: E402
    AssistantError,
    TTSUnavailable,
    answer_question,
    service_health,
    stream_answer,
    synthesize_speech,
    transcribe_question,
)
from voice_id.transcription import VoskUnavailableError


# ---------------------------------------------------------------------------
# Flask application
# ---------------------------------------------------------------------------

app = Flask(__name__)

app.config["MAX_CONTENT_LENGTH"] = 200 * 1024 * 1024


ALLOWED_EXTENSIONS = {
    ".wav",
    ".mp3",
    ".aac",
    ".m4a",
    ".flac",
    ".ogg",
    ".webm",
}

ASSISTANT_AUDIO_EXTENSIONS = ALLOWED_EXTENSIONS | {".opus"}


# ---------------------------------------------------------------------------
# Analysis store
#
# In-memory ticket system: analysis_id -> {"result", "notes", "deepdives"}.
# "result" is the pipeline output; "notes" is the cached generated notes
# (None until first requested); "deepdives" maps topic keys to cached
# deep dives.
#
# This dict is the single swap point for future persistence —
# replacing it with a disk/database store changes nothing else.
# ---------------------------------------------------------------------------

ANALYSES: dict[str, dict] = {}

MAX_STORED_ANALYSES = 20


def store_analysis(result: dict) -> str:

    # Evict the oldest analysis when the cap is reached
    if len(ANALYSES) >= MAX_STORED_ANALYSES:
        ANALYSES.pop(next(iter(ANALYSES)))

    analysis_id = uuid.uuid4().hex

    ANALYSES[analysis_id] = {
        "result": result,
        "notes": None,
        "deepdives": {},
    }

    return analysis_id


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def allowed_file(filename: str) -> bool:
    suffix = Path(filename).suffix.lower()

    return suffix in ALLOWED_EXTENSIONS


def error_response(
    message: str,
    status_code: int,
):
    return jsonify(
        {
            "success": False,
            "error": message,
        }
    ), status_code


def format_timestamp(seconds) -> str:

    try:
        total = int(round(float(seconds)))

    except (TypeError, ValueError):
        return ""

    minutes, secs = divmod(total, 60)

    return f"{minutes:02d}:{secs:02d}"


def notes_to_markdown(notes: dict) -> str:

    lines = []

    lines.append(f"# {notes.get('title', 'Session notes')}")
    lines.append("")

    if notes.get("mode"):
        lines.append(f"**Mode:** {notes['mode']}")
        lines.append("")

    if notes.get("tldr"):
        lines.append("## Summary")
        lines.append("")
        lines.append(notes["tldr"])
        lines.append("")

    topics = notes.get("topics") or []

    if topics:
        lines.append("## Topics")
        lines.append("")

        for topic in topics:
            start = format_timestamp(topic.get("start"))
            end = format_timestamp(topic.get("end"))

            lines.append(f"### {topic.get('name', 'Untitled')} ({start} – {end})")
            lines.append("")

            if topic.get("summary"):
                lines.append(topic["summary"])
                lines.append("")

            for point in topic.get("key_points") or []:
                lines.append(f"- {point}")

            lines.append("")

            for diagram in topic.get("diagrams") or []:
                title = diagram.get("title") or "Diagram"

                lines.append(f"**{title}**")
                lines.append("")
                lines.append("```mermaid")
                lines.append(diagram.get("mermaid", ""))
                lines.append("```")
                lines.append("")

    concepts = notes.get("concepts") or []

    if concepts:
        lines.append("## Key Concepts")
        lines.append("")

        for concept in concepts:
            lines.append(
                f"**{concept.get('term', '')}** — {concept.get('definition', '')}"
            )

            stamps = ", ".join(
                format_timestamp(ts)
                for ts in concept.get("timestamps") or []
            )

            if stamps:
                lines.append(f"  *(mentioned at {stamps})*")

            lines.append("")

    contributions = notes.get("speaker_contributions") or []

    if contributions:
        lines.append("## Speaker Contributions")
        lines.append("")

        for contribution in contributions:
            lines.append(f"### {contribution.get('speaker', 'unknown')}")
            lines.append("")

            for point in contribution.get("points") or []:
                lines.append(f"- {point}")

            lines.append("")

    action_items = notes.get("action_items") or []

    if action_items:
        lines.append("## Action Items")
        lines.append("")

        for item in action_items:
            owner = item.get("owner")
            owner_text = f" *(owner: {owner})*" if owner else ""

            stamp = format_timestamp(item.get("timestamp"))
            stamp_text = f" `[{stamp}]`" if stamp else ""

            lines.append(f"- [ ] {item.get('task', '')}{owner_text}{stamp_text}")

        lines.append("")

    diagram = notes.get("diagram")

    if diagram:
        lines.append("## Diagram")
        lines.append("")
        lines.append("```mermaid")
        lines.append(diagram)
        lines.append("```")
        lines.append("")

    return "\n".join(lines).strip() + "\n"


def find_topic(record: dict, payload: dict) -> dict | None:
    """Locate a topic inside the cached notes by name + start time."""

    notes = record.get("notes")

    if not isinstance(notes, dict):
        return None

    name = str(payload.get("name") or "").strip()

    try:
        start = float(payload.get("start"))

    except (TypeError, ValueError):
        start = None

    topics = notes.get("topics") or []

    if start is not None:
        for topic in topics:
            if topic.get("name") == name and abs(
                float(topic.get("start", 0.0)) - start
            ) < 0.5:
                return topic

    for topic in topics:
        if name and topic.get("name") == name:
            return topic

    return None


def find_cached_deep_dive(record: dict, topic: dict | None) -> dict | None:
    """Return the cached deep dive for the selected topic, if available."""

    if not isinstance(topic, dict):
        return None

    found = find_topic(
        record,
        {
            "name": topic.get("name"),
            "start": topic.get("start"),
        },
    )

    if found is None:
        found = topic

    name = str(found.get("name") or "").strip()

    try:
        start = float(found.get("start", 0.0))
    except (TypeError, ValueError):
        start = 0.0

    if not name:
        return None

    deepdives = record.get("deepdives") or {}
    deep_dive = deepdives.get(f"{name}::{start:.2f}")

    return deep_dive if isinstance(deep_dive, dict) else None


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.get("/")
def index():
    return render_template("index.html")


@app.post("/api/analyze")
def analyze_audio():

    if "audio" not in request.files:
        return error_response(
            "No audio file was uploaded.",
            400,
        )

    uploaded_file = request.files["audio"]

    if not uploaded_file.filename:
        return error_response(
            "No audio file was selected.",
            400,
        )

    if not allowed_file(
        uploaded_file.filename
    ):
        return error_response(
            (
                "Unsupported audio format. "
                "Supported formats: WAV, MP3, AAC, M4A, "
                "FLAC, OGG and WEBM."
            ),
            400,
        )

    original_name = secure_filename(
        uploaded_file.filename
    )

    unique_name = (
        f"{uuid.uuid4().hex}_"
        f"{original_name}"
    )

    audio_path = UPLOAD_DIR / unique_name

    normalized_path = None

    try:

        # ---------------------------------------------------------------
        # 1. Save uploaded file
        # ---------------------------------------------------------------

        uploaded_file.save(
            audio_path
        )

        # ---------------------------------------------------------------
        # 2. Normalize audio
        #
        # Every supported input format is converted into the format
        # expected by the ML pipeline.
        # ---------------------------------------------------------------

        normalized_path = normalize_audio(
            audio_path
        )

        # ---------------------------------------------------------------
        # 3. Run complete Voice ID pipeline
        #
        # Diarization
        # → transcription
        # → alignment
        # ---------------------------------------------------------------

        result = process_audio(
            normalized_path
        )

        # ---------------------------------------------------------------
        # 4. Store result and issue analysis_id ticket
        #
        # The ticket lets /api/notes and the export route reference
        # this analysis without the browser re-sending anything.
        # ---------------------------------------------------------------

        analysis_id = store_analysis(
            result
        )

        return jsonify(
            {
                "success": True,
                "analysis_id": analysis_id,
                "result": result,
            }
        )

    except VoskUnavailableError:

        app.logger.warning(
            "Vosk transcription service is temporarily unavailable."
        )

        return error_response(
            (
                "Transcription is temporarily unavailable. "
                "Please try the analysis again."
            ),
            503,
        )

    except FileNotFoundError as exc:

        app.logger.warning(
            "Audio file error: %s",
            exc,
        )

        return error_response(
            str(exc),
            400,
        )

    except ValueError as exc:

        app.logger.warning(
            "Audio validation error: %s",
            exc,
        )

        return error_response(
            str(exc),
            400,
        )

    except RuntimeError as exc:

        app.logger.exception(
            "Audio processing failed."
        )

        return error_response(
            str(exc),
            500,
        )

    except Exception:

        app.logger.exception(
            "Unexpected audio processing failure."
        )

        return error_response(
            (
                "The audio could not be analyzed. "
                "Please try again."
            ),
            500,
        )

    finally:

        # ---------------------------------------------------------------
        # Remove uploaded source file
        # ---------------------------------------------------------------

        if audio_path.exists():
            audio_path.unlink()

        # ---------------------------------------------------------------
        # Remove normalized temporary WAV
        # ---------------------------------------------------------------

        if normalized_path is not None:
            normalized_path = Path(
                normalized_path
            )

            if normalized_path.exists():
                normalized_path.unlink()


@app.post("/api/notes")
def create_notes():

    payload = request.get_json(
        silent=True
    )

    if not isinstance(payload, dict) or not payload.get("analysis_id"):
        return error_response(
            "No analysis_id was provided.",
            400,
        )

    analysis_id = payload["analysis_id"]

    record = ANALYSES.get(
        analysis_id
    )

    if record is None:
        return error_response(
            "Unknown analysis. Please analyze the audio again.",
            404,
        )

    # ---------------------------------------------------------------
    # 1. Serve cached notes when they already exist
    # ---------------------------------------------------------------

    if record["notes"] is not None:
        return jsonify(
            {
                "success": True,
                "cached": True,
                "notes": record["notes"],
            }
        )

    # ---------------------------------------------------------------
    # 2. Generate and validate notes from the stored result
    # ---------------------------------------------------------------

    try:

        notes = generate_notes(
            record["result"]
        )

    except NotesQuotaError as exc:

        app.logger.warning(
            "Notes quota exhausted: %s",
            exc,
        )

        return error_response(
            str(exc),
            503,
        )

    except NotesContentError as exc:

        app.logger.warning(
            "Notes content error: %s",
            exc,
        )

        return error_response(
            str(exc),
            400,
        )

    except NotesError as exc:

        app.logger.warning(
            "Notes generation failed: %s",
            exc,
        )

        return error_response(
            (
                "Notes could not be generated right now. "
                "Please try again shortly."
            ),
            503,
        )

    except Exception:

        app.logger.exception(
            "Unexpected notes generation failure."
        )

        return error_response(
            "Notes could not be generated. Please try again.",
            500,
        )

    # ---------------------------------------------------------------
    # 3. Cache for repeat views and export
    # ---------------------------------------------------------------

    record["notes"] = notes

    return jsonify(
        {
            "success": True,
            "cached": False,
            "notes": notes,
        }
    )


@app.post("/api/deepdive")
def create_deep_dive():

    payload = request.get_json(
        silent=True
    )

    if not isinstance(payload, dict) or not payload.get("analysis_id"):
        return error_response(
            "No analysis_id was provided.",
            400,
        )

    analysis_id = payload["analysis_id"]

    record = ANALYSES.get(
        analysis_id
    )

    if record is None:
        return error_response(
            "Unknown analysis. Please analyze the audio again.",
            404,
        )

    # ---------------------------------------------------------------
    # 1. Deep dives build on top of generated notes
    # ---------------------------------------------------------------

    if not isinstance(record.get("notes"), dict):
        return error_response(
            "Generate notes before requesting a deep dive.",
            400,
        )

    # ---------------------------------------------------------------
    # 2. Locate the requested topic inside the cached notes
    # ---------------------------------------------------------------

    topic = find_topic(
        record,
        payload,
    )

    if topic is None:
        return error_response(
            "That topic was not found in this analysis.",
            404,
        )

    topic_key = (
        f"{topic.get('name', 'topic')}::"
        f"{float(topic.get('start', 0.0)):.2f}"
    )

    deepdives = record.setdefault(
        "deepdives",
        {},
    )

    # ---------------------------------------------------------------
    # 3. Serve the cached deep dive when it already exists
    # ---------------------------------------------------------------

    if topic_key in deepdives:
        return jsonify(
            {
                "success": True,
                "cached": True,
                "deep_dive": deepdives[topic_key],
            }
        )

    # ---------------------------------------------------------------
    # 4. Generate and validate the deep dive
    # ---------------------------------------------------------------

    try:

        deep_dive = generate_deep_dive(
            record["result"],
            topic,
        )

    except NotesQuotaError as exc:

        app.logger.warning(
            "Deep dive quota exhausted: %s",
            exc,
        )

        return error_response(
            str(exc),
            503,
        )

    except NotesContentError as exc:

        app.logger.warning(
            "Deep dive content error: %s",
            exc,
        )

        return error_response(
            str(exc),
            400,
        )

    except NotesError as exc:

        app.logger.warning(
            "Deep dive generation failed: %s",
            exc,
        )

        return error_response(
            (
                "The deep dive could not be generated right now. "
                "Please try again shortly."
            ),
            503,
        )

    except Exception:

        app.logger.exception(
            "Unexpected deep dive generation failure."
        )

        return error_response(
            "The deep dive could not be generated. Please try again.",
            500,
        )

    # ---------------------------------------------------------------
    # 5. Cache for repeat opens
    # ---------------------------------------------------------------

    deepdives[topic_key] = deep_dive

    return jsonify(
        {
            "success": True,
            "cached": False,
            "deep_dive": deep_dive,
        }
    )


@app.get("/api/notes/<analysis_id>/export")
def export_notes(analysis_id):

    record = ANALYSES.get(
        analysis_id
    )

    if record is None:
        return error_response(
            "Unknown analysis.",
            404,
        )

    if record["notes"] is None:
        return error_response(
            "Notes have not been generated yet.",
            404,
        )

    markdown = notes_to_markdown(
        record["notes"]
    )

    return Response(
        markdown,
        mimetype="text/markdown",
        headers={
            "Content-Disposition": (
                f"attachment; filename=voice-id-notes-{analysis_id}.md"
            ),
        },
    )


# ---------------------------------------------------------------------------
# Recording assistant
# ---------------------------------------------------------------------------

@app.get("/api/assistant/health")
def assistant_health():

    return jsonify(
        {
            "success": True,
            **service_health(),
        }
    )


@app.post("/api/assistant/ask")
def assistant_ask():

    payload = request.get_json(
        silent=True
    )

    if not isinstance(payload, dict) or not payload.get("analysis_id"):
        return error_response(
            "No analysis_id was provided.",
            400,
        )

    record = ANALYSES.get(
        payload["analysis_id"]
    )

    if record is None:
        return error_response(
            "Unknown analysis. Please analyze the audio again.",
            404,
        )

    question = str(
        payload.get("question") or ""
    ).strip()

    if not question:
        return error_response(
            "Please ask a question.",
            400,
        )

    topic = (
        payload.get("topic")
        if isinstance(payload.get("topic"), dict)
        else None
    )

    history = (
        payload.get("history")
        if isinstance(payload.get("history"), list)
        else []
    )

    try:

        result = answer_question(
            record["result"],
            question,
            topic=topic,
            history=history,
            lecture=record.get("notes"),
            deep_dive=find_cached_deep_dive(record, topic),
        )

    except AssistantError as exc:

        app.logger.warning(
            "Assistant answer failed: %s",
            exc,
        )

        return error_response(
            str(exc),
            503,
        )

    except Exception:

        app.logger.exception(
            "Unexpected assistant answer failure."
        )

        return error_response(
            "The assistant could not answer that question. "
            "Please try again.",
            500,
        )

    return jsonify(
        {
            "success": True,
            **result,
        }
    )


@app.post("/api/assistant/ask_stream")
def assistant_ask_stream():

    payload = request.get_json(
        silent=True
    )

    if not isinstance(payload, dict) or not payload.get("analysis_id"):
        return error_response(
            "No analysis_id was provided.",
            400,
        )

    record = ANALYSES.get(
        payload["analysis_id"]
    )

    if record is None:
        return error_response(
            "Unknown analysis. Please analyze the audio again.",
            404,
        )

    question = str(
        payload.get("question") or ""
    ).strip()

    if not question:
        return error_response(
            "Please ask a question.",
            400,
        )

    topic = (
        payload.get("topic")
        if isinstance(payload.get("topic"), dict)
        else None
    )

    history = (
        payload.get("history")
        if isinstance(payload.get("history"), list)
        else []
    )

    def generate():

        try:

            for event in stream_answer(
                record["result"],
                question,
                topic=topic,
                history=history,
                lecture=record.get("notes"),
                deep_dive=find_cached_deep_dive(record, topic),
            ):
                yield (
                    json.dumps(event, ensure_ascii=False)
                    + "\n"
                )

        except AssistantError as exc:

            app.logger.warning(
                "Assistant stream failed: %s",
                exc,
            )

            yield (
                json.dumps(
                    {
                        "type": "error",
                        "message": str(exc),
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )

        except Exception:

            app.logger.exception(
                "Unexpected assistant stream failure."
            )

            yield (
                json.dumps(
                    {
                        "type": "error",
                        "message": (
                            "The assistant could not answer that "
                            "question. Please try again."
                        ),
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )

    return Response(
        stream_with_context(generate()),
        mimetype="application/x-ndjson",
        headers={
            "Cache-Control": "no-store",
            "X-Accel-Buffering": "no",
        },
    )


@app.post("/api/assistant/transcribe")
def assistant_transcribe():

    if "audio" not in request.files:
        return error_response(
            "No audio was uploaded.",
            400,
        )

    uploaded_file = request.files["audio"]

    if not uploaded_file.filename:
        return error_response(
            "No audio file was selected.",
            400,
        )

    suffix = Path(
        uploaded_file.filename
    ).suffix.lower()

    if suffix not in ASSISTANT_AUDIO_EXTENSIONS:
        return error_response(
            "Unsupported audio format for the question.",
            400,
        )

    source_path = (
        UPLOAD_DIR
        / f"assistant_{uuid.uuid4().hex}{suffix}"
    )

    normalized_path = None

    try:

        uploaded_file.save(
            source_path
        )

        normalized_path = normalize_audio(
            source_path
        )

        text = transcribe_question(
            normalized_path
        )

        return jsonify(
            {
                "success": True,
                "text": text,
            }
        )

    except AssistantError as exc:

        app.logger.warning(
            "Assistant transcription failed: %s",
            exc,
        )

        return error_response(
            str(exc),
            503,
        )

    except Exception:

        app.logger.exception(
            "Unexpected assistant transcription failure."
        )

        return error_response(
            (
                "The question could not be transcribed. "
                "Please try again."
            ),
            500,
        )

    finally:

        for path in (source_path, normalized_path):

            if path is None:
                continue

            path = Path(path)

            try:
                if path.exists():
                    path.unlink()
            except OSError:
                pass


@app.post("/api/assistant/tts")
def assistant_tts():

    payload = request.get_json(
        silent=True
    )

    if not isinstance(payload, dict):
        return error_response(
            "No speech text was provided.",
            400,
        )

    text = str(
        payload.get("text") or ""
    ).strip()

    if not text:
        return error_response(
            "No speech text was provided.",
            400,
        )

    # Keep spoken replies bounded — this endpoint is for short answers.
    if len(text) > 2000:
        text = text[:2000]

    try:

        audio = synthesize_speech(
            text
        )

    except TTSUnavailable as exc:

        app.logger.info(
            "Local text-to-speech unavailable: %s",
            exc,
        )

        return error_response(
            "Local text-to-speech is unavailable.",
            503,
        )

    except AssistantError as exc:

        return error_response(
            str(exc),
            503,
        )

    return Response(
        audio,
        mimetype="audio/wav",
        headers={
            "Cache-Control": "no-store",
        },
    )


# ---------------------------------------------------------------------------
# Error handlers
# ---------------------------------------------------------------------------

@app.errorhandler(413)
def request_entity_too_large(_error):

    return error_response(
        (
            "The uploaded file is too large. "
            "Maximum size is 200 MB."
        ),
        413,
    )


# ---------------------------------------------------------------------------
# Development entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    app.run(
        host="0.0.0.0",
        port=int(os.environ.get("PORT", 5000)),
        debug=False,
        use_reloader=False,
    )
