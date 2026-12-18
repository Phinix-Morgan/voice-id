"""Notes generation stage.

Turns a pipeline result (speaker-attributed transcript) into structured,
timestamped notes using Gemini Flash (with Groq as an automatic fallback),
then validates everything the model returns against the real transcript
before it reaches the UI.

Also generates per-topic deep dives: in-depth explainers grounded in what
was said, extended with general knowledge, with their own diagrams,
lecture connections and references.

Pure module: no Flask, no web imports.

    uv run python -m voice_id.notes result.json
"""

from __future__ import annotations

import json
import logging
import os
import time
import urllib.error
import urllib.request
from dataclasses import dataclass

from pydantic import BaseModel

log = logging.getLogger(__name__)


class NotesError(Exception):
    """Raised when notes cannot be generated from the given result."""


class NotesContentError(NotesError):
    """The transcript itself has too little content for notes."""


class NotesQuotaError(NotesError):
    """Gemini free-tier daily quota is exhausted (and no fallback succeeded)."""


# ---------------------------------------------------------------------------
# Schema — what we FORCE Gemini to return (structured output, no markdown)
# ---------------------------------------------------------------------------

class Diagram(BaseModel):
    title: str = ""
    mermaid: str = ""


class Topic(BaseModel):
    name: str
    summary: str
    start: float
    end: float
    key_points: list[str] = []
    diagrams: list[Diagram] = []


class Concept(BaseModel):
    term: str
    definition: str
    timestamps: list[float] = []
    search_query: str = ""


class SpeakerContribution(BaseModel):
    speaker: str
    points: list[str] = []


class ActionItem(BaseModel):
    task: str
    owner: str | None = None
    timestamp: float | None = None


class Notes(BaseModel):
    title: str
    tldr: str
    mode: str
    topics: list[Topic] = []
    concepts: list[Concept] = []
    speaker_contributions: list[SpeakerContribution] = []
    action_items: list[ActionItem] = []
    diagram: str = ""


# ---------------------------------------------------------------------------
# Deep dive schema
# ---------------------------------------------------------------------------

class DeepDiveSection(BaseModel):
    heading: str
    body: str


class DeepDiveConnection(BaseModel):
    text: str
    timestamp: float | None = None


class DeepDiveReference(BaseModel):
    name: str
    why: str = ""
    search_query: str = ""


class DeepDive(BaseModel):
    title: str
    overview: str
    sections: list[DeepDiveSection] = []
    diagrams: list[Diagram] = []
    connections_to_lecture: list[DeepDiveConnection] = []
    references: list[DeepDiveReference] = []
    further_questions: list[str] = []


# ---------------------------------------------------------------------------
# Result adapter — THE ONLY CODE THAT TOUCHES YOUR RESULT'S SHAPE.
#
# Written from your README + UI screenshot (rows look like
# {start, end, speaker, text}). Each lookup tries a few likely key names;
# if none match it fails loudly and says what to fix.
# ---------------------------------------------------------------------------

@dataclass
class Segment:
    start: float
    end: float
    speaker: str
    text: str


def _get(d, *keys, default=None):
    if not isinstance(d, dict):
        return default
    for k in keys:
        if k in d and d[k] is not None:
            return d[k]
    return default


def _unwrap(result):
    """Accept the full API response {success, result} OR the inner result."""
    if isinstance(result, dict) and isinstance(result.get("result"), dict):
        return result["result"]
    return result


def extract_segments(result) -> list[Segment]:
    raw = _get(result, "transcript", "segments", "aligned", default=[])
    segments = []
    for i, item in enumerate(raw):
        start = _get(item, "start", "start_time", "start_s")
        end = _get(item, "end", "end_time", "end_s")
        text = _get(item, "text", "content", "transcript", default="")
        speaker = _get(item, "speaker", "speaker_id", "speaker_label", default="unknown")
        if start is None or end is None:
            raise NotesError(
                f"transcript[{i}] has no recognizable time field — "
                "paste your /api/analyze response so we can fix the adapter."
            )
        segments.append(Segment(float(start), float(end), str(speaker), str(text)))
    if not segments:
        raise NotesError("No transcript segments found in the result.")
    return segments


def extract_speakers(result) -> list[str]:
    raw = _get(result, "speakers", "detected_speakers", default=[])
    names = []
    for s in raw:
        if isinstance(s, dict):
            s = _get(s, "id", "name", "speaker")
        if s:
            names.append(str(s))
    return names


def extract_duration(result, segments) -> float:
    audio = _get(result, "audio", default={})
    d = _get(audio, "duration", "duration_s", "length") if isinstance(audio, dict) else None
    return float(d) if d else max(s.end for s in segments)


# ---------------------------------------------------------------------------
# Prompt — notes
# ---------------------------------------------------------------------------

NOTES_PROMPT = """Below is a timestamped, speaker-attributed transcript of an audio recording,
produced by automatic speech recognition and speaker diarization.

Generate structured notes from it as JSON. Follow these rules:

1. Use only what the transcript says. Do not invent facts.
2. Every timestamp you output MUST be copied from the transcript:
   - topic "start" = exact start time of the segment where the topic begins
   - topic "end"   = exact end time of the segment where it finishes
   - concept/action timestamps = exact start time of a relevant segment
3. The transcript may contain mis-heard words from speech recognition.
   Silently correct obvious errors in your own output text.
4. "mode" must be one of: lecture, meeting, interview, conversation, podcast.
5. "tldr": 2-4 sentences summarizing the whole recording.
6. "topics": main things discussed, in chronological order, with short
   "key_points" bullets. Most recordings have 2-6 topics.
7. "concepts": important terms, names or ideas mentioned. Each needs a
   1-2 sentence "definition" and a clean "search_query" someone could paste
   into a search engine (corrected spelling, no speaker names).
8. "speaker_contributions": per speaker (use their EXACT labels from the
   transcript), 1-4 bullets of what they contributed. Skip speakers who
   only said greetings or fillers.
9. "action_items": tasks, plans or decisions that came up. "owner" is the
   responsible speaker's label or null. Empty list if none.
10. "diagram": an overview Mermaid "graph TD" flowchart (max 12 nodes)
    showing the flow of the whole discussion. Short node labels. Empty
    string if it does not suit the content.
11. topic "diagrams": for topics whose content has visual structure, include
    1-2 Mermaid diagrams INSIDE the topic. Vary diagram types across topics:
    "graph TD"/"graph LR" flowcharts, "sequenceDiagram", "stateDiagram-v2",
    "mindmap". Not every topic needs one. Each diagram needs a short
    "title" and "mermaid" code (max 15 nodes).
12. Respect the caps: max 8 topics, 12 concepts, 6 action items,
    5 speaker contributions, 2 diagrams per topic.
13. If the transcript is trivial, return empty lists and a short tldr.

TRANSCRIPT:
"""


def build_prompt(segments, speakers, duration) -> str:
    lines = [f"Audio duration: {duration:.1f} seconds."]
    if speakers:
        lines.append("Detected speakers: " + ", ".join(speakers))
    lines.append("")
    for s in segments:
        lines.append(f"[{s.start:.1f} - {s.end:.1f}] {s.speaker}: {s.text}")
    return NOTES_PROMPT + "\n".join(lines)


# ---------------------------------------------------------------------------
# Prompt — deep dive
# ---------------------------------------------------------------------------

DEEP_DIVE_PROMPT = """Below is a timestamped, speaker-attributed excerpt of an audio recording,
together with the topic it belongs to.

Create an in-depth DEEP DIVE explainer of this topic as JSON. Follow these rules:

1. Start grounded: the "overview" must reflect what the speakers actually
   said in the excerpt.
2. Then go beyond the recording: extend the explanation with accurate
   general knowledge about the topic, as an expert teacher would. The deep
   dive should be substantially more detailed than the excerpt itself.
3. "sections": 3-5 sections, each with a short "heading" and a focused
   "body" paragraph (4-8 sentences). Build from fundamentals toward depth.
4. "diagrams": 2-3 Mermaid diagrams explaining the topic. Vary types:
   "graph TD"/"graph LR", "sequenceDiagram", "stateDiagram-v2", "mindmap".
   Each needs a short "title" and "mermaid" code (max 15 nodes).
5. "connections_to_lecture": 2-4 specific things the speakers said that
   this deep dive expands on. "text" paraphrases or quotes them;
   "timestamp" MUST be copied exactly from the excerpt.
6. "references": 3-5 real, well-known resources (papers, books, official
   documentation, classic articles). Do NOT invent obscure resources or
   fake URLs. Each needs "name", a one-sentence "why", and a clean
   "search_query".
7. "further_questions": 3-5 questions a curious listener would ask next.
8. The transcript may contain mis-heard words from speech recognition.
   Silently correct obvious errors in your own output text.
9. Respect the caps: max 5 sections, 3 diagrams, 4 connections,
   5 references, 5 further questions.

TOPIC:
{topic_block}

TRANSCRIPT EXCERPT:
{excerpt}
"""


def build_deep_dive_prompt(topic: dict, window_segments) -> str:
    topic_block_lines = [
        f"name: {topic.get('name', '')}",
        f"window: {float(topic.get('start', 0.0)):.1f} - "
        f"{float(topic.get('end', 0.0)):.1f} seconds",
        f"summary: {topic.get('summary', '')}",
    ]

    for point in topic.get("key_points") or []:
        topic_block_lines.append(f"key point: {point}")

    excerpt_lines = [
        f"[{s.start:.1f} - {s.end:.1f}] {s.speaker}: {s.text}"
        for s in window_segments
    ]

    return (
        DEEP_DIVE_PROMPT
        .replace("{topic_block}", "\n".join(topic_block_lines))
        .replace("{excerpt}", "\n".join(excerpt_lines))
    )


# ---------------------------------------------------------------------------
# LLM calls — Gemini first, Groq as fallback
# ---------------------------------------------------------------------------

def _call_gemini(prompt: str, schema=Notes):
    from google import genai
    from google.genai import types

    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise NotesError("GEMINI_API_KEY is not set (add it to .env).")

    # .env NOTES_MODEL overrides this default
    model = os.environ.get("NOTES_MODEL", "gemini-3.5-flash")
    client = genai.Client(api_key=api_key)
    config = types.GenerateContentConfig(
        temperature=0.3,
        response_mime_type="application/json",
        response_schema=schema,
    )

    last_error = None
    for attempt in range(3):  # free-tier blips -> simple backoff
        try:
            # Chat-based pattern (recommended by the SDK; silences the
            # AFC warning that Models.generate_content triggers)
            chat = client.chats.create(model=model, config=config)
            response = chat.send_message(prompt)

            if response.parsed is not None:
                return response.parsed
            return schema.model_validate_json(response.text)
        except Exception as error:
            last_error = error

            # Daily quota exhaustion won't recover in seconds — fail fast
            if "429" in str(error) or "RESOURCE_EXHAUSTED" in str(error):
                raise NotesQuotaError(
                    "Gemini's daily free-tier quota is exhausted for this "
                    "model. It resets at midnight US Pacific — or switch "
                    "NOTES_MODEL in .env to another model for a fresh quota."
                )

            time.sleep(2 * (attempt + 1))
    raise NotesError(f"Gemini notes request failed after retries: {last_error}")


GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
# Tried in order. Groq retires models every few months, so there are two;
# a "model not found" error moves on to the next one automatically.
GROQ_DEFAULT_MODELS = ("openai/gpt-oss-120b", "openai/gpt-oss-20b")


class _GroqModelNotFound(Exception):
    """This model ID is retired or not available to this account."""


def _strip_json_fences(text: str) -> str:
    """Remove ```json ... ``` wrappers if the model added them."""
    text = (text or "").strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[1] if "\n" in text else ""
        if text.rstrip().endswith("```"):
            text = text.rstrip()[:-3]
    return text.strip()


def _groq_request(model: str, api_key: str, prompt: str, schema):
    """One model, up to 3 attempts. Raises NotesError / _GroqModelNotFound."""
    system = (
        "You are a precise note-taking assistant. Reply with ONE valid JSON "
        "object and nothing else — no markdown, no code fences. The JSON must "
        "conform to this JSON Schema (use [] for empty lists, \"\" for empty "
        "strings, null only where the schema allows it):\n"
        + json.dumps(schema.model_json_schema())
    )
    body = json.dumps({
        "model": model,
        "temperature": 0.3,
        "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": prompt},
        ],
    }).encode("utf-8")

    last_error = None
    for attempt in range(3):
        request = urllib.request.Request(
            GROQ_URL,
            data=body,
            method="POST",
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
                # Groq sits behind Cloudflare, which rejects the default
                # Python-urllib user agent.
                "User-Agent": "voice-id-notes/1.0",
            },
        )
        try:
            with urllib.request.urlopen(request, timeout=90) as response:
                payload = json.loads(response.read().decode("utf-8"))
            text = payload["choices"][0]["message"]["content"]
            return schema.model_validate_json(_strip_json_fences(text))

        except urllib.error.HTTPError as error:
            detail = error.read().decode("utf-8", errors="replace")[:300]
            last_error = f"HTTP {error.code}: {detail}"
            if error.code == 404 or "model_not_found" in detail:
                raise _GroqModelNotFound(last_error)
            if error.code in (401, 403):
                raise NotesError(f"Groq rejected the API key ({last_error})")
            if error.code == 413:
                raise NotesError(
                    "Transcript is too large for Groq's per-request token "
                    f"limit on {model} ({last_error})"
                )
            if error.code == 429:
                # Per-minute limits recover quickly; daily ones don't.
                if "per day" in detail.lower() or "TPD" in detail:
                    raise NotesQuotaError(f"Groq daily quota exhausted ({last_error})")
                time.sleep(5 * (attempt + 1))
                continue
            time.sleep(2 * (attempt + 1))

        except Exception as error:  # network blips, bad JSON, schema mismatch
            last_error = error
            time.sleep(2 * (attempt + 1))

    raise NotesError(f"Groq ({model}) failed after retries: {last_error}")


def _call_groq(prompt: str, schema=Notes):
    """Fallback: Groq's OpenAI-compatible chat API in JSON mode.

    Groq's JSON mode doesn't enforce a schema, so the schema is spelled out
    in the system message and the reply is validated with pydantic.
    Stdlib only — no extra dependency.
    """
    api_key = os.environ.get("GROQ_API_KEY")
    if not api_key:
        raise NotesError("GROQ_API_KEY is not set (add it to .env).")

    # .env GROQ_NOTES_MODEL overrides the defaults
    override = os.environ.get("GROQ_NOTES_MODEL", "").strip()
    models = (override,) if override else GROQ_DEFAULT_MODELS

    missing = []
    for model in models:
        try:
            result = _groq_request(model, api_key, prompt, schema)
            log.info("Notes generated by Groq (%s).", model)
            return result
        except _GroqModelNotFound as error:
            log.warning("Groq model %s unavailable (%s).", model, error)
            missing.append(model)

    raise NotesError(
        "No Groq model available: " + ", ".join(missing)
        + ". Set GROQ_NOTES_MODEL in .env to a current model ID."
    )


def _call_llm(prompt: str, schema=Notes):
    """Try Gemini; on any failure fall back to Groq if GROQ_API_KEY is set."""
    gemini_error: NotesError | None = None
    try:
        return _call_gemini(prompt, schema=schema)
    except NotesError as error:
        gemini_error = error

    if not os.environ.get("GROQ_API_KEY"):
        raise gemini_error  # no fallback configured — original behaviour

    log.warning("Gemini failed (%s) — falling back to Groq.", gemini_error)
    try:
        return _call_groq(prompt, schema=schema)
    except NotesError as groq_error:
        message = (
            f"Gemini failed: {gemini_error} | "
            f"Groq fallback also failed: {groq_error}"
        )
        if isinstance(gemini_error, NotesQuotaError):
            raise NotesQuotaError(message)
        raise NotesError(message)


# ---------------------------------------------------------------------------
# Plain-text LLM calls — used by the recording assistant (no JSON schema)
# ---------------------------------------------------------------------------

def _call_gemini_text(system: str, prompt: str) -> str:
    """Gemini chat returning plain text (assistant answers)."""
    from google import genai
    from google.genai import types

    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise NotesError("GEMINI_API_KEY is not set (add it to .env).")

    model = os.environ.get("NOTES_MODEL", "gemini-3.5-flash")
    client = genai.Client(api_key=api_key)
    config = types.GenerateContentConfig(
        temperature=0.2,
        system_instruction=system,
    )

    last_error = None
    for attempt in range(3):
        try:
            chat = client.chats.create(model=model, config=config)
            response = chat.send_message(prompt)
            text = (response.text or "").strip()
            if not text:
                raise NotesError("Gemini returned an empty answer.")
            return text
        except Exception as error:
            last_error = error
            if "429" in str(error) or "RESOURCE_EXHAUSTED" in str(error):
                raise NotesQuotaError(
                    "Gemini's free-tier quota is exhausted for this model."
                )
            time.sleep(2 * (attempt + 1))

    raise NotesError(f"Gemini answer request failed after retries: {last_error}")


def _groq_text_request(model: str, api_key: str, system: str, prompt: str) -> str:
    body = json.dumps({
        "model": model,
        "temperature": 0.2,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": prompt},
        ],
    }).encode("utf-8")

    request = urllib.request.Request(
        GROQ_URL,
        data=body,
        method="POST",
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "User-Agent": "voice-id-assistant/1.0",
        },
    )

    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            payload = json.loads(response.read().decode("utf-8"))
        text = payload["choices"][0]["message"]["content"].strip()
        if not text:
            raise NotesError("Groq returned an empty answer.")
        return text
    except urllib.error.HTTPError as error:
        detail = error.read().decode("utf-8", errors="replace")[:300]
        if error.code == 404 or "model_not_found" in detail:
            raise _GroqModelNotFound(f"HTTP {error.code}: {detail}")
        if error.code in (401, 403):
            raise NotesError(f"Groq rejected the API key (HTTP {error.code}).")
        if error.code == 429:
            raise NotesQuotaError(f"Groq rate limit reached ({detail}).")
        raise NotesError(f"Groq HTTP {error.code}: {detail}")


def _call_groq_text(system: str, prompt: str) -> str:
    """Groq fallback returning plain text (assistant answers)."""
    api_key = os.environ.get("GROQ_API_KEY")
    if not api_key:
        raise NotesError("GROQ_API_KEY is not set (add it to .env).")

    override = os.environ.get("GROQ_NOTES_MODEL", "").strip()
    models = (override,) if override else GROQ_DEFAULT_MODELS

    missing = []
    for model in models:
        try:
            return _groq_text_request(model, api_key, system, prompt)
        except _GroqModelNotFound as error:
            missing.append(model)
            log.warning("Groq model %s unavailable (%s).", model, error)

    raise NotesError("No Groq model available: " + ", ".join(missing))


def call_llm_text(system: str, prompt: str) -> str:
    """Gemini first, Groq fallback. Plain text, no JSON schema."""
    gemini_error: NotesError | None = None
    try:
        return _call_gemini_text(system, prompt)
    except NotesError as error:
        gemini_error = error

    if not os.environ.get("GROQ_API_KEY"):
        raise gemini_error

    log.warning("Gemini answer failed (%s) — falling back to Groq.", gemini_error)
    try:
        return _call_groq_text(system, prompt)
    except NotesError as groq_error:
        if isinstance(gemini_error, NotesQuotaError):
            raise NotesQuotaError(
                f"Gemini failed: {gemini_error} | Groq failed: {groq_error}"
            )
        raise NotesError(
            f"Gemini failed: {gemini_error} | Groq failed: {groq_error}"
        )


# ---------------------------------------------------------------------------
# Validation — trust nothing the model said until it matches the real transcript
# ---------------------------------------------------------------------------

ALLOWED_MODES = {"lecture", "meeting", "interview", "conversation", "podcast"}
MERMAID_STARTS = ("graph", "flowchart", "sequencediagram", "classdiagram",
                  "statediagram", "mindmap", "timeline", "gantt", "pie", "erdiagram")

TOPIC_CAP, CONCEPT_CAP, ACTION_CAP, CONTRIBUTION_CAP = 8, 12, 6, 5
TOPIC_DIAGRAM_CAP, DEEP_DIVE_DIAGRAM_CAP = 2, 3
SNAP_TOLERANCE = 5.0  # seconds — how far a hallucinated timestamp may drift
DEEP_DIVE_SNAP_TOLERANCE = 8.0


def _snap(timestamp, starts, tolerance=SNAP_TOLERANCE):
    """Nearest REAL segment start within tolerance, else None."""
    if timestamp is None:
        return None
    best = min(starts, key=lambda s: abs(s - float(timestamp)))
    return float(best) if abs(best - float(timestamp)) <= tolerance else None


def _clean_mermaid(value: str) -> str:
    """Validated mermaid code, or empty string."""
    diagram = (value or "").strip()
    if not diagram.lower().startswith(MERMAID_STARTS) or len(diagram) > 4000:
        return ""
    return diagram


def _clean_diagrams(diagrams, cap) -> list[dict]:
    """Validate a list of Diagram models; silently drop broken ones."""
    cleaned = []
    for diagram in diagrams[:cap]:
        mermaid = _clean_mermaid(diagram.mermaid)
        if not mermaid:
            continue
        cleaned.append({
            "title": (diagram.title or "").strip(),
            "mermaid": mermaid,
        })
    return cleaned


def _clean_notes(notes: Notes, segments, speakers, duration) -> dict:
    starts = [s.start for s in segments]
    ends_by_start = {s.start: s.end for s in segments}
    speaker_lookup = {name.lower(): name for name in speakers}

    # topics — start must snap to a real segment, else the topic is dropped
    topics = []
    for topic in notes.topics[:TOPIC_CAP]:
        start = _snap(topic.start, starts)
        if start is None:
            continue
        end = min(max(topic.end, start), duration)
        end = max(end, ends_by_start.get(start, start))  # at least cover its opening segment
        topics.append({
            "name": topic.name.strip(),
            "summary": topic.summary.strip(),
            "start": start,
            "end": end,
            "key_points": [p.strip() for p in topic.key_points if p.strip()],
            "diagrams": _clean_diagrams(topic.diagrams, TOPIC_DIAGRAM_CAP),
        })

    # concepts — timestamps snapped, deduped, sorted
    concepts = []
    for concept in notes.concepts[:CONCEPT_CAP]:
        term = concept.term.strip()
        if not term:
            continue
        stamps = []
        for ts in concept.timestamps[:5]:
            snapped = _snap(ts, starts)
            if snapped is not None and snapped not in stamps:
                stamps.append(snapped)
        stamps.sort()
        concepts.append({
            "term": term,
            "definition": concept.definition.strip(),
            "timestamps": stamps,
            "search_query": concept.search_query.strip(),
        })

    # speaker contributions — unknown/hallucinated speakers dropped
    contributions = []
    for contribution in notes.speaker_contributions[:CONTRIBUTION_CAP]:
        speaker = speaker_lookup.get(contribution.speaker.lower().strip())
        points = [p.strip() for p in contribution.points if p.strip()]
        if speaker and points:
            contributions.append({"speaker": speaker, "points": points})

    # action items
    action_items = []
    for item in notes.action_items[:ACTION_CAP]:
        task = item.task.strip()
        if not task:
            continue
        action_items.append({
            "task": task,
            "owner": (item.owner or "").strip() or None,
            "timestamp": _snap(item.timestamp, starts),
        })

    # scalars
    mode = notes.mode.lower().strip()
    if mode not in ALLOWED_MODES:
        mode = "conversation"

    diagram = _clean_mermaid(notes.diagram)

    title = notes.title.strip() or "Session notes"
    tldr = notes.tldr.strip()

    if not (topics or concepts or tldr):
        raise NotesContentError("Not enough meaningful content in the transcript for notes.")

    return {
        "notes_version": 1,
        "title": title,
        "tldr": tldr,
        "mode": mode,
        "topics": topics,
        "concepts": concepts,
        "speaker_contributions": contributions,
        "action_items": action_items,
        "diagram": diagram,
    }


def _clean_deep_dive(dive: DeepDive, window_segments, topic: dict) -> dict:
    starts = [s.start for s in window_segments]

    overview = dive.overview.strip()

    sections = []
    for section in dive.sections[:5]:
        heading = section.heading.strip()
        body = section.body.strip()
        if heading and body:
            sections.append({"heading": heading, "body": body})

    diagrams = _clean_diagrams(dive.diagrams, DEEP_DIVE_DIAGRAM_CAP)

    connections = []
    for connection in dive.connections_to_lecture[:4]:
        text = connection.text.strip()
        if not text:
            continue
        connections.append({
            "text": text,
            "timestamp": _snap(
                connection.timestamp,
                starts,
                tolerance=DEEP_DIVE_SNAP_TOLERANCE,
            ),
        })

    references = []
    for reference in dive.references[:5]:
        name = reference.name.strip()
        if not name:
            continue
        references.append({
            "name": name,
            "why": reference.why.strip(),
            "search_query": reference.search_query.strip(),
        })

    further_questions = [
        question.strip()
        for question in dive.further_questions[:5]
        if question.strip()
    ]

    title = dive.title.strip() or f"{topic.get('name', 'Topic')} — Deep Dive"

    if not (overview or sections):
        raise NotesContentError("Deep dive generation returned no usable content.")

    return {
        "deep_dive_version": 1,
        "topic": {
            "name": topic.get("name", ""),
            "start": float(topic.get("start", 0.0)),
            "end": float(topic.get("end", 0.0)),
        },
        "title": title,
        "overview": overview,
        "sections": sections,
        "diagrams": diagrams,
        "connections_to_lecture": connections,
        "references": references,
        "further_questions": further_questions,
    }


# ---------------------------------------------------------------------------
# Entry points
# ---------------------------------------------------------------------------

def generate_notes(result) -> dict:
    """Pipeline result -> validated notes dict."""
    try:
        from dotenv import load_dotenv
        load_dotenv()
    except ImportError:
        pass

    result = _unwrap(result)
    segments = extract_segments(result)
    speakers = extract_speakers(result)
    duration = extract_duration(result, segments)

    if sum(len(s.text.split()) for s in segments) < 20:
        raise NotesContentError("Transcript is too short to generate notes from.")

    prompt = build_prompt(segments, speakers, duration)
    raw_notes = _call_llm(prompt, schema=Notes)
    return _clean_notes(raw_notes, segments, speakers, duration)


def generate_deep_dive(result, topic: dict) -> dict:
    """Pipeline result + a notes topic -> validated deep dive dict."""
    try:
        from dotenv import load_dotenv
        load_dotenv()
    except ImportError:
        pass

    result = _unwrap(result)
    segments = extract_segments(result)

    start = float(topic.get("start", 0.0))
    end = float(topic.get("end", start))
    pad = 5.0  # include segments hugging the topic boundary

    window = [
        segment
        for segment in segments
        if segment.end >= start - pad and segment.start <= end + pad
    ]

    if not window:
        raise NotesContentError("No transcript content found for this topic.")

    if sum(len(s.text.split()) for s in window) < 15:
        raise NotesContentError(
            "Too little transcript content for a deep dive on this topic."
        )

    prompt = build_deep_dive_prompt(topic, window)
    raw_dive = _call_llm(prompt, schema=DeepDive)
    return _clean_deep_dive(raw_dive, window, topic)


if __name__ == "__main__":
    import json
    import sys

    if len(sys.argv) != 2:
        raise SystemExit("Usage: uv run python -m voice_id.notes <result.json>")
    with open(sys.argv[1], encoding="utf-8") as handle:
        payload = json.load(handle)
    print(json.dumps(generate_notes(payload), indent=2, ensure_ascii=False))
