"""Recording-grounded voice assistant.

Answers questions about an analyzed recording by retrieving only the most
relevant transcript segments, then asking a local Ollama model (with Gemini /
Groq as fallbacks). Speech-to-text uses faster-whisper; text-to-speech is
delegated to an optional local Kokoro/Chatterbox microservice.

Pure module: no Flask, no web imports.
"""

from __future__ import annotations

import json
import math
import os
import re
import threading

import httpx

from voice_id import notes

# ---------------------------------------------------------------------------
# Configuration defaults (overridable via environment)
# ---------------------------------------------------------------------------

DEFAULT_OLLAMA_URL = "http://localhost:11434"
DEFAULT_OLLAMA_MODEL = "qwen3:4b-instruct"
DEFAULT_TTS_URL = "http://127.0.0.1:5056"

DEFAULT_MAX_SEGMENTS = 8
DEFAULT_MAX_WORDS = 1200
DEFAULT_MAX_ANSWER_TOKENS = 320
DEFAULT_NUM_CTX = 8192

DEFAULT_GROUNDING_COVERAGE = 0.6
DEFAULT_CONTEXT_WORDS = 4500
DEFAULT_DEEP_DIVE_WORDS = 900
DEFAULT_FULL_TRANSCRIPT_WORDS = 2500

GROUNDED_SYSTEM_PROMPT = """You are a helpful voice assistant embedded in a recording-analysis app.
The user is looking at a specific recording and can hear you speak.

You receive a lecture outline, the current topic, a deep dive document for the current topic, transcript excerpts, and sometimes the full transcript.

Rules:
- Prefer the recording and the deep dive when they answer the question.
- If they do not fully answer the specific question, supplement with accurate general knowledge as a concise expert teacher.
- Do not mention whether the recording covers the question. The app displays a separate notice, so never say "the recording only mentions this" or "this is not in the recording" in your spoken answer.
- If the user asks whether something is in the recording, answer that directly first.
- Cite timestamps inline like [01:23] only from the provided context. Never invent timestamps.
- Always answer the question. Do not stop after saying the recording does not cover it when the user asked for an explanation.
- Keep answers conversational and concise: 2-4 sentences unless the user asks for detail.
- Do not mention excerpts, retrieval, or being an AI unless the user asks.
- Correct obvious speech-recognition errors silently.
- Never claim the recording says something it does not."""

GENERAL_SYSTEM_PROMPT = """You are a helpful voice assistant embedded in a recording-analysis app.
The keyword retrieval did not find a direct match for this question. You may receive the lecture outline, the current topic, a deep dive document, and possibly the full transcript.

Rules:
- Check the lecture outline, deep dive, and full transcript first. If they answer the question, answer from that material and cite timestamps only when they are present.
- If the material does not answer it, answer directly from your general knowledge as a concise expert teacher. Do NOT mention the recording's coverage in your answer.
- If the question is completely unrelated to the recording and deep dive, ignore that context and answer normally as a general assistant.
- Give 2-4 sentences with a clear definition and a concrete example when useful.
- If the user asks whether something is in the recording, answer that explicitly first.
- Never refuse.
- Do not invent timestamps or claim the recording says something it does not.
- Do not mention excerpts, retrieval, or being an AI unless the user asks.

Example:
User: Tell me about reinforcement learning, whether or not it is in the recording.
Assistant: Reinforcement learning is a machine-learning approach where an agent learns by interacting with an environment and maximizing reward. Unlike supervised learning, it learns from feedback rather than labeled examples."""

STRICT_SYSTEM_PROMPT = """You are a helpful voice assistant embedded in a recording-analysis app.
The user is looking at a specific recording and can hear you speak.

Rules:
- Answer ONLY from the transcript excerpts provided below.
- The excerpts come from the recording the user is currently viewing.
- If the excerpts do not contain the answer, say you could not find it in the recording.
- Cite timestamps inline like [01:23], using the excerpt start times.
- Keep answers conversational and concise: 2-4 sentences unless the user asks for detail.
- Do not mention excerpts, retrieval, or being an AI unless the user asks.
- Correct obvious speech-recognition errors silently.
- Never invent facts, names, or timestamps that are not in the excerpts."""

SYSTEM_PROMPT = GROUNDED_SYSTEM_PROMPT

UNGROUNDED_NOTICE = "Answer includes general knowledge beyond the recording transcript."


class AssistantError(Exception):
    """The assistant could not produce an answer."""


class TTSUnavailable(AssistantError):
    """The local text-to-speech service is not reachable."""


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------

_WORD = re.compile(r"[a-z0-9']+")

STOPWORDS = {
    "a", "about", "above", "after", "again", "against", "all", "am", "an",
    "and", "any", "are", "as", "at", "be", "because", "been", "before",
    "being", "below", "between", "both", "but", "by", "can", "could", "did",
    "do", "does", "doing", "down", "during", "each", "few", "for", "from",
    "further", "had", "has", "have", "having", "he", "her", "here", "hers",
    "herself", "him", "himself", "his", "how", "i", "if", "in", "into", "is",
    "it", "its", "itself", "just", "me", "more", "most", "my", "myself",
    "no", "nor", "not", "now", "of", "off", "on", "once", "only", "or",
    "other", "our", "ours", "ourselves", "out", "over", "own", "same", "she",
    "should", "so", "some", "such", "than", "that", "the", "their", "theirs",
    "them", "themselves", "then", "there", "these", "they", "this", "those",
    "through", "to", "too", "under", "until", "up", "very", "was", "we",
    "were", "what", "when", "where", "which", "while", "who", "whom", "why",
    "will", "with", "would", "you", "your", "yours", "yourself", "yourselves",
    "tell", "said", "say", "says", "mention", "mentioned", "explain",
}

META_QUERY_WORDS = {
    "transcript", "transcription", "recording", "lecture", "audio",
    "mention", "mentioned", "mentions", "discuss", "discussed", "discusses",
    "cover", "covers", "covered", "talk", "talked", "talks", "say", "said",
    "says", "speak", "spoke", "speaker", "speakers", "tell", "explain",
    "explained", "explains", "whether", "not", "or", "aside",
}


def _load_env() -> None:
    try:
        from dotenv import load_dotenv
        load_dotenv()
    except ImportError:
        pass


def _env(name: str, default: str) -> str:
    value = os.environ.get(name)
    return value.strip() if isinstance(value, str) and value.strip() else default


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, default))
    except (TypeError, ValueError):
        return default


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, default))
    except (TypeError, ValueError):
        return default


def _general_knowledge_enabled() -> bool:
    value = _env("ASSISTANT_GENERAL_KNOWLEDGE", "1").lower()
    return value not in ("0", "false", "no", "off")


def _system_prompt(grounded: bool = True) -> str:
    if not _general_knowledge_enabled():
        return STRICT_SYSTEM_PROMPT
    return GROUNDED_SYSTEM_PROMPT if grounded else GENERAL_SYSTEM_PROMPT


def _tokens(text: str) -> list[str]:
    return [
        word
        for word in _WORD.findall((text or "").lower())
        if len(word) > 1 and word not in STOPWORDS
    ]


def _query_tokens(text: str) -> list[str]:
    return [
        word
        for word in _tokens(text)
        if word not in META_QUERY_WORDS
    ]


def _timestamp(seconds) -> str:
    try:
        total = int(round(float(seconds)))
    except (TypeError, ValueError):
        total = 0
    minutes, secs = divmod(max(total, 0), 60)
    return f"{minutes:02d}:{secs:02d}"


def _segment_dict(segment: notes.Segment) -> dict:
    return {
        "start": round(float(segment.start), 2),
        "end": round(float(segment.end), 2),
        "speaker": segment.speaker,
        "text": segment.text,
    }


# ---------------------------------------------------------------------------
# Retrieval — send only the relevant slice of the transcript
# ---------------------------------------------------------------------------

def retrieve_segments(
    segments: list[notes.Segment],
    question: str,
    topic: dict | None = None,
    max_segments: int | None = None,
    max_words: int | None = None,
) -> list[dict]:
    """Return only the transcript slice relevant to the question."""
    return _retrieve_segments(
        segments,
        question,
        topic=topic,
        max_segments=max_segments,
        max_words=max_words,
    )[0]


def _retrieve_segments(
    segments: list[notes.Segment],
    question: str,
    topic: dict | None = None,
    max_segments: int | None = None,
    max_words: int | None = None,
) -> tuple[list[dict], bool]:
    """BM25-style lexical retrieval with topic-window boosting.

    Returns a chronological list of segment dicts and whether the question is
    meaningfully covered by the transcript. Coverage is IDF-weighted so a
    generic shared word (for example "learning") does not ground a specific
    question such as "reinforcement learning".
    """

    if not segments:
        return [], False

    max_segments = max_segments or _env_int(
        "ASSISTANT_MAX_SEGMENTS", DEFAULT_MAX_SEGMENTS
    )
    max_words = max_words or _env_int(
        "ASSISTANT_MAX_WORDS", DEFAULT_MAX_WORDS
    )

    query = _query_tokens(question)
    documents = [_tokens(segment.text) for segment in segments]

    count = len(segments)
    average_length = (sum(len(doc) for doc in documents) / count) or 1.0

    document_frequency: dict[str, int] = {}
    for doc in documents:
        for term in set(doc):
            document_frequency[term] = document_frequency.get(term, 0) + 1

    query_terms = list(dict.fromkeys(query))

    total_idf = 0.0
    matched_idf = 0.0

    for term in query_terms:
        df = document_frequency.get(term, 0)
        idf = math.log(1 + (count - df + 0.5) / (df + 0.5))
        total_idf += idf
        if df:
            matched_idf += idf

    coverage = matched_idf / total_idf if total_idf else 0.0
    grounded = bool(query_terms) and coverage >= _env_float(
        "ASSISTANT_GROUNDING_COVERAGE", DEFAULT_GROUNDING_COVERAGE
    )

    topic_start = topic_end = None
    if isinstance(topic, dict):
        try:
            topic_start = float(topic.get("start"))
            topic_end = float(topic.get("end"))
        except (TypeError, ValueError):
            topic_start = topic_end = None

    scored: list[tuple[float, int]] = []

    for index, (segment, doc) in enumerate(zip(segments, documents)):
        length = len(doc) or 1
        score = 0.0

        for term in query_terms:
            frequency = doc.count(term)
            if not frequency:
                continue
            df = document_frequency.get(term, 0)
            idf = math.log(1 + (count - df + 0.5) / (df + 0.5))
            score += idf * (
                (frequency * 2.2)
                / (frequency + 1.2 * (0.25 + 0.75 * length / average_length))
            )

        if query_terms and all(term in doc for term in query_terms):
            score += 1.5

        if (
            topic_start is not None
            and topic_end is not None
            and segment.end >= topic_start - 5
            and segment.start <= topic_end + 5
        ):
            score += 1.0

        if score > 0:
            scored.append((score, index))

    if not scored:
        if topic_start is not None and topic_end is not None:
            window = [
                index
                for index, segment in enumerate(segments)
                if segment.end >= topic_start - 5
                and segment.start <= topic_end + 5
            ]
            if window:
                return _budget(window, segments, max_segments, max_words), False

        return [], False

    scored.sort(key=lambda item: item[0], reverse=True)

    selected: list[int] = []
    for _, index in scored:
        if len(selected) >= max_segments:
            break
        selected.append(index)

    # Include neighbours for continuity.
    for index in list(selected):
        for neighbour in (index - 1, index + 1):
            if (
                0 <= neighbour < count
                and neighbour not in selected
                and len(selected) < max_segments + 2
            ):
                selected.append(neighbour)

    return (
        _budget(sorted(set(selected)), segments, max_segments + 2, max_words),
        grounded,
    )


def _budget(
    indices: list[int],
    segments: list[notes.Segment],
    max_segments: int,
    max_words: int,
) -> list[dict]:
    chosen: list[int] = []
    words = 0

    for index in indices:
        if len(chosen) >= max_segments:
            break
        size = len(segments[index].text.split())
        if chosen and words + size > max_words:
            break
        chosen.append(index)
        words += size

    return [_segment_dict(segments[index]) for index in chosen]


# ---------------------------------------------------------------------------
# Prompting
# ---------------------------------------------------------------------------

def build_lecture_outline(lecture: dict | None) -> str:
    """Build a compact outline from the generated notes for the whole lecture."""

    if not isinstance(lecture, dict):
        return ""

    lines: list[str] = []
    title = str(lecture.get("title") or "").strip()
    tldr = str(lecture.get("tldr") or "").strip()

    if title:
        lines.append(f"Lecture title: {title}")
    if tldr:
        lines.append(f"Lecture summary: {tldr}")

    topics = lecture.get("topics")
    topic_lines: list[str] = []

    if isinstance(topics, list):
        for topic in topics:
            if not isinstance(topic, dict):
                continue
            name = str(topic.get("name") or "").strip()
            if not name:
                continue
            start = _timestamp(topic.get("start", 0))
            end = _timestamp(topic.get("end", 0))
            line = f"- {name} ({start} - {end})"
            points = topic.get("key_points")
            if isinstance(points, list):
                clean = [
                    str(point).strip()
                    for point in points
                    if str(point).strip()
                ]
                if clean:
                    line += ": " + "; ".join(clean[:4])
            topic_lines.append(line)

    if topic_lines:
        lines.append("Lecture outline:")
        lines.extend(topic_lines)

    concepts = lecture.get("concepts")
    concept_names: list[str] = []
    if isinstance(concepts, list):
        for concept in concepts:
            if not isinstance(concept, dict):
                continue
            name = str(concept.get("name") or "").strip()
            if name:
                concept_names.append(name)

    if concept_names:
        lines.append("Key concepts: " + ", ".join(concept_names[:12]))

    return "\n".join(lines).strip()


def _word_count(text: str) -> int:
    return len((text or "").split())


def _truncate_words(text: str, max_words: int, marker: str) -> str:
    text = (text or "").strip()
    if not text or max_words <= 0:
        return ""
    words = text.split()
    if len(words) <= max_words:
        return text
    return " ".join(words[:max_words]).rstrip(" ,;:") + " " + marker


def build_deep_dive_context(
    deep_dive: dict | None,
    max_words: int | None = None,
) -> str:
    """Build a compact text context from the cached deep dive document."""

    if not isinstance(deep_dive, dict):
        return ""

    if max_words is None:
        max_words = _env_int(
            "ASSISTANT_DEEP_DIVE_WORDS",
            DEFAULT_DEEP_DIVE_WORDS,
        )

    if max_words <= 0:
        return ""

    lines: list[str] = []

    title = str(deep_dive.get("title") or "").strip()
    overview = str(deep_dive.get("overview") or "").strip()

    if title:
        lines.append(f"Title: {title}")
    if overview:
        lines.append(f"Overview: {overview}")

    sections = deep_dive.get("sections")
    if isinstance(sections, list):
        section_lines: list[str] = []
        for section in sections:
            if not isinstance(section, dict):
                continue
            heading = str(section.get("heading") or "").strip()
            body = str(section.get("body") or "").strip()
            if not heading or not body:
                continue
            section_lines.append(f"- {heading}: {body}")
        if section_lines:
            lines.append("Sections:")
            lines.extend(section_lines)

    connections = deep_dive.get("connections_to_lecture")
    if isinstance(connections, list):
        connection_lines: list[str] = []
        for connection in connections:
            if not isinstance(connection, dict):
                continue
            text = str(connection.get("text") or "").strip()
            if not text:
                continue
            timestamp = connection.get("timestamp")
            stamp = ""
            if timestamp not in (None, ""):
                try:
                    stamp = f" [{_timestamp(float(timestamp))}]"
                except (TypeError, ValueError):
                    stamp = ""
            connection_lines.append(f"- {text}{stamp}")
        if connection_lines:
            lines.append("Connections to the recording:")
            lines.extend(connection_lines)

    references = deep_dive.get("references")
    if isinstance(references, list):
        reference_lines: list[str] = []
        for reference in references:
            if not isinstance(reference, dict):
                continue
            name = str(reference.get("name") or "").strip()
            if not name:
                continue
            why = str(reference.get("why") or "").strip()
            reference_lines.append(f"- {name}" + (f": {why}" if why else ""))
        if reference_lines:
            lines.append("References:")
            lines.extend(reference_lines)

    further = deep_dive.get("further_questions")
    if isinstance(further, list):
        further_lines = [
            f"- {str(item).strip()}"
            for item in further
            if str(item).strip()
        ]
        if further_lines:
            lines.append("Further questions:")
            lines.extend(further_lines)

    return _truncate_words(
        "\n".join(lines),
        max_words,
        "[... deep dive truncated to fit context ...]",
    )


def build_full_transcript(
    segments: list[notes.Segment],
    max_words: int | None = None,
) -> str:
    """Return as much of the full transcript as fits the configured budget."""

    if max_words is None:
        max_words = _env_int(
            "ASSISTANT_FULL_TRANSCRIPT_WORDS",
            DEFAULT_FULL_TRANSCRIPT_WORDS,
        )

    if max_words <= 0:
        return ""

    lines: list[str] = []
    words = 0
    truncated = False

    for segment in segments:
        text = segment.text.strip()
        if not text:
            continue

        segment_words = text.split()
        size = len(segment_words)

        if words + size <= max_words:
            lines.append(
                f"[{_timestamp(segment.start)} - {_timestamp(segment.end)}] "
                f"{segment.speaker}: {text}"
            )
            words += size
            continue

        remaining = max_words - words
        if remaining > 0:
            lines.append(
                f"[{_timestamp(segment.start)} - {_timestamp(segment.end)}] "
                f"{segment.speaker}: "
                + " ".join(segment_words[:remaining])
            )
            words += remaining
        truncated = True
        break

    if truncated:
        lines.append("[... transcript truncated to fit context ...]")

    return "\n".join(lines)


def build_prompt(
    question: str,
    retrieved: list[dict],
    topic: dict | None = None,
    history: list[dict] | None = None,
    lecture_outline: str = "",
    full_transcript: str = "",
    deep_dive_context: str = "",
) -> str:
    lines: list[str] = []

    if isinstance(topic, dict) and topic.get("name"):
        start = _timestamp(topic.get("start", 0))
        end = _timestamp(topic.get("end", 0))
        lines.append(f"Current topic: {topic['name']} ({start} - {end})")
        if topic.get("summary"):
            lines.append(f"Topic summary: {topic['summary']}")
        lines.append("")

    if deep_dive_context:
        lines.append(
            "Deep dive for the current topic "
            "(generated from the recording plus general knowledge):"
        )
        lines.append(deep_dive_context)
        lines.append("")

    if lecture_outline:
        lines.append(lecture_outline)
        lines.append("")

    lines.append("Transcript excerpts from the recording:")

    if retrieved:
        for segment in retrieved:
            lines.append(
                f"[{_timestamp(segment['start'])} - "
                f"{_timestamp(segment['end'])}] "
                f"{segment['speaker']}: {segment['text']}"
            )
    else:
        lines.append("(no relevant excerpts were found)")

    lines.append("")

    if full_transcript:
        lines.append(
            "Full transcript (truncated to fit context; use when excerpts "
            "are insufficient):"
        )
        lines.append(full_transcript)
        lines.append("")

    if history:
        lines.append("Conversation so far:")
        for message in history[-6:]:
            role = "User" if message.get("role") == "user" else "Assistant"
            content = str(message.get("content", "")).strip()
            if content:
                lines.append(f"{role}: {content}")
        lines.append("")

    lines.append(f"Question: {question}")
    return "\n".join(lines)


def _build_context(
    segments: list[notes.Segment],
    retrieved: list[dict],
    question: str,
    history: list[dict] | None,
    lecture: dict | None,
    deep_dive: dict | None,
) -> tuple[str, str, str]:
    """Build outline, deep dive, and truncated transcript within one budget."""

    lecture_outline = build_lecture_outline(lecture)
    deep_dive_context = build_deep_dive_context(deep_dive)

    excerpt_words = sum(
        _word_count(str(segment.get("text") or ""))
        for segment in retrieved
    )
    history_words = sum(
        _word_count(str(message.get("content") or ""))
        for message in (history or [])[-6:]
    )

    available = _env_int(
        "ASSISTANT_CONTEXT_WORDS",
        DEFAULT_CONTEXT_WORDS,
    )
    available -= (
        _word_count(deep_dive_context)
        + _word_count(lecture_outline)
        + excerpt_words
        + history_words
        + _word_count(question)
        + 300
    )

    full_cap = _env_int(
        "ASSISTANT_FULL_TRANSCRIPT_WORDS",
        DEFAULT_FULL_TRANSCRIPT_WORDS,
    )
    full_transcript = build_full_transcript(
        segments,
        max_words=min(full_cap, max(0, available)),
    )

    return lecture_outline, deep_dive_context, full_transcript


# ---------------------------------------------------------------------------
# Model calls
# ---------------------------------------------------------------------------

def _call_ollama(system: str, prompt: str) -> str:
    base = _env("OLLAMA_BASE_URL", DEFAULT_OLLAMA_URL).rstrip("/")
    model = _env("OLLAMA_MODEL", DEFAULT_OLLAMA_MODEL)

    body = {
        "model": model,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": prompt},
        ],
        "stream": False,
        "keep_alive": -1,
        "options": {
            "temperature": 0.2,
            "num_predict": _env_int(
                "ASSISTANT_MAX_ANSWER_TOKENS", DEFAULT_MAX_ANSWER_TOKENS
            ),
            "num_ctx": _env_int("ASSISTANT_NUM_CTX", DEFAULT_NUM_CTX),
        },
    }

    try:
        with httpx.Client(timeout=httpx.Timeout(90.0, connect=2.0)) as client:
            response = client.post(f"{base}/api/chat", json=body)
            response.raise_for_status()
            payload = response.json()
    except Exception as error:
        raise AssistantError(f"Ollama is unavailable: {error}") from error

    text = ((payload.get("message") or {}).get("content") or "").strip()

    if not text:
        raise AssistantError("Ollama returned an empty answer.")

    return text


def answer_question(
    result,
    question: str,
    topic: dict | None = None,
    history: list[dict] | None = None,
    lecture: dict | None = None,
    deep_dive: dict | None = None,
) -> dict:
    """Answer a question grounded in the recording's transcript."""

    _load_env()

    question = (question or "").strip()

    if not question:
        raise AssistantError("Please ask a question.")

    try:
        segments = notes.extract_segments(result)
    except notes.NotesError as error:
        raise AssistantError(str(error)) from error

    retrieved, grounded = _retrieve_segments(
        segments, question, topic=topic
    )
    if _general_knowledge_enabled():
        lecture_outline, deep_dive_context, full_transcript = _build_context(
            segments,
            retrieved,
            question,
            history,
            lecture,
            deep_dive,
        )
    else:
        lecture_outline = deep_dive_context = full_transcript = ""

    prompt = build_prompt(
        question,
        retrieved,
        topic=topic,
        history=history,
        lecture_outline=lecture_outline,
        full_transcript=full_transcript,
        deep_dive_context=deep_dive_context,
    )
    system = _system_prompt(grounded)

    engine = "ollama"

    try:
        answer = _call_ollama(system, prompt)
    except AssistantError as local_error:
        try:
            answer = notes.call_llm_text(system, prompt)
            engine = "gemini/groq"
        except Exception as cloud_error:
            raise AssistantError(
                f"Both the local and cloud models failed. "
                f"Local: {local_error}. Cloud: {cloud_error}"
            ) from cloud_error

    citations = retrieved[:6] if grounded else []

    notice = None
    if (
        not grounded
        and _general_knowledge_enabled()
        and _query_tokens(question)
    ):
        notice = UNGROUNDED_NOTICE

    return {
        "answer": answer,
        "citations": citations,
        "engine": engine,
        "retrieved_segments": len(retrieved),
        "grounded": grounded,
        "notice": notice,
    }


# ---------------------------------------------------------------------------
# Streaming answers
# ---------------------------------------------------------------------------

_CITATION = re.compile(
    r"\[\s*\d{1,3}:\d{2}(?:\s*[-–—,]\s*\d{1,3}:\d{2})*\s*\]"
)
_INCOMPLETE_CITATION = re.compile(r"\[\s*\d{1,3}:\d{2}[^\]\n]*$")
_MARKDOWN = re.compile(r"[*_`#>~|\[\]]+")

_SPEECH_STRIP = str.maketrans("", "", "*_`#>~|[]")
_SPEECH_WORD = re.compile(r"\S+\s+")
_SENTENCE_END = re.compile(r"[.!?]+[\"')\]*_`#>~|\[\]]*\s")
_CLAUSE_BREAK = re.compile(r"[,;:—–-]\s")

_TRAILING = "\"'`*_#>~|)]}"
_ABBREVIATIONS = {
    "dr.", "mr.", "mrs.", "ms.", "prof.", "sr.", "jr.", "st.", "vs.",
    "etc.", "e.g.", "i.e.", "u.s.", "a.m.", "p.m.",
}


def _is_sentence_end(word: str) -> bool:
    stripped = word.rstrip(_TRAILING)
    if stripped.lower() in _ABBREVIATIONS:
        return False
    return stripped.endswith((".", "!", "?"))


def _is_clause_end(word: str) -> bool:
    return word.rstrip(_TRAILING).endswith((",", ";", ":", "—", "–", "-"))


class SpeechSegmenter:
    """Turn a token stream into speakable chunks.

    ``mode="sentences"`` is the default: it emits natural sentence/clause
    chunks for continuous DA-style speech. ``mode="words"`` emits short 3-6
    word phrases (the final chunk may be shorter) for a word-by-word feel.
    """

    def __init__(
        self,
        mode: str = "sentences",
        first_words: int = 4,
        min_words: int = 3,
        target_words: int = 6,
        max_words: int = 8,
        hard_max_chars: int = 140,
        first_min: int = 20,
        clause_min: int = 60,
        hard_max: int = 280,
    ):
        self.mode = mode if mode in ("words", "sentences") else "sentences"
        self.min_words = max(1, int(min_words))
        self.max_words = max(self.min_words, int(max_words))
        self.target_words = min(
            max(self.min_words, int(target_words)), self.max_words
        )
        self.first_words = min(max(1, int(first_words)), self.target_words)
        self.hard_max_chars = max(40, int(hard_max_chars))
        self.first_min = max(1, int(first_min))
        self.clause_min = max(self.first_min, int(clause_min))
        self.hard_max = max(self.clause_min, int(hard_max))
        self.buffer = ""
        self.carry = ""
        self.emitted = 0

    def _clean(self, text: str) -> str:
        text = _CITATION.sub(" ", text)
        text = text.translate(_SPEECH_STRIP)
        text = re.sub(r"\s+", " ", text)
        text = re.sub(r"\s+([.,!?;:])", r"\1", text)
        return text.strip()

    def _next_cut(self):
        if self.mode == "sentences":
            return self._next_cut_sentences()
        return self._next_cut_words()

    def _next_cut_sentences(self):
        buffer = self.buffer
        if not buffer:
            return None

        first = self.emitted == 0

        if len(buffer) >= self.hard_max:
            cut = buffer.rfind(" ", 0, self.hard_max)
            if cut < 1:
                cut = self.hard_max
            return cut, cut

        for match in _SENTENCE_END.finditer(buffer):
            punct_end = match.start() + len(match.group().rstrip())
            if punct_end >= (3 if first else 1):
                return punct_end, match.end()

        if first and len(buffer) >= self.first_min:
            cut = buffer.find(" ", self.first_min)
            if cut != -1:
                return cut, cut + 1

        threshold = self.first_min if first else self.clause_min
        if len(buffer) >= threshold:
            matches = list(_CLAUSE_BREAK.finditer(buffer))
            if matches:
                match = matches[-1]
                if match.start() >= 1:
                    return match.start(), match.end()

        return None

    def _next_cut_words(self):
        buffer = self.buffer
        if not buffer:
            return None

        without_citations = _CITATION.sub(" ", buffer)
        if without_citations != buffer:
            self.buffer = without_citations
            buffer = without_citations
            if not buffer.strip():
                return None

        limit = len(buffer)
        incomplete = _INCOMPLETE_CITATION.search(buffer)
        if incomplete:
            limit = incomplete.start()
            if limit <= 0:
                return None

        window = buffer[:limit]
        matches = list(_SPEECH_WORD.finditer(window))
        if not matches:
            return None

        words = [match.group().rstrip() for match in matches]
        first = self.emitted == 0
        target = self.first_words if first else self.target_words
        scan = min(len(words), target)

        for index in range(scan):
            if index + 1 < self.min_words:
                continue
            if _is_sentence_end(words[index]):
                cut = matches[index].end()
                return cut, cut

        for index in range(scan):
            if index + 1 < self.min_words:
                continue
            if _is_clause_end(words[index]):
                cut = matches[index].end()
                return cut, cut

        if len(words) >= target:
            cut = matches[target - 1].end()
            return cut, cut

        if len(window) >= self.hard_max_chars:
            cut = window.rfind(" ", 0, self.hard_max_chars)
            if cut > 0:
                return cut, cut + 1

        return None

    def feed(self, text: str) -> list[str]:
        if not text:
            return []
        self.buffer += text
        chunks: list[str] = []
        while True:
            ready = self._next_cut()
            if ready is None:
                break
            cut, end = ready
            chunk = self._clean(self.buffer[:cut])
            self.buffer = self.buffer[end:]
            if not chunk:
                continue
            if self.carry:
                chunk = self._clean(f"{self.carry} {chunk}")
                self.carry = ""
            if self.mode == "words" and len(chunk.split()) < 2:
                self.carry = chunk
                continue
            chunks.append(chunk)
            self.emitted += 1
        return chunks

    def flush(self) -> list[str]:
        chunk = self._clean(self.buffer)
        self.buffer = ""
        if self.carry:
            chunk = self._clean(f"{self.carry} {chunk}")
            self.carry = ""
        if not chunk:
            return []
        self.emitted += 1
        return [chunk]


def _stream_ollama(system: str, prompt: str):
    base = _env("OLLAMA_BASE_URL", DEFAULT_OLLAMA_URL).rstrip("/")
    model = _env("OLLAMA_MODEL", DEFAULT_OLLAMA_MODEL)

    body = {
        "model": model,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": prompt},
        ],
        "stream": True,
        "keep_alive": -1,
        "options": {
            "temperature": 0.2,
            "num_predict": _env_int(
                "ASSISTANT_MAX_ANSWER_TOKENS", DEFAULT_MAX_ANSWER_TOKENS
            ),
            "num_ctx": _env_int("ASSISTANT_NUM_CTX", DEFAULT_NUM_CTX),
        },
    }

    try:
        with httpx.Client(timeout=httpx.Timeout(180.0, connect=2.0)) as client:
            with client.stream("POST", f"{base}/api/chat", json=body) as response:
                if response.status_code != 200:
                    detail = response.read().decode("utf-8", "replace")[:300]
                    raise AssistantError(
                        f"Ollama returned {response.status_code}: {detail}"
                    )
                for line in response.iter_lines():
                    if not line:
                        continue
                    try:
                        payload = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    token = ((payload.get("message") or {}).get("content") or "")
                    if token:
                        yield token
                    if payload.get("done"):
                        return
    except AssistantError:
        raise
    except Exception as error:
        raise AssistantError(f"Ollama stream failed: {error}") from error


def stream_answer(
    result,
    question: str,
    topic: dict | None = None,
    history: list[dict] | None = None,
    lecture: dict | None = None,
    deep_dive: dict | None = None,
):
    """Yield NDJSON-friendly events as the answer is generated.

    Event types: ``citations``, ``notice``, ``token``, ``sentence``, ``done``, ``error``.
    """

    _load_env()

    question = (question or "").strip()

    if not question:
        raise AssistantError("Please ask a question.")

    try:
        segments = notes.extract_segments(result)
    except notes.NotesError as error:
        raise AssistantError(str(error)) from error

    retrieved, grounded = _retrieve_segments(
        segments, question, topic=topic
    )
    if _general_knowledge_enabled():
        lecture_outline, deep_dive_context, full_transcript = _build_context(
            segments,
            retrieved,
            question,
            history,
            lecture,
            deep_dive,
        )
    else:
        lecture_outline = deep_dive_context = full_transcript = ""

    prompt = build_prompt(
        question,
        retrieved,
        topic=topic,
        history=history,
        lecture_outline=lecture_outline,
        full_transcript=full_transcript,
        deep_dive_context=deep_dive_context,
    )
    system = _system_prompt(grounded)

    notice = None
    if (
        not grounded
        and _general_knowledge_enabled()
        and _query_tokens(question)
    ):
        notice = UNGROUNDED_NOTICE

    yield {
        "type": "citations",
        "citations": retrieved[:6] if grounded else [],
        "grounded": grounded,
    }

    if notice:
        yield {"type": "notice", "message": notice}

    segmenter = SpeechSegmenter(
        mode=_env("ASSISTANT_SPEECH_MODE", "sentences").lower(),
        first_words=_env_int("ASSISTANT_SPEECH_FIRST_WORDS", 4),
        min_words=_env_int("ASSISTANT_SPEECH_MIN_WORDS", 3),
        target_words=_env_int("ASSISTANT_SPEECH_TARGET_WORDS", 6),
        max_words=_env_int("ASSISTANT_SPEECH_MAX_WORDS", 8),
        hard_max_chars=_env_int("ASSISTANT_SPEECH_MAX_CHARS", 140),
        first_min=_env_int("ASSISTANT_SPEECH_FIRST_CHARS", 20),
        clause_min=_env_int("ASSISTANT_SPEECH_CLAUSE_CHARS", 60),
        hard_max=_env_int("ASSISTANT_SPEECH_HARD_CHARS", 280),
    )
    parts: list[str] = []
    engine = "ollama"
    had_tokens = False

    try:
        for token in _stream_ollama(system, prompt):
            had_tokens = True
            parts.append(token)
            yield {"type": "token", "text": token}
            for sentence in segmenter.feed(token):
                yield {"type": "sentence", "text": sentence}
    except AssistantError as local_error:
        if had_tokens:
            yield {
                "type": "error",
                "message": f"The local model stopped mid-answer: {local_error}",
            }
            return
        try:
            answer = notes.call_llm_text(system, prompt)
            engine = "gemini/groq"
            parts.append(answer)
            yield {"type": "token", "text": answer}
            for sentence in segmenter.feed(answer):
                yield {"type": "sentence", "text": sentence}
        except Exception as cloud_error:
            yield {
                "type": "error",
                "message": (
                    "Both the local and cloud models failed. "
                    f"Local: {local_error}. Cloud: {cloud_error}"
                ),
            }
            return

    for sentence in segmenter.flush():
        yield {"type": "sentence", "text": sentence}

    answer = "".join(parts).strip()

    if not answer:
        yield {"type": "error", "message": "The assistant returned an empty answer."}
        return

    yield {
        "type": "done",
        "answer": answer,
        "engine": engine,
        "retrieved_segments": len(retrieved),
        "grounded": grounded,
        "notice": notice,
    }


# ---------------------------------------------------------------------------
# Speech-to-text (spoken questions)
# ---------------------------------------------------------------------------

_STT_MODEL = None
_STT_LOCK = threading.Lock()


def _stt_model():
    global _STT_MODEL

    if _STT_MODEL is not None:
        return _STT_MODEL

    with _STT_LOCK:
        if _STT_MODEL is None:
            from faster_whisper import WhisperModel

            size = _env("ASSISTANT_STT_MODEL", "small")
            _STT_MODEL = WhisperModel(
                size,
                device="cpu",
                compute_type="int8",
            )

    return _STT_MODEL


def transcribe_question(audio_path) -> str:
    """Transcribe a short spoken question."""

    _load_env()

    try:
        model = _stt_model()
        segments, _info = model.transcribe(
            str(audio_path),
            vad_filter=True,
            beam_size=1,
            language="en",
            condition_on_previous_text=False,
        )
        text = " ".join(
            segment.text.strip()
            for segment in segments
            if segment.text.strip()
        ).strip()
    except Exception as error:
        raise AssistantError(f"Speech-to-text failed: {error}") from error

    if not text:
        raise AssistantError("No speech was detected in the recording.")

    return text


# ---------------------------------------------------------------------------
# Text-to-speech (local Kokoro/Chatterbox microservice)
# ---------------------------------------------------------------------------

def speech_text(text: str) -> str:
    """Strip timestamp citations and light markdown before speaking."""
    cleaned = _CITATION.sub(" ", text or "")
    cleaned = _MARKDOWN.sub("", cleaned)
    cleaned = re.sub(r"\s+([.,!?;:])", r"\1", cleaned)
    return re.sub(r"\s+", " ", cleaned).strip()


def synthesize_speech(text: str) -> bytes:
    """Ask the local TTS service for WAV audio."""

    _load_env()

    text = speech_text(text)

    if not text:
        raise AssistantError("There is nothing to speak.")

    url = _env("LOCAL_TTS_URL", DEFAULT_TTS_URL).rstrip("/")

    try:
        with httpx.Client(timeout=httpx.Timeout(90.0, connect=1.5)) as client:
            response = client.post(f"{url}/tts", json={"text": text})
            if response.status_code != 200:
                detail = response.text[:200]
                raise TTSUnavailable(
                    f"TTS service returned {response.status_code}: {detail}"
                )
            audio = response.content
    except TTSUnavailable:
        raise
    except Exception as error:
        raise TTSUnavailable(f"TTS service is unavailable: {error}") from error

    if not audio:
        raise TTSUnavailable("TTS service returned empty audio.")

    return audio


# ---------------------------------------------------------------------------
# Health
# ---------------------------------------------------------------------------

def service_health() -> dict:
    _load_env()

    ollama_url = _env("OLLAMA_BASE_URL", DEFAULT_OLLAMA_URL).rstrip("/")
    tts_url = _env("LOCAL_TTS_URL", DEFAULT_TTS_URL).rstrip("/")

    ollama = False
    tts = False

    try:
        httpx.get(f"{ollama_url}/api/tags", timeout=1.0).raise_for_status()
        ollama = True
    except Exception:
        pass

    try:
        httpx.get(f"{tts_url}/health", timeout=1.0).raise_for_status()
        tts = True
    except Exception:
        pass

    return {
        "ollama": ollama,
        "tts": tts,
        "ollama_model": _env("OLLAMA_MODEL", DEFAULT_OLLAMA_MODEL),
    }
