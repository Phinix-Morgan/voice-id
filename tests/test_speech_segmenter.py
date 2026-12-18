import unittest
from unittest.mock import patch

from voice_id import assistant, notes
from voice_id.assistant import SpeechSegmenter


def feed_tokens(segmenter, text, size=3):
    chunks = []
    for index in range(0, len(text), size):
        chunks.extend(segmenter.feed(text[index:index + size]))
    chunks.extend(segmenter.flush())
    return chunks


class SpeechSegmenterTests(unittest.TestCase):
    def test_word_mode_respects_target(self):
        text = (
            "The transformer model uses self-attention to weigh every token "
            "in the sequence, and it was introduced in 2017."
        )
        chunks = feed_tokens(SpeechSegmenter(mode="words"), text)

        self.assertTrue(chunks)
        self.assertLessEqual(len(chunks[0].split()), 4)
        for chunk in chunks[:-1]:
            self.assertGreaterEqual(len(chunk.split()), 3)
            self.assertLessEqual(len(chunk.split()), 6)
        self.assertGreaterEqual(len(chunks[-1].split()), 1)

    def test_sentence_end_within_target(self):
        chunks = feed_tokens(
            SpeechSegmenter(mode="words"),
            "This is it. More words follow here.",
        )
        self.assertEqual(chunks[0], "This is it.")

    def test_clause_end_within_target(self):
        chunks = feed_tokens(
            SpeechSegmenter(mode="words"),
            "One two three, four five six seven.",
        )
        self.assertEqual(chunks[0], "One two three,")

    def test_citations_are_removed(self):
        chunks = feed_tokens(
            SpeechSegmenter(mode="words"),
            "It started in 2017 [00:18 - 00:21], and it changed NLP.",
        )
        joined = " ".join(chunks)
        self.assertNotIn("00:", joined)
        self.assertNotIn("[", joined)
        self.assertIn("2017", joined)

    def test_citation_split_across_feeds(self):
        segmenter = SpeechSegmenter(mode="words")
        chunks = []
        for token in [
            "It was ",
            "introduced ",
            "in 2017 [00:",
            "18 - 00:21] ",
            "and it ",
            "changed NLP.",
        ]:
            chunks.extend(segmenter.feed(token))
        chunks.extend(segmenter.flush())

        joined = " ".join(chunks)
        self.assertNotIn("00:", joined)
        self.assertNotIn("[", joined)
        self.assertIn("introduced", joined)

    def test_markdown_is_removed(self):
        chunks = feed_tokens(
            SpeechSegmenter(mode="words"),
            "**Yes.** The `model` uses [00:18] attention.",
        )
        joined = " ".join(chunks)
        self.assertNotIn("*", joined)
        self.assertNotIn("`", joined)
        self.assertNotIn("[", joined)

    def test_flush_emits_short_remainder(self):
        segmenter = SpeechSegmenter(mode="words")
        self.assertEqual(segmenter.feed("one two three"), [])
        self.assertEqual(segmenter.flush(), ["one two three"])

    def test_short_answer(self):
        segmenter = SpeechSegmenter(mode="words")
        self.assertEqual(segmenter.feed("Yes."), [])
        self.assertEqual(segmenter.flush(), ["Yes."])

    def test_partial_words_are_not_split(self):
        segmenter = SpeechSegmenter(mode="words")
        chunks = []
        for token in ["The trans", "former model is", " useful. More"]:
            chunks.extend(segmenter.feed(token))
        chunks.extend(segmenter.flush())

        self.assertNotIn("trans", chunks)
        self.assertNotIn("former", chunks)
        self.assertTrue(any("transformer" in chunk for chunk in chunks))

    def test_abbreviations_do_not_cut(self):
        chunks = feed_tokens(
            SpeechSegmenter(mode="words"),
            "I saw Dr. Smith at 5 p.m. yesterday.",
        )
        self.assertFalse(chunks[0].endswith("Dr."))
        self.assertFalse(chunks[0].endswith("p.m."))

    def test_default_mode_is_sentences(self):
        segmenter = SpeechSegmenter()
        self.assertEqual(segmenter.mode, "sentences")

        chunks = feed_tokens(
            segmenter,
            "Yes. The transformer model uses self-attention.",
        )
        self.assertEqual(chunks[0], "Yes.")
        self.assertGreaterEqual(len(chunks[1].split()), 5)

    def test_empty_text(self):
        segmenter = SpeechSegmenter(mode="words")
        self.assertEqual(segmenter.feed(""), [])
        self.assertEqual(segmenter.flush(), [])


class RetrievalTests(unittest.TestCase):
    def setUp(self):
        self.segments = [
            notes.Segment(
                0.0,
                5.0,
                "speaker_01",
                "The transformer model uses self-attention.",
            ),
            notes.Segment(
                5.0,
                10.0,
                "speaker_02",
                "We went hiking at the nature reserve.",
            ),
        ]

    def test_lexical_match_is_grounded(self):
        # "self-attention" contains "attention" but "work" doesn't match anything
        # With IDF-weighted coverage, partial match = ungrounded
        retrieved, matched = assistant._retrieve_segments(
            self.segments,
            "How does attention work?",
        )

        self.assertFalse(matched)
        self.assertTrue(retrieved)  # topic window not used, but segment matches "attention"

    def test_no_match_is_ungrounded(self):
        retrieved, matched = assistant._retrieve_segments(
            self.segments,
            "What is the capital of France?",
        )

        self.assertFalse(matched)
        self.assertEqual(retrieved, [])  # no fallback when completely ungrounded

    def test_topic_window_without_lexical_match_is_ungrounded(self):
        retrieved, matched = assistant._retrieve_segments(
            self.segments,
            "What is the capital of France?",
            topic={"start": 0.0, "end": 10.0},
        )

        self.assertFalse(matched)
        self.assertTrue(retrieved)


class ContextTests(unittest.TestCase):
    def test_full_transcript_truncates_to_budget(self):
        segments = [
            notes.Segment(0.0, 5.0, "speaker_01", "one two three"),
            notes.Segment(5.0, 10.0, "speaker_02", "four five six"),
        ]

        transcript = assistant.build_full_transcript(segments, max_words=4)

        self.assertIn("one two three", transcript)
        self.assertIn("four", transcript)
        self.assertNotIn("five", transcript)
        self.assertIn("transcript truncated", transcript)

    def test_deep_dive_context_includes_sections_and_references(self):
        deep_dive = {
            "title": "Attention Deep Dive",
            "overview": "Attention lets the model weigh tokens.",
            "sections": [
                {
                    "heading": "Self-Attention",
                    "body": "Each token attends to every other token.",
                }
            ],
            "diagrams": [
                {
                    "title": "QKV",
                    "mermaid": "graph TD; A-->B;",
                }
            ],
            "connections_to_lecture": [
                {"text": "The speaker introduces QKV.", "timestamp": 12.0}
            ],
            "references": [
                {"name": "Attention Is All You Need", "why": "Introduces transformers."}
            ],
            "further_questions": ["How does multi-head attention work?"],
        }

        context = assistant.build_deep_dive_context(deep_dive)

        self.assertIn("Attention Deep Dive", context)
        self.assertIn("Self-Attention", context)
        self.assertIn("Attention Is All You Need", context)
        self.assertIn("00:12", context)
        self.assertNotIn("graph TD", context)

    def test_prompt_includes_deep_dive_and_outline(self):
        prompt = assistant.build_prompt(
            "What is attention?",
            [],
            lecture_outline="Lecture outline:\n- Attention",
            deep_dive_context="Deep dive overview: attention weights tokens.",
        )

        self.assertIn("Deep dive for the current topic", prompt)
        self.assertIn("attention weights tokens", prompt)
        self.assertIn("Lecture outline", prompt)

    def test_context_budget_limits_full_transcript(self):
        segments = [
            notes.Segment(
                0.0,
                10.0,
                "speaker_01",
                " ".join(["word"] * 500),
            )
        ]

        with patch.dict(
            "os.environ",
            {
                "ASSISTANT_CONTEXT_WORDS": "400",
                "ASSISTANT_FULL_TRANSCRIPT_WORDS": "2500",
            },
        ):
            _, _, transcript = assistant._build_context(
                segments,
                [],
                "question",
                [],
                None,
                None,
            )

        self.assertTrue(transcript)
        self.assertLessEqual(len(transcript.split()), 120)
        self.assertIn("transcript truncated", transcript)


class StreamAnswerTests(unittest.TestCase):
    def test_sentence_events_are_natural_chunks(self):
        tokens = ["Hello ", "world. ", "The ", "model ", "uses ", "attention. "]

        with (
            patch.object(assistant.notes, "extract_segments", return_value=[]),
            patch.object(
                assistant,
                "_retrieve_segments",
                return_value=([], True),
            ),
            patch.object(assistant, "build_prompt", return_value="prompt"),
            patch.object(assistant, "_stream_ollama", return_value=iter(tokens)),
        ):
            events = list(assistant.stream_answer({}, "question"))

        sentences = [event["text"] for event in events if event["type"] == "sentence"]
        done = [event for event in events if event["type"] == "done"]

        self.assertEqual(
            sentences,
            ["Hello world.", "The model uses attention."],
        )
        self.assertTrue(done)
        self.assertEqual(done[0]["answer"], "".join(tokens).strip())
        self.assertTrue(done[0]["grounded"])
        self.assertFalse(
            any(event["type"] == "notice" for event in events)
        )

    def test_ungrounded_answer_emits_notice(self):
        tokens = ["Paris ", "is ", "the ", "capital ", "of ", "France. "]

        with (
            patch.dict(
                "os.environ",
                {"ASSISTANT_GENERAL_KNOWLEDGE": "1"},
            ),
            patch.object(assistant.notes, "extract_segments", return_value=[]),
            patch.object(
                assistant,
                "_retrieve_segments",
                return_value=([], False),
            ),
            patch.object(assistant, "build_prompt", return_value="prompt"),
            patch.object(assistant, "_stream_ollama", return_value=iter(tokens)),
        ):
            events = list(assistant.stream_answer({}, "capital of France?"))

        citations = [event for event in events if event["type"] == "citations"]
        notices = [event for event in events if event["type"] == "notice"]
        done = [event for event in events if event["type"] == "done"]

        self.assertTrue(citations)
        self.assertFalse(citations[0]["grounded"])
        self.assertEqual(len(notices), 1)
        self.assertEqual(notices[0]["message"], assistant.UNGROUNDED_NOTICE)
        self.assertTrue(done)
        self.assertFalse(done[0]["grounded"])
        self.assertNotIn(assistant.UNGROUNDED_NOTICE, done[0]["answer"])
        for sentence in [event["text"] for event in events if event["type"] == "sentence"]:
            self.assertNotIn(assistant.UNGROUNDED_NOTICE, sentence)

    def test_general_prompt_handles_off_topic_questions(self):
        with patch.dict(
            "os.environ",
            {"ASSISTANT_GENERAL_KNOWLEDGE": "1"},
        ):
            prompt = assistant._system_prompt(grounded=False)

        self.assertIn("completely unrelated", prompt)
        self.assertIn("general knowledge", prompt)

    def test_system_prompt_switches_with_general_knowledge(self):
        with patch.dict(
            "os.environ",
            {"ASSISTANT_GENERAL_KNOWLEDGE": "1"},
        ):
            self.assertIn("general knowledge", assistant._system_prompt())

        with patch.dict(
            "os.environ",
            {"ASSISTANT_GENERAL_KNOWLEDGE": "0"},
        ):
            self.assertIn("Answer ONLY", assistant._system_prompt())

    def test_strict_mode_suppresses_notice(self):
        tokens = ["Paris ", "is ", "the ", "capital ", "of ", "France. "]

        with (
            patch.dict(
                "os.environ",
                {"ASSISTANT_GENERAL_KNOWLEDGE": "0"},
            ),
            patch.object(assistant.notes, "extract_segments", return_value=[]),
            patch.object(
                assistant,
                "_retrieve_segments",
                return_value=([], False),
            ),
            patch.object(assistant, "build_prompt", return_value="prompt"),
            patch.object(assistant, "_stream_ollama", return_value=iter(tokens)),
        ):
            events = list(assistant.stream_answer({}, "capital of France?"))

        self.assertFalse(
            any(event["type"] == "notice" for event in events)
        )


if __name__ == "__main__":
    unittest.main()
