"""The NVIDIA client: clear errors, one retry, a backup model, JSON repair and embeddings."""
import json
import os
import time
import unittest

from tests.helpers import CompanionTest, breaks_off, degraded, http, offline, say, status, times_out, vectors

from companion import config, nim

HELLO = [{"role": "user", "content": "Hello"}]
MAIN, BACKUP = config.LLM_MODEL, config.LLM_BACKUP_MODEL


class ErrorTest(CompanionTest):
    def problem(self, step):
        """The error a student sees when every request ends like this."""
        self.nvidia.chat = lambda body: step
        with self.assertRaises(nim.ModelError) as caught:
            nim.chat(HELLO)
        return caught.exception

    def test_every_failure_gets_the_right_message(self):
        cases = {
            "key": [status(401), status(402), status(403)],
            "busy": [status(429)],
            "down": [degraded(), status(404), status(408), status(410), status(500), status(503), times_out()],
            "offline": [offline()],
            "request": [status(400, "context length exceeded"), status(422)],
        }
        for kind, steps in cases.items():
            for number, step in enumerate(steps):
                with self.subTest(kind=kind, number=number):
                    nim._resting.clear()
                    error = self.problem(step)
                    self.assertEqual(error.kind, kind)
                    self.assertEqual(str(error), nim.ModelError.MESSAGES[kind])

    def test_details_keep_the_reason_but_never_the_key(self):
        error = self.problem(status(422, "max_tokens is too large for nvapi-Secret_1-2"))
        self.assertIn("max_tokens is too large", error.detail)
        self.assertNotIn("Secret", error.detail)
        self.assertNotIn("max_tokens", str(error))

    def test_a_key_in_curly_quotes(self):
        """Pasted from a document. The error of the HTTP library would show the whole key."""
        os.environ["NVIDIA_API_KEY"] = "“nvapi-Secret”"
        error = self.problem(None)
        self.assertEqual(error.kind, "key")
        self.assertNotIn("Secret", error.detail)

    def test_an_env_file_written_by_powershell(self):
        file = self.folder / ".env"
        for encoding in ("utf-8", "utf-8-sig", "utf-16"):
            os.environ.pop("NVIDIA_LLM_API_KEY", None)
            file.write_text('# keys\nNVIDIA_LLM_API_KEY="nvapi-new"\nNVIDIA_API_KEY=other\n', encoding=encoding)
            config.load_env(file)
            self.assertEqual((nim.api_key("LLM"), nim.api_key("EMBED")), ("nvapi-new", "test-key"), encoding)

    def test_an_unknown_error_is_still_explained(self):
        error = nim.classify(RuntimeError("strange"))
        self.assertEqual(error.kind, "down")
        self.assertIn("strange", error.detail)


class ChatTest(CompanionTest):
    def test_streams_the_reply(self):
        self.nvidia.chat = [say("A handle matches the body of a production.")]
        reply = nim.Reply(HELLO)
        pieces = list(reply)
        self.assertGreater(len(pieces), 2)
        self.assertEqual("".join(pieces), "A handle matches the body of a production.")
        self.assertEqual(reply.text, "".join(pieces))
        self.assertEqual(self.nvidia.models, [MAIN])
        self.assertFalse(reply.used_backup)
        self.assertFalse(reply.cut_short)

    def test_request_settings(self):
        self.nvidia.chat = [say("ok"), say("ok")]
        nim.chat(HELLO)
        nim.chat(HELLO, temperature=0.0, max_tokens=50)
        first, second = self.nvidia.requests
        self.assertTrue(first["stream"])
        self.assertEqual(first["chat_template_kwargs"], {"enable_thinking": False})
        self.assertEqual((first["temperature"], first["max_tokens"]), (config.LLM_TEMPERATURE, config.LLM_MAX_TOKENS))
        self.assertEqual((second["temperature"], second["max_tokens"]), (0.0, 50))
        self.assertEqual(self.nvidia.client_options["max_retries"], 0, "the openai client must not add retries of its own")

    def test_one_retry_after_a_short_failure(self):
        for name, step in (("busy", status(429)), ("server error", status(500)), ("outage", degraded()), ("offline", offline())):
            with self.subTest(name):
                self.nvidia.requests.clear()
                self.nvidia.chat = [step, say("Here now.")]
                reply = nim.Reply(HELLO)
                self.assertEqual("".join(reply), "Here now.")
                self.assertEqual(self.nvidia.models, [MAIN, MAIN])

    def test_the_backup_model_takes_over(self):
        self.nvidia.chat = [status(500), status(500), say("From the backup.")]
        reply = nim.Reply(HELLO)
        self.assertEqual("".join(reply), "From the backup.")
        self.assertEqual(self.nvidia.models, [MAIN, MAIN, BACKUP])
        self.assertTrue(reply.used_backup)

    def test_the_next_question_goes_straight_to_the_backup(self):
        self.nvidia.chat = [times_out(), say("One."), say("Two.")]
        self.assertEqual([nim.chat(HELLO), nim.chat(HELLO)], ["One.", "Two."])
        self.assertEqual(self.nvidia.models, [MAIN, BACKUP, BACKUP], "a model that hangs is not waited for twice")

    def test_the_main_model_returns_after_its_rest(self):
        nim._resting[MAIN] = time.time() - 1
        self.nvidia.chat = [say("Back.")]
        nim.chat(HELLO)
        self.assertEqual(self.nvidia.models, [MAIN])

    def test_a_retry_that_works_ends_the_rest(self):
        self.nvidia.chat = [degraded(), say("Fine."), say("Still fine.")]
        nim.chat(HELLO)
        nim.chat(HELLO)
        self.assertEqual(self.nvidia.models, [MAIN, MAIN, MAIN])

    def test_each_model_uses_its_own_key(self):
        os.environ["NVIDIA_BACKUP_API_KEY"] = "backup-key"
        self.nvidia.chat = [status(401), say("From the backup.")]
        self.assertEqual(nim.chat(HELLO), "From the backup.")
        self.assertEqual(self.nvidia.models, [MAIN, BACKUP])
        self.assertEqual((nim.client("LLM").api_key, nim.client("BACKUP").api_key), ("test-key", "backup-key"))

    def test_a_rejected_key_is_not_tried_twice(self):
        self.nvidia.chat = [status(401), status(401)]
        with self.assertRaises(nim.ModelError) as caught:
            nim.chat(HELLO)
        self.assertEqual(caught.exception.kind, "key")
        self.assertEqual(self.nvidia.models, [MAIN, BACKUP])

    def test_a_missing_key_needs_no_request(self):
        del os.environ["NVIDIA_API_KEY"]
        self.assertFalse(nim.has_key())
        with self.assertRaises(nim.ModelError) as caught:
            nim.chat(HELLO)
        self.assertEqual(caught.exception.kind, "key")

    def test_a_refused_request_is_not_repeated_on_the_same_model(self):
        self.nvidia.chat = [status(400, "too long"), say("The backup copes.")]
        self.assertEqual(nim.chat(HELLO), "The backup copes.")
        self.assertEqual(self.nvidia.models, [MAIN, BACKUP])

    def test_a_broken_stream_keeps_what_was_shown(self):
        self.nvidia.chat = [breaks_off("Shift moves the next symbol")]
        reply = nim.Reply(HELLO)
        shown = "".join(reply)
        self.assertEqual(shown, "Shift moves the next symbol")
        self.assertEqual(reply.text, shown)
        self.assertTrue(reply.cut_short)
        self.assertEqual(len(self.nvidia.requests), 1, "asking again would show the start twice")

    def test_a_stream_that_just_ends_is_marked_as_cut_short(self):
        """The connection can also close without an error. A complete reply says why it stopped."""
        self.nvidia.chat = [say("Shift moves the next", finish=None)]
        reply = nim.Reply(HELLO)
        self.assertEqual("".join(reply), "Shift moves the next")
        self.assertTrue(reply.cut_short)

    def test_a_stream_that_breaks_before_any_words_is_retried(self):
        self.nvidia.chat = [breaks_off("\n"), say("A full answer.")]
        reply = nim.Reply(HELLO)
        list(reply)
        self.assertEqual(reply.text, "A full answer.")
        self.assertFalse(reply.cut_short)

    def test_an_empty_reply_is_asked_again(self):
        self.nvidia.chat = [say(""), say("  \n"), say("Words at last.")]
        self.assertEqual(nim.chat(HELLO), "Words at last.")

    def test_only_empty_replies_are_an_error(self):
        self.nvidia.chat = lambda body: say("")
        with self.assertRaises(nim.ModelError) as caught:
            nim.chat(HELLO)
        self.assertEqual(caught.exception.kind, "reply")

    def test_a_reply_that_hits_the_length_limit_is_marked(self):
        self.nvidia.chat = [say("This goes on and", finish="length")]
        reply = nim.Reply(HELLO)
        list(reply)
        self.assertTrue(reply.cut_short)

    def test_thinking_is_never_shown(self):
        def thinks_first(request):
            events = [{"reasoning_content": "Hmm, the student wants"}, {"content": "The answer."}]
            lines = "".join(f"data: {json.dumps({'id': '1', 'object': 'chat.completion.chunk', 'created': 1, 'model': 'fake', 'choices': [{'index': 0, 'delta': delta, 'finish_reason': None}]})}\n\n" for delta in events)
            return http.Response(200, headers={"content-type": "text/event-stream"}, content=(lines + "data: [DONE]\n\n").encode())

        self.nvidia.chat = [thinks_first]
        self.assertEqual(nim.chat(HELLO), "The answer.")

    def test_abandoned_answers_do_not_block_the_next_one(self):
        """A student who clicks away half way must not use up one of the four request slots."""
        self.set(nim, "SLOT_WAIT", 0.2)
        self.nvidia.chat = lambda body: say("One two three four five")
        for _ in range(6):
            next(iter(nim.Reply(HELLO)))
        self.assertEqual(nim.chat(HELLO), "One two three four five")

    def test_a_stuck_slot_gives_an_error_instead_of_a_freeze(self):
        self.set(nim, "SLOT_WAIT", 1)
        self.nvidia.chat = lambda body: say("One two three four five")
        held = [iter(nim.Reply(HELLO)) for _ in range(4)]
        for stream in held:
            next(stream)
        started = time.time()
        with self.assertRaises(nim.ModelError) as caught:
            nim.chat(HELLO)
        self.assertEqual(caught.exception.kind, "busy")
        self.assertLess(time.time() - started, 1.9, "waiting again for the other model would double the wait")
        for stream in held:
            stream.close()
        self.assertEqual(nim.chat(HELLO), "One two three four five")


class JsonTest(CompanionTest):
    def test_repairs(self):
        cases = {
            "plain": (r'{"a": "x"}', "x"),
            "code fence": ('```json\n{"a": "x"}\n```', "x"),
            "words around it": ('Here you go: {"a": "x"} Good luck!', "x"),
            "raw line break": ('{"a": "one\ntwo"}', "one\ntwo"),
            "escaped line break": (r'{"a": "one\ntwo"}', "one\ntwo"),
            "line break before a word like not": (r'{"a": "one\nnot two"}', "one\nnot two"),
            "escaped quotes": (r'{"a": "the \"handle\""}', 'the "handle"'),
            "correct LaTeX": (r'{"a": "\\(\\frac{1}{2} \\times 3\\)"}', r"\(\frac{1}{2} \times 3\)"),
            "LaTeX with single backslashes": (r'{"a": "\(\frac{1}{2} \times 3 \rightarrow \beta\)"}', r"\(\frac{1}{2} \times 3 \rightarrow \beta\)"),
            "LaTeX without a JSON escape": (r'{"a": "\alpha \cdot \Omega"}', r"\alpha \cdot \Omega"),
            "LaTeX that starts like a tab": (r'{"a": "\(\therefore A \bigcup B\)"}', r"\(\therefore A \bigcup B\)"),
            "a real tab": (r'{"a": "if x:\n\treturn y"}', "if x:\n\treturn y"),
            "text command": (r'{"a": "\text{mg/L} \neq 0"}', r"\text{mg/L} \neq 0"),
            "Windows path": (r'{"a": "C:\\temp\\new"}', r"C:\temp\new"),
            "unicode escape": (r'{"a": "\u20ac5"}', "€5"),
            "broken unicode escape": (r'{"a": "\unit"}', r"\unit"),
        }
        for name, (raw, wanted) in cases.items():
            with self.subTest(name):
                self.assertEqual(nim.parse_json(raw)["a"], wanted)

    def test_a_list_that_was_cut_off_keeps_its_complete_items(self):
        cut = '{"cards": [{"front": "What is V?", "back": "I R"}, {"front": "What is P?", "back": "V I"}, {"front": "What is'
        self.assertEqual([card["back"] for card in nim.parse_json(cut)["cards"]], ["I R", "V I"])

    def test_what_is_not_an_object_is_refused(self):
        for raw in ("", "Sorry, I cannot do that.", "[1, 2]", '{"a": ', "}{"):
            with self.subTest(raw), self.assertRaises(ValueError):
                nim.parse_json(raw)

    def test_a_bad_reply_is_asked_once_more(self):
        self.nvidia.chat = [say("Sure! Here are your cards."), say('{"cards": [1]}')]
        self.assertEqual(nim.chat_json(HELLO), {"cards": [1]})
        self.assertEqual(self.nvidia.requests[0]["response_format"], {"type": "json_object"})

    def test_check_can_reject_a_reply(self):
        self.nvidia.chat = [say('{"score": 7}'), say('{"cards": [1, 2]}')]
        self.assertEqual(nim.chat_json(HELLO, check=lambda data: len(data["cards"])), 2)

    def test_two_bad_replies_are_an_error(self):
        self.nvidia.chat = [say("no"), say("still no")]
        with self.assertRaises(nim.ModelError) as caught:
            nim.chat_json(HELLO)
        self.assertEqual(caught.exception.kind, "reply")

    def test_an_outage_is_not_mistaken_for_a_bad_reply(self):
        self.nvidia.chat = lambda body: degraded()
        with self.assertRaises(nim.ModelError) as caught:
            nim.chat_json(HELLO)
        self.assertEqual(caught.exception.kind, "down")
        self.assertEqual(len(self.nvidia.requests), 3)


class EmbedTest(CompanionTest):
    def test_vectors_come_back_in_the_order_of_the_texts(self):
        self.nvidia.embeddings = [vectors()]
        self.assertEqual([v[0] for v in nim.embed(["a", "b", "c"], "passage")], [1.0, 2.0, 3.0])

    def test_batches_and_input_type(self):
        self.nvidia.embeddings = lambda body: vectors()
        self.assertEqual(len(nim.embed(["text"] * 40, "passage")), 40)
        nim.embed(["question"], "query")
        self.assertEqual([len(body["input"]) for body in self.nvidia.embed_requests], [16, 16, 8, 1])
        self.assertEqual([body["input_type"] for body in self.nvidia.embed_requests], ["passage"] * 3 + ["query"])

    def test_an_outage_never_changes_the_request(self):
        """One passing outage used to switch the app to a worse request shape until it was restarted."""
        for name, step in (("degraded", degraded()), ("timeout", times_out()), ("offline", offline()), ("busy", status(429)), ("server error", status(500))):
            with self.subTest(name):
                self.nvidia.embed_requests.clear()
                self.nvidia.embeddings = [step, vectors()]
                with self.assertRaises(nim.ModelError) as caught:
                    nim.embed(["a"], "query")
                self.assertNotEqual(caught.exception.kind, "request")
                self.assertEqual(len(self.nvidia.embed_requests), 1)
                nim.embed(["a"], "query")
                self.assertEqual(self.nvidia.embed_requests[-1]["input_type"], "query")

    def test_a_service_that_refuses_input_type_is_remembered(self):
        self.nvidia.embeddings = [status(422, "input_type is not permitted"), vectors(), vectors()]
        nim.embed(["a"], "passage")
        nim.embed(["b"], "passage")
        self.assertEqual(["input_type" in body for body in self.nvidia.embed_requests], [True, False, False])

    def test_a_request_that_always_fails_changes_nothing(self):
        self.nvidia.embeddings = [status(400, "too long"), status(400, "too long"), vectors()]
        with self.assertRaises(nim.ModelError) as caught:
            nim.embed(["a"], "passage")
        self.assertEqual(caught.exception.kind, "request")
        nim.embed(["b"], "passage")
        self.assertIn("input_type", self.nvidia.embed_requests[-1])
