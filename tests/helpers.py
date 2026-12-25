"""Shared test tools. No test uses the network, an API key, the real data folder or a downloaded model.

    CompanionTest   a fresh data folder for every test, with a fake embedder and a fake NVIDIA
    FakeNvidia      scripted replies and failures, answered to the real openai client
    FakeEmbedder    turns text into vectors by hashing its words
    make_pdf        a small real PDF from lines of text and their type sizes
"""
import gc
import json
import os
import re
import shutil
import tempfile
import threading
import unittest
import zlib
from pathlib import Path
from unittest import mock

import numpy as np
import openai
import openai._base_client

from companion import config, nim, rag, search
from companion.pdf import words

http = getattr(openai._base_client, "httpx2", None) or openai._base_client.httpx  # depends on the openai version
RealOpenAI = openai.OpenAI
config.BASE_URL = "https://nvidia.invalid/v1"  # ".invalid" never exists, whatever a test forgets to fake


# ---------------------------------------------------------------- NVIDIA
def say(text, finish="stop"):
    """A normal streamed reply, a few characters at a time."""
    return lambda request: _event_stream(re.findall(r"\s*\S{1,12}|\s+", text), finish)


def breaks_off(text):
    """Sends this much, then the connection drops."""
    return lambda request: _event_stream(re.findall(r"\s*\S{1,12}|\s+", text), None, http.RemoteProtocolError("peer closed connection"))


def status(code, detail="something went wrong"):
    """An HTTP error in NVIDIA's format, where the reason is only in the body."""
    body = json.dumps({"status": code, "title": "Error", "detail": detail}).encode()
    return lambda request: http.Response(code, headers={"content-type": "application/problem+json"}, content=iter([body]))


def degraded():
    """What NVIDIA sends during an outage: HTTP 400, as if the request were wrong."""
    return status(400, "Function id 'df5396b2': DEGRADED function cannot be invoked")


def times_out(request=None):
    if request is None:
        return times_out
    raise http.ReadTimeout("The read operation timed out", request=request)


def offline(request=None):
    if request is None:
        return offline
    raise http.ConnectError("getaddrinfo failed", request=request)


def vectors(size=8):
    """An embeddings reply with one vector per input, sent out of order as the API is allowed to do."""

    def answer(request):
        inputs = json.loads(request.content)["input"]
        rows = [{"object": "embedding", "index": i, "embedding": [float(i + 1)] * size} for i in range(len(inputs))]
        return http.Response(200, json={"object": "list", "model": "fake", "data": rows[::-1], "usage": {"prompt_tokens": 1, "total_tokens": 1}})

    return answer


def _event_stream(pieces, finish, error=None):
    def event(delta, reason=None):
        chunk = {"id": "1", "object": "chat.completion.chunk", "created": 1, "model": "fake",
                 "choices": [{"index": 0, "delta": delta, "finish_reason": reason}]}
        return f"data: {json.dumps(chunk)}\n\n".encode()

    def events():
        yield event({"role": "assistant", "content": ""})
        for piece in pieces:
            yield event({"content": piece})
        if error:
            raise error
        yield event({}, finish)
        yield b"data: [DONE]\n\n"

    return http.Response(200, headers={"content-type": "text/event-stream"}, content=events())


class FakeNvidia:
    """Plays NVIDIA's part. The real openai client talks to it, so errors look exactly as they do in real life.

    `chat` and `embeddings` are lists of steps, used one per request (say, status, times_out, ...), or a function
    that gets the request body and returns a step.
    """

    def __init__(self):
        self.chat, self.embeddings = [], []
        self.requests = []  # bodies of the chat requests, oldest first
        self.embed_requests = []
        self.unexpected = []
        self._lock = threading.Lock()

    def client(self, **options):
        """Stands in for openai.OpenAI(...)."""
        self.client_options = options
        return RealOpenAI(**options, http_client=http.Client(transport=http.MockTransport(self._answer)))

    def _answer(self, request):
        body = json.loads(request.content)
        is_chat = request.url.path.endswith("/chat/completions")
        with self._lock:
            (self.requests if is_chat else self.embed_requests).append(body)
            script = self.chat if is_chat else self.embeddings
            if callable(script):
                step = script(body)
            elif script:
                step = script.pop(0)
            else:
                self.unexpected.append(request.url.path)
                step = status(500, "the test did not expect this request")
        return step(request)

    @property
    def models(self):
        """Which models were asked, in order."""
        return [body["model"] for body in self.requests]


# ---------------------------------------------------------------- embeddings
class FakeEmbedder:
    """Texts that share words get similar vectors. Can be switched off or made to fail part of the way."""

    def __init__(self, label, model, size=256):
        self.label, self.model, self.size = label, model, size
        self.up = True
        self.fail_after = None  # raise once this many texts have been embedded
        self.problem = None
        self.passages = 0  # how many passages were embedded so far
        self.queries = []

    def available(self):
        return self.up

    def downloaded(self):
        return True

    def embed(self, texts, kind):
        if self.fail_after is not None and self.passages + len(texts) > self.fail_after:
            self.problem = nim.ModelError("down", "scripted failure")
            raise self.problem
        self.problem = None
        if kind == "query":
            self.queries += texts
        else:
            self.passages += len(texts)
        out = np.zeros((len(texts), self.size), dtype=np.float32)
        for row, text in zip(out, texts):
            for word in words(text):
                row[zlib.crc32(word.encode()) % self.size] += 1
        return out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-9)


# ---------------------------------------------------------------- test case
class CompanionTest(unittest.TestCase):
    """Every test gets its own empty data folder, a fake NVIDIA and a fake embedder."""

    def setUp(self):
        self.folder = Path(tempfile.mkdtemp(prefix="companion-test-"))
        self.addCleanup(self._remove_folder)
        self.nvidia = FakeNvidia()
        self.hosted = FakeEmbedder("Hosted (fake)", "fake/hosted")
        self.set(config, "DATA_DIR", self.folder / "data")
        self.set(config, "PDF_DIR", self.folder / "pdfs")
        self.set(search, "hosted", self.hosted)
        self.set(rag, "_store", None)
        self.set(rag, "_chroma", None)
        self.set(rag, "_keywords", type(rag._keywords)())
        self.set(nim, "_clients", {})
        self.set(nim, "_resting", {})
        self.set(nim, "_embed_shape", 0)
        self.set(nim, "RETRY_WAIT", 0.001)
        self.set(nim.openai, "OpenAI", self.nvidia.client)
        keys = mock.patch.dict(os.environ, {"NVIDIA_API_KEY": "test-key"})
        keys.start()
        self.addCleanup(keys.stop)
        for name in ("NVIDIA_LLM_API_KEY", "NVIDIA_BACKUP_API_KEY", "NVIDIA_EMBED_API_KEY"):
            os.environ.pop(name, None)  # never the real ones from .env

    def set(self, owner, name, value):
        """Replace an attribute for the length of this test."""
        patch = mock.patch.object(owner, name, value)
        patch.start()
        self.addCleanup(patch.stop)

    def doCleanups(self):
        self._close_vectors()  # while rag still points at this test's client
        return super().doCleanups()

    def tearDown(self):
        self.assertEqual(self.nvidia.unexpected, [], "requests to NVIDIA that the test did not expect")

    @staticmethod
    def _close_vectors():
        """Windows cannot delete files that ChromaDB still holds open."""
        if rag._chroma is not None:
            close = getattr(rag._chroma, "close", None) or rag._chroma._system.stop
            close()
            rag._chroma = None

    def _remove_folder(self):
        gc.collect()
        shutil.rmtree(self.folder, ignore_errors=True)

    # ------------------------------------------------------------ shortcuts
    def subject(self, name="Physics"):
        return rag.store().add_subject(name)

    def add_notes(self, subject_id, pages=None, name="notes.pdf", vectors=True):
        """Index a small PDF, with vectors from the fake embedder."""
        added = rag.add_pdf(subject_id, name, make_pdf(pages or PHYSICS))
        if vectors:
            rag.build_vectors(subject_id, self.hosted)
        return added


# ---------------------------------------------------------------- PDFs
TITLE, HEADING, BODY = 18, 14, 10

PHYSICS = [
    [
        ("Basic Electricity", TITLE),
        ("1. Ohm's Law", HEADING),
        ("Ohm's law states that the voltage across a conductor is proportional to the current through it.", BODY),
        ("The formula is V = I R, where R is the resistance measured in ohms.", BODY),
        ("Doubling the resistance halves the current when the voltage stays the same.", BODY),
        ("2. Electric Power", HEADING),
        ("Electric power is the rate at which a circuit uses energy, measured in watts.", BODY),
        ("Power equals voltage times current, so P = V I.", BODY),
        ("A lamp of 60 watts on 230 volts draws about 0.26 amperes.", BODY),
    ],
    [
        ("3. Capacitors", HEADING),
        ("A capacitor stores charge on two plates separated by a dielectric.", BODY),
        ("Its capacitance in farads grows with plate area and shrinks with plate distance.", BODY),
        ("4. Magnetic Induction", HEADING),
        ("A changing magnetic flux through a coil induces a voltage, as Faraday discovered.", BODY),
        ("Lenz's law says the induced current opposes the change that produced it.", BODY),
    ],
]


def make_pdf(pages, password=None):
    """A valid PDF. `pages` is a list of pages, each a list of (line, type size)."""
    objects = ["<< /Type /Catalog /Pages 2 0 R >>", None, "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"]
    kids = []
    for lines in pages:
        y, commands = 790, []
        for text, size in lines:
            y -= size * 1.5
            shown = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
            commands.append(f"BT /F1 {size} Tf 40 {y:.1f} Td ({shown}) Tj ET")
        stream = "\n".join(commands)
        objects.append(f"<< /Length {len(stream.encode('cp1252'))} >>\nstream\n{stream}\nendstream")
        objects.append(f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 595 842] /Resources << /Font << /F1 3 0 R >> >> /Contents {len(objects)} 0 R >>")
        kids.append(f"{len(objects)} 0 R")
    objects[1] = f"<< /Type /Pages /Kids [{' '.join(kids)}] /Count {len(kids)} >>"
    out, offsets = b"%PDF-1.4\n", []
    for number, body in enumerate(objects, start=1):
        offsets.append(len(out))
        out += f"{number} 0 obj\n{body}\nendobj\n".encode("cp1252")
    table = "".join(f"{offset:010d} 00000 n \n" for offset in offsets)
    out += f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n{table}trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{len(out)}\n%%EOF".encode()
    return out if password is None else _locked(out, password)


def _locked(data, password):
    import io

    from pypdf import PdfReader, PdfWriter

    writer = PdfWriter()
    writer.append(PdfReader(io.BytesIO(data)))
    writer.encrypt(password, algorithm="RC4-128")
    out = io.BytesIO()
    writer.write(out)
    return out.getvalue()
