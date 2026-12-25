"""NVIDIA NIM calls: chat, JSON replies and embeddings, with clear errors and a backup model.

The free tier does go down: a model can answer "DEGRADED function cannot be invoked" (sent as HTTP 400)
or simply hang. So every call has a short timeout, one retry, and the chat model has a stand-in.
"""
import json
import os
import re
import threading
import time
from contextlib import contextmanager

import openai

from . import config

RETRY_WAIT = 1.5  # seconds before the one retry
READ_TIMEOUT = 25.0  # longest silence from the chat model
REST = 120  # seconds during which a chat model that just failed is only used as the last resort
SLOT_WAIT = 60  # longest wait for one of the slots below
_clients = {}
_resting = {}  # {model: when it may go first again}
_slots = threading.BoundedSemaphore(4)  # the free tier allows about 40 requests a minute


class ModelError(Exception):
    """str(error) is written for the student. `detail` keeps the technical reason."""

    MESSAGES = {
        "key": "The NVIDIA API key is missing or was rejected. Check NVIDIA_API_KEY in the .env file, then restart.",
        "busy": "Too many requests in a short time (free-tier limit). Wait about a minute and try again.",
        "down": "NVIDIA's service is not responding right now. Your notes and progress are safe. Try again shortly.",
        "offline": "No connection to NVIDIA. Check your internet connection and try again.",
        "request": "The model could not handle this request. Try a shorter or simpler question.",
        "reply": "The model's reply was not usable. Please try again.",
    }

    def __init__(self, kind, detail="", slow=False):
        super().__init__(self.MESSAGES[kind])
        self.kind = kind
        self.detail = re.sub(r"nvapi-[\w-]+", "nvapi-...", str(detail))[:400]  # it is shown on the screen: never with the key
        self.slow = slow  # True after a timeout: the student has waited long enough for this model


def _reason(exc):
    """The technical reason. NVIDIA explains itself in the body of the reply, which str(exc) leaves out."""
    body = getattr(exc, "body", None)
    if isinstance(body, dict):
        body = body.get("detail") or body.get("message") or body.get("title")
    text = str(exc) or repr(exc)
    return f"{text} - {body}" if body and str(body) not in text else text


def classify(exc):
    """Turn any API exception into a ModelError."""
    if isinstance(exc, ModelError):
        return exc
    status, text = getattr(exc, "status_code", None), _reason(exc)
    if isinstance(exc, openai.APITimeoutError):
        return ModelError("down", text, slow=True)
    if "DEGRADED" in text or status in (404, 408, 410):  # 404 and 410: retired, or not enabled for this account
        return ModelError("down", text)
    if status in (401, 402, 403):
        return ModelError("key", text)
    if status == 429:
        return ModelError("busy", text)
    if status:
        return ModelError("down" if status >= 500 else "request", text)
    if isinstance(exc, openai.APIConnectionError):
        return ModelError("offline", text)
    return ModelError("down", repr(exc))


def api_key(kind="LLM"):
    """One key per model: NVIDIA_LLM_API_KEY, NVIDIA_BACKUP_API_KEY, NVIDIA_EMBED_API_KEY. NVIDIA_API_KEY fills any gap."""
    return os.getenv(f"NVIDIA_{kind}_API_KEY") or os.getenv("NVIDIA_API_KEY")


def has_key(kind="LLM"):
    return bool(api_key(kind))


def client(kind="LLM"):
    key = api_key(kind)
    if not key:
        raise ModelError("key", f"NVIDIA_{kind}_API_KEY is not set")
    if not key.isascii():
        raise ModelError("key", "The key contains characters that no key has, perhaps curly quotes from a document")
    if kind not in _clients:
        _clients[kind] = openai.OpenAI(
            base_url=config.BASE_URL, api_key=key, max_retries=0, timeout=openai.Timeout(READ_TIMEOUT, connect=6.0)
        )
    return _clients[kind]


@contextmanager
def _slot():
    """At most four requests at a time. Gives up in the end, so a stuck request can never freeze the app."""
    if not _slots.acquire(timeout=SLOT_WAIT):
        raise ModelError("busy", "all request slots stayed in use")
    try:
        yield
    finally:
        _slots.release()


# ---------------------------------------------------------------- chat
def _attempts():
    """(model, seconds to wait first): the main model, one retry, then the backup model.

    A model that failed a moment ago goes last, so the next question does not wait for it again.
    """
    models = [m for m in dict.fromkeys([config.LLM_MODEL, config.LLM_BACKUP_MODEL]) if m]
    models.sort(key=lambda m: _resting.get(m, 0) > time.time())
    yield models[0], 0
    yield models[0], RETRY_WAIT
    for model in models[1:]:
        yield model, 0


def _open_stream(model, messages, temperature, max_tokens, **extra):
    return client("BACKUP" if model == config.LLM_BACKUP_MODEL else "LLM").chat.completions.create(
        model=model,
        messages=messages,
        temperature=config.LLM_TEMPERATURE if temperature is None else temperature,
        top_p=config.LLM_TOP_P,
        max_tokens=max_tokens or config.LLM_MAX_TOKENS,
        stream=True,
        extra_body={"chat_template_kwargs": {"enable_thinking": False}},  # first words in under a second
        **extra,
    )


class Reply:
    """Iterate over it to stream the text. Afterwards .text, .model and .cut_short are filled in.

    Retries and the backup model only apply until the first word arrives: nothing is ever shown twice.
    """

    def __init__(self, messages, temperature=None, max_tokens=None, **extra):
        self.messages, self.temperature, self.max_tokens, self.extra = messages, temperature, max_tokens, extra
        self.text, self.model, self.cut_short = "", None, False

    def __iter__(self):
        problem = ModelError("reply", "empty reply")
        for model, wait in _attempts():
            if wait and (problem.kind in ("request", "key") or problem.slow):
                continue  # asking the same model again cannot help, or would take as long again
            if wait:
                time.sleep(wait)
            self.text, self.cut_short = "", True  # until the model says that it has finished
            try:
                with _slot():
                    for chunk in _open_stream(model, self.messages, self.temperature, self.max_tokens, **self.extra):
                        choice = chunk.choices[0] if chunk.choices else None
                        if choice and choice.delta and choice.delta.content:
                            self.model = model
                            self.text += choice.delta.content
                            yield choice.delta.content
                        if choice and choice.finish_reason:
                            self.cut_short = choice.finish_reason == "length"
                if self.text.strip():
                    _resting.pop(model, None)
                    return
                problem = ModelError("reply", "empty reply")
            except Exception as exc:
                problem = classify(exc)
                if self.text.strip():  # it broke off half way: keep what the student has already read
                    return
                if problem is exc and problem.kind == "busy":  # no free slot: the same for every model
                    break
                if problem.kind == "down":
                    _resting[model] = time.time() + REST
        raise problem

    @property
    def used_backup(self):
        return bool(self.model) and self.model != config.LLM_MODEL


def chat(messages, **options):
    reply = Reply(messages, **options)
    for _ in reply:
        pass
    return reply.text


# LaTeX commands that start like a JSON escape: "\\times" must not turn into a tab and "imes".
# A model never means \b, \f or \r as an escape, but \n and \t before a letter can be a new line or a tab.
LATEX = re.compile(r"[bfr][a-z]|(?:nabla|neg|neq|not|notin|tanh?|tau|text(?:bf|it|rm|sf|tt)?|tfrac|theta|therefore|tilde|times"
                   r"|to|top|triangle)(?![a-z])")


def _repair_escapes(body):
    """Double the backslash of LaTeX that was not escaped. Escapes are read in pairs, so valid JSON is unchanged."""

    def fix(match):
        char, rest = match.group(1), body[match.start() + 1 : match.start() + 14]
        valid = char in '"\\/bfnrt' or re.match(r"u[0-9a-fA-F]{4}", rest)
        return match.group() if valid and not (char in "bfnrt" and LATEX.match(rest)) else "\\\\" + char

    return re.sub(r"\\(.)", fix, body, flags=re.S)


def parse_json(text):
    """Read a JSON object from a reply, even inside a code fence or with words around it."""
    text = re.sub(r"^\s*```(?:json)?|```\s*$", "", text.strip())
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        raise ValueError("no JSON object in the reply")
    body = _repair_escapes(text[start : end + 1])
    try:
        data = json.loads(body, strict=False)  # strict=False allows raw newlines in strings
    except json.JSONDecodeError:
        data = json.loads(body + "]}", strict=False)  # cut off inside a list: keep the items that are complete
    if not isinstance(data, dict):
        raise ValueError("the reply is not a JSON object")
    return data


def chat_json(messages, check=None, **options):
    """A JSON reply. `check` may raise ValueError to reject it. Asks once more before giving up."""
    problem = None
    for _ in range(2):
        text = chat(messages, response_format={"type": "json_object"}, **options)
        try:
            data = parse_json(text)
            return check(data) if check else data
        except (ValueError, KeyError, TypeError, AttributeError) as exc:
            problem = exc
    raise ModelError("reply", problem)


# ---------------------------------------------------------------- embeddings
_embed_shape = 0  # 0: with input_type, 1: without. Only moves on after a request that then succeeds.


def _embed_once(batch, kind, timeout):
    global _embed_shape
    shapes = [{"input_type": kind, "truncate": "END"}, {"truncate": "END"}]
    problem = None
    for i in range(_embed_shape, len(shapes)):
        try:
            with _slot():
                reply = client("EMBED").with_options(timeout=openai.Timeout(timeout, connect=5.0)).embeddings.create(
                    model=config.EMBED_MODEL, input=batch, encoding_format="float", extra_body=shapes[i]
                )
            _embed_shape = i
            return [d.embedding for d in sorted(reply.data, key=lambda d: d.index)]
        except Exception as exc:
            problem = classify(exc)
            if problem.kind != "request":  # an outage is not a reason to change the request
                break
    raise problem


def embed(texts, kind, timeout=20.0, batch=16):
    """kind is 'passage' for notes and 'query' for questions. Raises ModelError."""
    vectors = []
    for i in range(0, len(texts), batch):
        vectors += _embed_once(texts[i : i + batch], kind, timeout)
    return vectors
