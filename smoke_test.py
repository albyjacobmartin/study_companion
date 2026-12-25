"""Quick check against the real services. Run it with your own notes:

    python smoke_test.py notes1.pdf notes2.pdf
"""
import sys
import time

import streamlit  # noqa: F401  (checks that it is installed)

from companion import config, nim, search
from companion.pdf import read_pdf

failed = False


def check(name, test, needed=True):
    global failed
    start = time.time()
    try:
        print(f"  PASS  {name}: {test()} ({time.time() - start:.1f} s)")
    except Exception as exc:
        failed = failed or needed
        print(f"  {'FAIL' if needed else 'down'}  {name}: {exc}")


def answers(model, kind):
    config.LLM_MODEL, config.LLM_BACKUP_MODEL = (model, "") if kind == "LLM" else ("", model)
    reply = nim.Reply([{"role": "user", "content": "Say hello in five words."}], max_tokens=50)
    return f"{''.join(reply).strip()!r} from {model}"


def notes(path):
    with open(path, "rb") as file:
        found = read_pdf(file.read(), path)
    return f"{len(found.topics)} topics, {len(found.chunks)} passages, pages without text: {found.unreadable or 'none'}"


main, backup = config.LLM_MODEL, config.LLM_BACKUP_MODEL
check("main model   (NVIDIA_LLM_API_KEY)", lambda: answers(main, "LLM"))
check("backup model (NVIDIA_BACKUP_API_KEY)", lambda: answers(backup, "BACKUP"), needed=False)
# Not needed: without it the app searches by keywords.
check("search model (NVIDIA_EMBED_API_KEY)", lambda: f"vector of {search.hosted.embed(['voltage'], 'query').shape[1]}", needed=False)
for path in sys.argv[1:]:
    check(path, lambda: notes(path))
sys.exit(failed)
