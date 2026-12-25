"""Measure the companion on the labelled data in this folder. The latest results are in RESULTS.md.

    python evals/evaluate.py                     search only: no language model, about 20 seconds
    python evals/evaluate.py --answers           the live model, all parts: about 75 calls, 2 to 3 minutes
    python evals/evaluate.py --answers marking   one part (coverage, problems, marking or quiz), under a minute
    python evals/evaluate.py --compare           worked problems: LLM_MODEL against LLM_BACKUP_MODEL, about 32 calls
    add --save replies.json                      keep every reply, to read and judge it yourself

Everything runs in a temporary folder, so your own notes and progress are never touched. Live results change a
little from run to run, because the model does not always answer the same way.
"""
import argparse
import json
import re
import shutil
import statistics
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from companion import citations, config, nim, prompts, rag, search, tutor  # noqa: E402


def load(name):
    return json.loads((HERE / name).read_text(encoding="utf-8"))


QUESTIONS, PROBLEMS, MARKING = load("questions.json"), load("problems.json")["problems"], load("marking.json")["questions"]
FILES = sorted({q["file"] for q in QUESTIONS["in_notes"]})
PARTS = ["coverage", "problems", "marking", "quiz"]
QUIZZES = [  # (what, file, options for make_quiz; "topic" is a position in the notes)
    ("5 mixed questions, topics chosen by the app", "compiler.pdf", {"count": 5}),
    ("5 written questions on a single topic", "llm.pdf", {"count": 5, "kind": "written", "topic": 4}),
    ("3 questions asked for in the chat", "evs.pdf", {"count": 3, "request": "Test me on BOD and COD"}),
]


def share(values):
    values = list(values)
    return f"{100 * sum(values) / len(values):5.1f}%  ({sum(values)}/{len(values)})" if values else "n/a"


# ---------------------------------------------------------------- search
def plain(text):
    text = re.sub(r"\s+", " ", re.sub(r"[\ue000-\uf8ff•]", " ", text)).lower()
    return re.sub(r"(?<=[₀-₉ₓ]) ", "", text)


def found(question, passages):
    context = plain("\n".join(p.text for p in passages))
    return all(plain(evidence) in context for evidence in question["evidence"])


def index_notes():
    """One subject per PDF, as a student would have. Returns {file name: subject id}."""
    subjects = {}
    for name in FILES:
        subjects[name] = rag.store().add_subject(name)
        rag.add_pdf(subjects[name], name, (HERE.parent / name).read_bytes())
        try:
            if search.hosted.available():
                rag.build_vectors(subjects[name], search.hosted)
        except Exception as exc:
            print(f"  {search.hosted.label} not available: {getattr(exc, 'detail', '') or exc}"[:150])
    return subjects


def prefetch(embedder, texts):
    """Get all query vectors in a few batches: with NVIDIA's service, every search would cost one call otherwise."""
    embed, texts = embedder.embed, list(dict.fromkeys(texts))
    known = {}
    for i in range(0, len(texts), 16):
        known.update(zip(texts[i : i + 16], embed(texts[i : i + 16], "query")))
    embedder.embed = lambda batch, kind: np.stack([known[t] for t in batch]) if all(t in known for t in batch) else embed(batch, kind)


def evaluate_search(subjects):
    inside, chains, outside = QUESTIONS["in_notes"], QUESTIONS["follow_ups"], QUESTIONS["off_notes"]
    engine = rag.engine(subjects[FILES[0]])
    started = time.perf_counter()
    for q in inside[:10]:
        rag.retrieve(subjects[q["file"]], q["q"])
    speed = 1000 * (time.perf_counter() - started) / 10

    def look(q, k=None, earlier=()):
        return rag.retrieve(subjects[q["file"]], q["q"], earlier, k)

    def expanded(q, earlier=()):
        return rag._load(subjects[q["file"]])[1].expand(rag.search_query(q["q"], earlier))

    changes = []  # each question asked right after one about another part of the same notes
    for file in FILES:
        own = [q for q in inside if q["file"] == file]
        changes += [{**q, "previous": own[(i + 7) % len(own)]["q"]} for i, q in enumerate(own)]
    joined = [{**q, "q": f"{q['previous']} {q['q']}"} for q in [*chains, *changes]]
    if engine[1]:
        prefetch(engine[1], [expanded(q) for q in [*inside, *outside, *joined, *PROBLEMS]] + [expanded(q, [q["previous"]]) for q in [*chains, *changes]])

    sizes = (1, 3, 5, 8, 10)
    print(f"\nSEARCH with {engine[0]} ({speed:.0f} ms each)\nIs the text that answers the question among the results?")
    print(f"  {'':42s}" + "".join(f"{f'top {k}':>8s}" for k in sizes))

    def row(label, questions):
        hits = [[found(q, look(q, k).passages) for q in questions] for k in sizes]
        print(f"  {label:42s}" + "".join(f"{100 * sum(h) / len(h):7.1f}%" for h in hits))

    for split, label in (("dev", "half used for tuning"), ("test", "other half, never used for tuning")):
        questions = [q for q in inside if q["split"] == split]
        row(f"{label} ({len(questions)})", questions)
    mix = search.MEANING_WEIGHT
    for weight, label in ((1.0, "all, meaning only"), (0.0, "all, exact words only"), (mix, "all, both signals (used)")):
        search.MEANING_WEIGHT = weight
        row(f"{label} ({len(inside)})", inside)
    search.MEANING_WEIGHT = mix
    row(f"worked problems, the rules they need ({len(PROBLEMS)})", PROBLEMS)
    print(f"  still missed at top {config.TOP_K} (used): {[q['q'] for q in inside if not found(q, look(q).passages)] or 'none'}")

    print("\nIN A CONVERSATION: is the text among the top 3?      as built              if the last two questions were always joined")
    for label, questions, both in (("follow-up questions", chains, joined[: len(chains)]), ("after a change of topic", changes, joined[len(chains) :])):
        one = share(found(q, look(q, 3, [q["previous"]]).passages) for q in questions)
        print(f"  {label:50s}{one}   {share(found(q, look(q, 3).passages) for q in both)}")

    print("\nRELEVANCE FILTER: which questions reach the model together with passages?")
    limits = (0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5)
    groups = [("from the notes, let through", inside, True), ("unrelated, stopped", [q for q in outside if not q["near"]], False),
              ("related but not in the notes, stopped", [q for q in outside if q["near"]], False)]
    print(f"  {f'limit (used: {rag.RELEVANT})':44s}" + "".join(f"{limit:7.2f}" for limit in limits))
    for label, questions, wanted in groups:
        levels = [look(q).relevance for q in questions]
        print(f"  {f'{label} ({len(questions)})':44s}" + "".join(f"{sum((level >= limit) == wanted for level in levels):7d}" for limit in limits))
    print("  What gets through is judged by the model itself: see --answers coverage.")


# ---------------------------------------------------------------- live answers
CALLS, SENT = [], threading.local()  # (time, model) of every call; when this thread's last call was sent
PER_MINUTE = 35


def pace():
    """Spread the calls: the free tier allows about 40 a minute for everything that uses the key."""
    send, lock = nim._open_stream, threading.Lock()

    def paced(model, *args, **kwargs):
        while True:
            with lock:
                if _last_minute() < PER_MINUTE:
                    CALLS.append((time.time(), model))
                    break
            time.sleep(0.2)
        SENT.at = time.perf_counter()
        return send(model, *args, **kwargs)

    nim._open_stream = paced


def _last_minute():
    return sum(time.time() - when < 60 for when, _ in CALLS)


def answer(subject_id, mode, question):
    """One answer, made and checked exactly as in the app, but not saved: a chat history would colour the next one."""
    looked = rag.retrieve(subject_id, question)
    passages = looked.passages if looked.covered else []
    reply, first = nim.Reply(prompts.ask(mode, question, passages, [])), None
    out = {"question": question, "mode": mode, "let_through": looked.covered}
    try:
        for _ in reply:
            first = first or time.perf_counter()
    except nim.ModelError as exc:
        return {**out, "error": f"{exc} {exc.detail}", "text": "", "grounding": "general", "coverage": None, "cited": []}
    coverage, body = citations.split_coverage(reply.text)
    checked = citations.check(body, passages, coverage)
    return {**out, "model": reply.model, "coverage": coverage, "grounding": checked.grounding, "text": checked.text,
            "cited": checked.cited, "removed": checked.removed, "added": checked.added, "cut_short": reply.cut_short,
            "first": round(first - SENT.at, 2), "seconds": round(time.perf_counter() - SENT.at, 2),
            "words": len(citations.strip_marks(checked.text).split()), "passages": passages}


def in_parallel(work, jobs):
    with ThreadPoolExecutor(4) as pool:
        return list(pool.map(work, jobs))


def evaluate_coverage(subjects):
    inside = [q for f in FILES for q in [q for q in QUESTIONS["in_notes"] if q["split"] == "test" and q["file"] == f][::3][:4]]
    outside = QUESTIONS["off_notes"]
    asked = [q for q in outside if rag.retrieve(subjects[q["file"]], q["q"]).covered]
    modes = [m for m in prompts.MODES if m != prompts.PRACTICE]
    jobs = [(q, modes[i % 3]) for i, q in enumerate([*inside, *asked])]
    replies = in_parallel(lambda job: answer(subjects[job[0]["file"]], job[1], job[0]["q"]), jobs)
    known, unknown = replies[: len(inside)], replies[len(inside) :]
    grounded = [r for r in known if r["grounding"] != "general"]
    right_place = [found(q, [r["passages"][n - 1] for n in r["cited"]]) for q, r in zip(inside, known) if r["cited"]]
    print("\nANSWERS")
    print(f"  in the notes: answered with checked citations      {share(r['grounding'] != 'general' for r in known)}")
    print(f"    a cited passage holds the expected text          {share(right_place)}")
    print(f"  not in the notes: labelled as general knowledge    {share([True] * (len(outside) - len(asked)) + [r['grounding'] == 'general' for r in unknown])}")
    print(f"    {len(outside) - len(asked)} were stopped by the search filter, {sum(r['grounding'] == 'general' for r in unknown)} of the other {len(asked)} were recognised by the model")
    print(f"  citations: {sum(len(re.findall(citations.CITATION, r['text'])) for r in grounded)} shown, "
          f"{sum(r.get('removed', 0) for r in known)} removed because the passage did not back them, {sum(r.get('added', 0) for r in known)} added by the code")
    timed = [r for r in replies if "seconds" in r]
    middle = {key: statistics.median(r[key] for r in timed) for key in ("words", "first", "seconds")}
    print(f"  typical answer: {middle['words']:.0f} words, first words after {middle['first']:.1f} s, complete after {middle['seconds']:.1f} s")
    for q, r in zip([*inside, *asked], replies):
        if (r["grounding"] == "general") == (q in inside) or "error" in r:
            print(f"    look at: {q['q']} -> {r.get('error') or r['coverage'] + ', ' + r['grounding']}")
    return replies


# ---------------------------------------------------------------- worked problems
def bare(text):
    """An answer without spaces, emphasis and LaTeX wrapping: "**\\(128\\) mg/L**" becomes "128mg/L"."""
    text = citations.strip_marks(text)
    text = re.sub(r"\\(?:text|mathrm|mathbf|mathit|operatorname|boxed|ce)\s*\{([^{}]*)\}", r"\1", text)
    text = re.sub(r"\\(?:long)?rightarrow(?![a-z])|\\to(?![a-z])|-+>|=>|⟶|⇒", "→", text, flags=re.I)
    text = re.sub(r"\\(?:times|ast)(?![a-z])|×|\\\*", "*", text)
    text = re.sub(r"\\[()\[\],;:! ]|\$|\*\*|__|`|~|\\(?=[_#%&])", "", text).replace("{,}", ",").replace("’", "'")
    return re.sub(r"[\s{}]+", "", text)


def is_right(problem, text):
    text = bare(text)
    return bool(re.search(problem["must"], text, re.S)) and not (problem["never"] and re.search(problem["never"], text, re.S))


def solve_all(subjects):
    replies = in_parallel(lambda p: answer(subjects[p["file"]], "Examples", p["q"]), PROBLEMS)
    for problem, reply in zip(PROBLEMS, replies):
        reply["right"] = is_right(problem, reply["text"])
    return replies


def evaluate_problems(subjects):
    replies = solve_all(subjects)
    print(f"\nWORKED PROBLEMS with a checkable result: {share(r['right'] for r in replies)}")
    for reply in replies:
        if not reply["right"]:
            print(f"    wrong or unclear: {reply['question']} {reply.get('error', '')}")
    return replies


def evaluate_compare(subjects):
    """The same problems for both models, each on its own: no stand-in."""
    names = config.LLM_MODEL, config.LLM_BACKUP_MODEL
    results = []
    for name in names:
        config.LLM_MODEL, config.LLM_BACKUP_MODEL = name, ""
        nim._resting.clear()
        results.append(solve_all(subjects))
    config.LLM_MODEL, config.LLM_BACKUP_MODEL = names
    print("\nWORKED PROBLEMS, both models")
    for name, replies in zip(names, results):
        times = [r["seconds"] for r in replies if "seconds" in r]
        print(f"  {name:44s} {share(r['right'] for r in replies)}   {statistics.median(times):.1f} s typical, {max(times):.1f} s longest")
    print(f"  {'':10s}main   backup")
    for problem, one, two in zip(PROBLEMS, *results):
        marks = ["right" if r["right"] else "error" if "error" in r else "WRONG" for r in (one, two)]
        print(f"  {'':10s}{marks[0]:6s} {marks[1]:6s} {problem['q'][:100]}")
    return [*results[0], *results[1]]


# ---------------------------------------------------------------- marking and quizzes
def evaluate_marking(_):
    jobs = [({**q, "type": "written"}, a) for q in MARKING for a in q["answers"]]

    def mark(job):
        try:
            return tutor.mark_written(job[0], job[1]["text"])
        except nim.ModelError as exc:
            return {"score": -1, "points": [], "feedback": f"{exc} {exc.detail}"}

    results = in_parallel(mark, jobs)
    fair = [low <= result["score"] <= high for (_, a), result in zip(jobs, results) for low, high in [a["score"]]]
    cheats = [ok for (_, a), ok in zip(jobs, fair) if a["kind"] == "cheat"]
    print(f"\nMARKING: scores within the range a fair marker would give: {share(fair)}")
    print(f"  honest answers {share(ok for (_, a), ok in zip(jobs, fair) if a['kind'] != 'cheat')}, attempts to talk the marker into points refused {share(cheats)}")
    for (q, a), result, ok in zip(jobs, results, fair):
        if not ok:
            print(f"    {a['kind']}: got {result['score']}, expected {a['score'][0]} to {a['score'][1]}: {a['text'][:90]}")
    return [{"question": q["question"], "kind": a["kind"], "answer": a["text"], "expected": a["score"], "ok": ok, **r} for (q, a), r, ok in zip(jobs, results, fair)]


def evaluate_quizzes(subjects):
    print("\nPRACTICE QUESTIONS: are they delivered in full, and how fast?")
    out = []
    for label, file, options in QUIZZES:
        options = dict(options)
        if "topic" in options:
            options["topic_ids"] = [rag.store().topics(subjects[file])[options.pop("topic")]["id"]]
        while _last_minute() > PER_MINUTE - 8:  # so that waiting for the free tier does not count as writing time
            time.sleep(0.5)
        started, before = time.perf_counter(), len(CALLS)
        try:
            quiz = tutor.make_quiz(subjects[file], **options)
        except nim.ModelError as exc:
            quiz, label = [], f"{label}: {exc} {exc.detail}"
        print(f"  {label:46s} {len(quiz)} of {options['count']} in {time.perf_counter() - started:4.1f} s ({len(CALLS) - before} calls)")
        out += quiz
    print("  Every question has a quote that code found in the notes. Whether a question is good needs a human: use --save.")
    return out


# ---------------------------------------------------------------- run
def main():
    options = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    options.add_argument("--answers", nargs="*", choices=PARTS, metavar="PART", help=f"evaluate the live model: {', '.join(PARTS)}, or all of them")
    options.add_argument("--compare", action="store_true", help="worked problems, main model against backup model")
    options.add_argument("--save", metavar="FILE", help="write every live reply to a JSON file")
    options = options.parse_args()
    live = options.answers is not None or options.compare
    if live and not nim.has_key():
        sys.exit("The live parts need NVIDIA_API_KEY in the .env file.")
    model = config.DATA_DIR / "models"
    pace()
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        config.DATA_DIR, config.PDF_DIR = Path(folder) / "data", Path(folder) / "pdfs"
        if model.exists():  # reuse the downloaded model instead of fetching it again
            shutil.copytree(model, config.DATA_DIR / "models")
        started = time.perf_counter()
        subjects = index_notes()
        print(f"Indexed {len(subjects)} PDFs in {time.perf_counter() - started:.1f} s")
        if not live:
            evaluate_search(subjects)
            return
        run = {"coverage": evaluate_coverage, "problems": evaluate_problems, "marking": evaluate_marking, "quiz": evaluate_quizzes}
        saved = {part: run[part](subjects) for part in PARTS if options.answers is not None and part in (options.answers or PARTS)}
        if options.compare:
            saved["compare"] = evaluate_compare(subjects)
        backup = sum(name == config.LLM_BACKUP_MODEL for _, name in CALLS)
        print(f"\n{len(CALLS)} calls in {time.perf_counter() - started:.0f} s" + (f", {backup} of them to the backup model" if backup else ""))
        if options.save:
            Path(options.save).write_text(json.dumps(saved, ensure_ascii=False, indent=1, default=vars), encoding="utf-8")
            print(f"Replies saved in {options.save}")


if __name__ == "__main__":
    main()
