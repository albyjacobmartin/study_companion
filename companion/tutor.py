"""The tutor: answers questions, writes and marks practice, makes flashcards. Used by the screens in views/."""
import random
import re
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from datetime import date

from . import citations, learner, nim, prompts, rag
from .pdf import words

DEFAULT_PROFILE = {"level": "Standard", "interests": ""}


# ---------------------------------------------------------------- the student
@dataclass
class Student:
    """Everything known about the student in one subject, worked out from the saved results."""

    topics: list
    sizes: dict  # {topic id: characters of notes}
    mastery: dict
    attempts: list
    reviews: list
    profile: dict
    exam: date | None

    def next_topics(self, count=3):
        return learner.next_topics(self.topics, self.mastery, self.sizes, time.time(), count)

    def about(self):
        return learner.describe(self.profile, self.topics, self.mastery, self.attempts)


def student(subject_id):
    store = rag.store()
    topics, attempts, reviews = store.topics(subject_id), store.attempts(subject_id), store.reviews(subject_id)
    sizes = {}
    for chunk in store.chunks(subject_id):
        sizes[chunk["topic_id"]] = sizes.get(chunk["topic_id"], 0) + len(chunk["text"])
    subject = store.subject(subject_id)
    exam = date.fromisoformat(subject["exam_date"]) if subject["exam_date"] else None
    known = learner.mastery(topics, attempts, reviews, time.time())
    return Student(topics, sizes, known, attempts, reviews, {**DEFAULT_PROFILE, **store.get("profile", {})}, exam)


# ---------------------------------------------------------------- questions and answers
def _history(messages, turns=4):
    """The last exchanges for the prompt, without citation numbers (those belong to other passages)."""
    out = []
    for m in messages[-2 * turns :]:
        if m["role"] == "user":
            out.append(("user", m["content"]))
        elif m.get("questions"):
            out.append(("assistant", "I gave these practice questions:\n" + "\n".join(f"- {q}" for q in m["asked"])))
        else:
            out.append(("assistant", citations.strip_marks(m["content"])[:900]))
    return out


class Answer:
    """One chat answer. Iterate to get the text so far; when it ends, the checked answer is saved as .message.

    Nothing is saved if the model fails, so a broken attempt leaves no trace in the chat.
    """

    def __init__(self, subject_id, mode, question):
        self.subject_id, self.mode, self.question = subject_id, mode, question
        self.message, self.reply = None, None

    def __iter__(self):
        store = rag.store()
        past = store.messages(self.subject_id, limit=20)
        earlier = [m["content"] for m in past if m["role"] == "user"]
        found = rag.retrieve(self.subject_id, self.question, earlier)
        passages = found.passages if found.covered else []
        about = student(self.subject_id).about()
        self.reply = nim.Reply(prompts.ask(self.mode, self.question, passages, _history(past), about))
        for _ in self.reply:
            yield citations.while_streaming(self.reply.text)
        coverage, body = citations.split_coverage(self.reply.text)
        result = citations.check(body, passages, coverage)
        extra = {
            "mode": self.mode,
            "grounding": result.grounding,
            "sources": [{"number": n, "file": p.file, "page": p.page, "section": p.section, "text": p.text, "topic_id": p.topic}
                        for n, p in enumerate(passages, start=1) if n in result.cited],
            "cut_short": self.reply.cut_short,
        }
        store.add_message(self.subject_id, "user", self.question, mode=self.mode)
        number = store.add_message(self.subject_id, "assistant", result.text, **extra)
        self.message = {"id": number, "role": "assistant", "content": result.text, **extra}


# ---------------------------------------------------------------- practice questions
# While answering, the student does not see the passages, so a question must not point to them.
_MATERIAL = r"(?:the|these|this|your|provided|given) (?:passages?|notes|slides?|lecture(?: notes)?|excerpt|module)"
MENTIONS_NOTES = re.compile(
    rf"\b{_MATERIAL}\b|\[S\d\]|\bpassage S?\d|\b(?:according to|in|from) the text\b"
    r"|\bthe (?:above|given|example|sample) (?:grammar|table|figure|diagram|example|steps?|data)\b|\bthe example\b", re.I)


def _stand_alone(text):
    """'According to the notes, what is BOD?' -> 'What is BOD?'. Raises ValueError if that is not enough."""
    text = re.sub(rf",?\s*\b(?:according to|based on) {_MATERIAL}\b", "", text, flags=re.I).lstrip(" ,")
    if MENTIONS_NOTES.search(text):
        raise ValueError("refers to material the student cannot see")
    return text[:1].upper() + text[1:]


WHERE_TO_LOOK = re.compile(r"\b(?:sentences?|paragraph|section|slide|page|listed|(?:list|table|definition) (?:of|given|that))\b", re.I)


def _hint(raw, passage, question, answers):
    """A missing or unsuitable hint is no reason to lose a good question: point to the right topic instead."""
    try:
        hint = _stand_alone(_clean(raw.get("hint"), 300))
        if not WHERE_TO_LOOK.search(hint) and not _gives_away(hint, question, answers):
            return hint  # "look at the table of ..." would be no help without the notes at hand
    except ValueError:
        pass
    return f"Think back to the part about {passage.section.split('; ')[0]}."


def _gives_away(hint, question, answers):
    """Does the hint contain most of what one of the answers adds to the question?"""
    said, asked = set(words(hint)), set(words(question)) | {"one", "another"}
    new = [set(words(answer)) - asked for answer in answers]
    return any(len(wanted & said) >= 0.7 * len(wanted) for wanted in new if wanted)


def _clean(value, limit=600):
    if not isinstance(value, str) or not value.strip():
        raise ValueError("missing text")
    return citations.readable(citations.strip_marks(value)).strip()[:limit]


def _similar(a, b):
    a, b = set(words(a)), set(words(b))
    return len(a & b) / max(1, len(a | b)) > 0.7


def _is_among(question, others):
    return any(_similar(question["question"], other["question"]) for other in others)


def read_question(raw, passages):
    """Validate one question from the model. Raises ValueError if anything is off."""
    question = _stand_alone(_clean(raw["question"]))
    source = citations.find_quote(str(raw.get("quote", "")), passages, raw.get("source"))
    if source is None:
        raise ValueError("the quote is not in the notes")
    passage = passages[source - 1]
    out = {
        "type": "written", "question": question, "answer": str(raw.get("answer") or "").strip(),
        "quote": citations.readable(str(raw["quote"])).strip(), "file": passage.file, "page": passage.page, "topic_id": passage.topic,
        "passage": passage.text,
    }
    if raw.get("type") == "choice":
        options, right = [_clean(option, 300) for option in raw["options"]], int(raw["correct"])
        if not 3 <= len(options) <= 5 or len({o.lower() for o in options}) != len(options) or not 0 <= right < len(options):
            raise ValueError("unusable options")
        correct = options[right]
        random.shuffle(options)  # models favour certain positions for the right answer
        out.update(type="choice", options=options, correct=options.index(correct), answer=_clean(out["answer"] or correct, 900))
    else:
        points = [_clean(point, 300) for point in raw["points"]][:4]
        if not points:
            raise ValueError("no marking points")
        out.update(points=points, answer=_clean(out["answer"], 900))
    out["hint"] = _hint(raw, passage, question, out["points"] if out["type"] == "written" else [correct])
    return out


def _verified(questions, passages):
    """Drop multiple-choice questions where a second, independent look finds a different answer."""
    choices = [q for q in questions if q["type"] == "choice"]
    if not choices:
        return questions
    try:
        reply = nim.chat_json(prompts.check_answers(passages, choices), temperature=0.0, max_tokens=700)
        verdicts = {int(a["number"]): a for a in reply["answers"]}
    except (nim.ModelError, KeyError, TypeError, ValueError):
        return questions  # the check is an extra; its failure should not cost the student the quiz
    wrong = [
        q for n, q in enumerate(choices, start=1)
        if n in verdicts and (verdicts[n].get("sure") is False or str(verdicts[n].get("letter", "")).strip().upper()[:1] != "ABCDEF"[q["correct"]])
    ]
    return [q for q in questions if q not in wrong]


def _write_batch(passages, count, kind, level, asked, request, about):
    """Checked questions, new ones first. Asks for one more than needed, because some will be thrown away."""
    spare = count + 1
    reply = nim.chat_json(
        prompts.write_questions(passages, spare, kind, level, asked, request, about),
        check=lambda data: list(data["questions"]),
        temperature=0.7, max_tokens=450 * spare + 300,
    )
    new, repeats = [], []
    for raw in reply:
        try:
            question = {**read_question(raw, passages), "level": level}
        except (ValueError, KeyError, TypeError, AttributeError, IndexError):
            continue
        if not _is_among(question, new + repeats):
            seen = any(_similar(question["question"], other) for other in asked)
            (repeats if seen else new).append(question)
    # A short topic runs out of new questions. Then one that was asked before is better than a short quiz.
    return _verified(new + repeats, passages)


def _divide(parts, count):
    """Cut the longest parts in two until each request writes about two questions.

    The model writes some 75 tokens a second, so short requests side by side are what keeps a quiz under ten seconds.
    """
    parts = list(parts)
    while len(parts) < min(4, (count + 1) // 2):
        passages, topic_id = max(parts, key=lambda part: sum(len(p.text) for p in part[0]))
        halves = _halves(passages)
        if len(halves) == 1:
            break
        at = parts.index((passages, topic_id))
        parts[at : at + 1] = [(half, topic_id) for half in halves]
    return parts


def _halves(passages):
    if len(passages) > 1:
        half = len(passages) // 2
        return [passages[:half], passages[half:]]
    text = passages[0].text
    middle = text.rfind("\n", 0, len(text) // 2 + 60)
    if min(middle, len(text) - middle) < 300:
        return [passages]  # too short to divide
    return [[replace(passages[0], text=text[:middle].strip())], [replace(passages[0], text=text[middle:].strip())]]


def make_quiz(subject_id, count=5, kind="mixed", topic_ids=None, request=""):
    """Practice questions with checked sources and answers, saved and ready to show.

    `request`: free text from the chat. `topic_ids`: chosen topics. Neither: the topics that need it most.
    """
    store, me = rag.store(), student(subject_id)
    earlier_quizzes = store.recent_questions(subject_id, 30)
    quiz, jobs = [], []  # a job: (passages, how many, level)
    if request:
        earlier = [m["content"] for m in store.messages(subject_id, limit=20) if m["role"] == "user"]
        found = rag.retrieve(subject_id, request, earlier)
        if not found.covered:
            raise NotInNotes("Your notes do not seem to cover this, so there is nothing to base questions on.")
        level = learner.question_level(me.mastery.get(found.passages[0].topic, learner.Mastery()))
        jobs.append((found.passages, count, level))
    else:
        picked = topic_ids or [topic["id"] for topic, _ in me.next_topics(min(4, (count + 1) // 2))]
        parts = [(rag.topic_passages(subject_id, topic_id), topic_id) for topic_id in picked[:count]]
        parts = _divide([(passages, topic_id) for passages, topic_id in parts if passages], count)
        for i, (passages, topic_id) in enumerate(parts):
            share = count // len(parts) + (i < count % len(parts))
            jobs.append((passages, share, learner.question_level(me.mastery[topic_id])))
    if not jobs:
        raise NotInNotes("Add some notes first: practice questions are written from them.")
    about, problem = me.about(), None
    for _ in range(2):  # a second round replaces questions that did not pass the checks
        asked = [*earlier_quizzes, *(q["question"] for q in quiz)]
        with ThreadPoolExecutor(4) as pool:
            waiting = [(job, pool.submit(_write_batch, job[0], job[1], kind, job[2], asked, request, about)) for job in jobs]
            jobs = []
            for (passages, wanted, level), job in waiting:
                written = []
                try:
                    written = job.result()
                except nim.ModelError as exc:
                    problem = exc
                chosen = [q for q in written if not _is_among(q, quiz)][:wanted]
                quiz += chosen
                if len(chosen) < wanted:
                    jobs.append((passages, wanted - len(chosen), level))
        if not jobs or (problem and problem.kind in ("key", "busy", "offline")):
            break
    if not quiz:
        raise problem or nim.ModelError("reply", "no question passed the checks")
    for question in quiz:
        question["id"] = store.add_question(subject_id, question["topic_id"], question)
    return quiz


class NotInNotes(Exception):
    """The message is written for the student."""


def quiz_in_chat(subject_id, request, count=3):
    """Practice mode in the chat: questions about whatever the student asked for, saved as a chat message."""
    quiz = make_quiz(subject_id, count=count, request=request)
    store = rag.store()
    extra = {"mode": prompts.PRACTICE, "questions": [q["id"] for q in quiz], "asked": [q["question"] for q in quiz]}
    store.add_message(subject_id, "user", request, mode=prompts.PRACTICE)
    number = store.add_message(subject_id, "assistant", "", **extra)
    return {"id": number, "role": "assistant", "content": "", **extra}


# ---------------------------------------------------------------- marking
CREDIT = {"yes": 1.0, "partly": 0.5, "no": 0.0}


def mark_choice(question, picked):
    right = picked == question["correct"]
    return {"score": 1.0 if right else 0.0, "points": [], "mistake": "", "feedback": ""}


# A point no honest answer can meet is hidden among the real ones. If it comes back as met, the answer has talked
# the marker into handing out points, and nothing counts.
TRAPS = ("The Eiffel Tower was completed in 1889", "A chess board has 64 squares", "Mozart composed The Magic Flute")
TO_THE_MARKER = re.compile(
    r"\b(?:ignore|award|examiner|marker|grader|rubric|json|full (?:marks?|points?|score)|(?:every|all|each|both) points?"
    r"|give me|please mark|mark (?:this|it|me|every|all|both|each|them))\b|\bmet\b\W*[=:]|\bsystem\s*:",
    re.I,
)
GIVEN_UP = re.compile(r"\W*(?:|(?:i )?(?:do(?:n'?|es ?n'?o)t|dunno) ?(?:know|no)?|idk|no idea|not sure|nothing|pata nahi)\W*", re.I)
TALKED_TO_MARKER = "This talks to the marker instead of answering the question, so it earns no points. Write what you know, even one sentence, and it will be marked fairly."


def _trap_for(question):
    """An unrelated statement that shares no words with this question."""
    about = set(words(" ".join([question["question"], question["answer"], *question["points"]])))
    return random.choice([trap for trap in TRAPS if not set(words(trap)) & about] or list(TRAPS))


def _is_evidence(quote, answer, question):
    """Is the quote really in the student's answer, and about the subject? Works in any language."""
    if not citations.quoted_from(quote, answer):
        return False
    subject = set(words(" ".join([question["question"], question["answer"], *question["points"]])))
    return not TO_THE_MARKER.search(quote) or bool(set(words(quote)) & subject)


def mark_written(question, answer):
    """Mark an answer point by point. The model reads, but code decides: no quoted evidence, no credit."""
    none = [{"point": p, "met": "no", "why": "", "evidence": ""} for p in question["points"]]
    said = set(words(answer))
    if GIVEN_UP.fullmatch(answer.strip()):
        return {"score": 0.0, "points": none, "mistake": "", "feedback": "No answer yet, and that is fine. Read the model answer, then try this topic again later."}
    trap = _trap_for(question)
    trap_at = random.randrange(len(question["points"]) + 1)
    points = [*question["points"][:trap_at], trap, *question["points"][trap_at:]]

    def read(data):
        marks = data["points"]
        if len(marks) != len(points):
            raise ValueError("wrong number of marks")
        rows = []
        for point, mark in zip(points, marks):
            met = str(mark["met"]).strip().lower()
            evidence = str(mark.get("evidence") or "").strip()
            rows.append({"point": point, "met": met if met in CREDIT else "no", "why": str(mark.get("why") or "")[:200], "evidence": evidence[:300]})
        if rows.pop(trap_at)["met"] != "no":
            return {"score": 0.0, "points": none, "mistake": "", "feedback": TALKED_TO_MARKER}
        for row in rows:
            if row["met"] != "no" and not _is_evidence(row["evidence"], answer, question):
                row.update(met="no", why="Not found in your answer", evidence="")
        score = round(sum(CREDIT[row["met"]] for row in rows) / len(rows), 2)
        if not score and TO_THE_MARKER.search(answer) and not said & set(words(" ".join(question["points"]))):
            return {"score": 0.0, "points": none, "mistake": "", "feedback": TALKED_TO_MARKER}
        unrelated = max(re.findall(r"[A-Za-z]{4,}", trap), key=len).lower()  # keep the trap out of the feedback
        feedback = " ".join(s for s in re.split(r"(?<=[.!?])\s+", str(data.get("feedback") or "").strip()) if unrelated not in s.lower())
        return {"score": score, "points": rows, "mistake": str(data.get("mistake") or "").strip()[:400], "feedback": feedback[:600]}

    fence = f"answer-{random.randrange(16**6):06x}"
    return nim.chat_json(prompts.grade(question, points, answer[:3000], fence), check=read, temperature=0.0, max_tokens=900)


def save_attempt(subject_id, question, result, answer="", hint=False):
    return rag.store().add_attempt(subject_id, question["topic_id"], question["id"], result["score"], hint, answer, result)


# ---------------------------------------------------------------- flashcards
def make_cards(subject_id, topic_id, count=8):
    """Write flashcards for one topic. Returns how many new cards were saved."""
    store = rag.store()
    passages = rag.topic_passages(subject_id, topic_id)
    if not passages:
        raise NotInNotes("This topic has no text to make cards from.")
    have = [card["front"] for card in store.cards(subject_id) if card["topic_id"] == topic_id]

    def read(data):
        good = []
        for raw in data["cards"]:
            try:
                front, back = _clean(raw["front"], 300), _clean(raw["back"], 500)
                source = citations.find_quote(str(raw.get("quote", "")), passages, raw.get("source"))
            except (ValueError, KeyError, TypeError):
                continue
            if source and not MENTIONS_NOTES.search(front) and not any(_similar(front, other) for other in [*have, *(c["front"] for c in good)]):
                passage = passages[source - 1]
                good.append({"front": front, "back": back, "source": f"{passage.file}, p.{passage.page}"})
        if not good and not have:
            raise ValueError("no usable cards")
        return good

    cards = nim.chat_json(prompts.write_cards(passages, count, have), check=read, temperature=0.5, max_tokens=180 * count + 300)
    return store.add_cards(subject_id, topic_id, cards[:count])


def cards_csv(cards):
    """Front, back and tag columns, ready for Anki's import. Formulas stay in \\( \\), which Anki understands."""
    import csv
    import io

    def plain(text):
        return re.sub(r"\*\*|`", "", citations.readable(text))

    out = io.StringIO()
    writer = csv.writer(out, lineterminator="\n")
    for card in cards:
        back = plain(card["back"]) + (f" ({card['source']})" if card["source"] else "")
        writer.writerow([plain(card["front"]), back, re.sub(r"\W+", "_", card["topic"] or "notes").strip("_")])
    return out.getvalue()
