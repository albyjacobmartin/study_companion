"""What the companion knows about the student: mastery, what to study next, card timing, the exam plan.

Plain arithmetic, no AI, so every number on the progress page can be explained.
"""
from dataclasses import dataclass, field
from datetime import datetime, time, timedelta
from math import ceil

DAY = 86400
NIGHT = 4  # a study day ends at 4 in the morning, so late evenings still count for the day before


def _study_day(moment):
    return (datetime.fromtimestamp(moment) - timedelta(hours=NIGHT)).date()


def _morning(day):
    return datetime.combine(day, time(NIGHT)).timestamp()


# ---------------------------------------------------------------- mastery
START, START_WEIGHT = 0.35, 1.5  # the assumption before any answer, and how many answers it is worth
OLDER = 0.8  # each new answer makes the earlier ones count a little less
HALF_LIFE = 21  # days after which a good result counts half, because knowledge fades
HINT_CREDIT = 0.75  # credit kept when the hint was used
RIGHT = 0.7  # an answer with at least this score counts as right
CARD_WEIGHT = 0.4  # a flashcard says less than a practice question
CARD_SCORE = {"again": 0.0, "hard": 0.5, "good": 0.9, "easy": 1.0}
CARDS_ONLY = 0.7  # flashcards alone cannot make a topic strong: that takes at least two practice answers

NOT_STARTED, WEAK, FAIR, STRONG = "Not started", "Needs work", "Getting there", "Strong"


@dataclass
class Mastery:
    value: float = 0.0  # 0 to 1
    level: str = NOT_STARTED
    answers: int = 0
    right: int = 0
    last: float = 0.0  # time of the last practice


def mastery(topics, attempts, reviews, now):
    """{topic id: Mastery}. A weighted average of results, pulled towards START until there are several."""
    results = {topic["id"]: [] for topic in topics}
    scores = {topic["id"]: [] for topic in topics}
    for a in attempts:
        if a["topic_id"] in results:
            results[a["topic_id"]].append((a["created"], a["score"] * (HINT_CREDIT if a["hint"] else 1), 1.0))
            scores[a["topic_id"]].append(a["score"])
    for r in reviews:
        if r["topic_id"] in results:
            results[r["topic_id"]].append((r["created"], CARD_SCORE[r["rating"]], CARD_WEIGHT))
    out = {}
    for topic_id, items in results.items():
        if not items:
            out[topic_id] = Mastery()
            continue
        items.sort(key=lambda item: item[0], reverse=True)  # newest first
        total, weights, newer = START * START_WEIGHT, START_WEIGHT, 0
        for when, score, weight in items:
            # Only good results fade. A wrong answer keeps counting until better ones follow: gaps do not close by waiting.
            fade = 0.5 ** (max(0, now - when) / DAY / HALF_LIFE) if score > START else 1
            counts = weight * OLDER**newer * fade
            total, weights, newer = total + counts * score, weights + counts, newer + weight
        answers = scores[topic_id]
        value = total / weights if len(answers) > 1 else min(CARDS_ONLY, total / weights)
        level = STRONG if value >= 0.72 else FAIR if value >= 0.5 else WEAK
        out[topic_id] = Mastery(value, level, len(answers), sum(s >= RIGHT for s in answers), items[0][0])
    return out


def next_topics(topics, known, sizes, now, count=3):
    """What to study next: [(topic, reason)]. Repair weak topics, then start new ones, then refresh the others."""
    biggest = max([sizes.get(t["id"], 1) for t in topics], default=1) or 1
    ranked = []
    for position, topic in enumerate(topics):
        m = known[topic["id"]]
        missed, days = m.answers - m.right, int((now - m.last) / DAY)
        need = 1 - m.value + 0.1 * sizes.get(topic["id"], 1) / biggest  # a longer topic is worth a little more
        if m.level == WEAK:
            group = 0
            if days >= 7 and 2 * missed < max(1, m.answers):
                reason = f"Last practised {days} days ago"
            elif missed:
                reason = f"You missed {missed} of {m.answers} questions" if m.answers > 1 else "You missed the first question"
            else:
                reason = "Only a little practice so far"
        elif m.level == NOT_STARTED:
            group, reason, need = 1, "Not started yet", -position  # in the order of the notes: later pages build on earlier ones
        elif days >= 7:
            group, reason = 2, f"Last practised {days} days ago"
        elif m.level == FAIR:
            group, reason = 3, "Nearly there: a few more questions"
        else:
            group, reason = 4, "Strong: try harder questions"
        ranked.append((group, -need, position, topic, reason))
    return [(topic, reason) for _, _, _, topic, reason in sorted(ranked, key=lambda r: r[:3])[:count]]


def question_level(m):
    """Difficulty 1 to 3 from mastery, so questions stay a little above what is already easy."""
    return {NOT_STARTED: 1, WEAK: 1, FAIR: 2, STRONG: 3}[m.level]


def describe(profile, topics, known, attempts=()):
    """The few lines about the student that go into a prompt."""
    lines = []
    level = profile.get("level", "Standard")
    if level == "Beginner":
        lines.append("- New to this subject: build up from the basics, use everyday comparisons, define every term.")
    elif level == "Advanced":
        lines.append("- Knows the basics well: be concise, go straight to the reasoning, edge cases and connections.")
    if profile.get("interests"):
        lines.append(f"- Interested in: {profile['interests'][:120]}. Use this for an example only when it fits naturally.")
    weak = [t["title"] for t in topics if known[t["id"]].level == WEAK][:3]
    strong = [t["title"] for t in topics if known[t["id"]].level == STRONG][:3]
    if weak:
        lines.append(f"- Finds these topics hard, so take smaller steps there: {'; '.join(weak)}.")
    if strong:
        lines.append(f"- Already strong in: {'; '.join(strong)}.")
    slips = [a["feedback"].get("mistake") for a in list(attempts)[-12:] if a["feedback"].get("mistake")]
    if slips:
        lines.append(f"- Recent misunderstanding to watch for: {slips[-1][:200]}")
    return "\n".join(lines)


# ---------------------------------------------------------------- flashcards
def last_review(now, exam):
    """The morning of the day before the exam, or None when the exam is tomorrow, today or over."""
    return _morning(exam - timedelta(days=1)) if exam and (exam - _study_day(now)).days > 1 else None


def next_review(card, rating, now, exam=None):
    """SM-2 spaced repetition: each success makes the gap longer, a lapse starts again.

    Cards are due from the morning, so one reviewed in the evening can be studied at any time on its next day.
    With an exam date, every card comes back at the latest on the day before the exam.
    """
    ease, interval, repetitions, lapses = card["ease"], card["interval"], card["repetitions"], card["lapses"]
    if rating == "again":
        return {"ease": max(1.3, round(ease - 0.2, 2)), "interval": 0, "repetitions": 0, "lapses": lapses + 1, "due": now + 600}
    good = max(3, interval * ease) if repetitions else 1
    if rating == "hard":
        interval, ease = max(1, interval * 1.2), max(1.3, ease - 0.15)
    elif rating == "good":
        interval = good
    else:
        interval, ease = max(4, good * 1.3), ease + 0.15
    today, last = _study_day(now), last_review(now, exam)
    interval = min(interval, 365, (_study_day(last) - today).days if last else 365)
    due = max(_morning(today + timedelta(days=max(1, round(interval)))), now + DAY / 4)
    return {"ease": round(ease, 2), "interval": round(interval, 1), "repetitions": repetitions + 1, "lapses": lapses, "due": due}


def wait_text(seconds):
    if seconds < 3600:
        return f"{max(1, round(seconds / 60))} min"
    days = max(1, ceil(seconds / DAY - 0.05))  # the margin covers the hour that summer time adds
    return "1 day" if days == 1 else f"{days} days" if days < 60 else f"{round(days / 30)} months"


def streak(times, today=None):
    """Days in a row with some practice, up to today (or yesterday, so nothing is lost before today's practice)."""
    today = today or _study_day(datetime.now().timestamp())
    days = {_study_day(t) for t in times}
    day = today if today in days else today - timedelta(days=1)
    count = 0
    while day in days:
        count, day = count + 1, day - timedelta(days=1)
    return count


# ---------------------------------------------------------------- exam plan
LEARN, REVIEW, MIXED, CARDS = "Learn", "Review", "Mixed practice", "Flashcards"
EFFORT = {NOT_STARTED: 1.0, WEAK: 0.8, FAIR: 0.5, STRONG: 0.0}  # share of the full study time a topic still needs
SHORTER = (1, 0.85, 0.7, 0.55, 0.4, 0)  # when time is short: the share of the study time kept, tried in this order
GAPS = (2, 5, 10, 20)  # days until the first, second, third and later reviews of a topic
BLOCK = 10  # minutes; the least that is worth planning for a topic


@dataclass
class Task:
    kind: str
    title: str
    minutes: int
    topic_id: int | None = None


@dataclass
class Plan:
    days: list = field(default_factory=list)  # [(date, [Task])]
    left_out: list = field(default_factory=list)  # titles that did not fit
    minutes_needed: int = 0  # per day, to fit everything in; 0 when nothing is left out


def study_plan(topics, known, sizes, today, exam, minutes):
    """Day by day until the exam: learn each topic, review it with growing gaps, finish with mixed practice.

    With plenty of time the topics are spread out. If time is short, every topic gets less of it. If even that is
    not enough, the topics with most to gain stay in and the rest are listed as left out.
    """
    total = (exam - today).days
    if total <= 0 or not topics:
        return Plan()
    minutes = max(BLOCK, minutes // 5 * 5)
    learn = [t for t, _ in next_topics(topics, known, sizes, _morning(today), len(topics)) if EFFORT[known[t["id"]].level]]
    left_out, needed = [], 0
    for share in SHORTER:
        if days := _fill(topics, learn, known, sizes, total, minutes, share):
            break
    else:
        _, room, learning = _frame(total, minutes)
        most_to_gain = sorted(learn, key=lambda t: -max(1, sizes.get(t["id"], 1)) * (1 - known[t["id"]].value))
        kept = {t["id"] for t in most_to_gain[: room // BLOCK * learning]}
        days = _fill(topics, [t for t in learn if t["id"] in kept], known, sizes, total, minutes, 0)
        left_out = [t["title"] for t in topics if t in learn and t["id"] not in kept]
        needed = ceil(len(learn) / learning) * BLOCK + 10
    return Plan([(today + timedelta(days=i), tasks) for i, tasks in enumerate(days)], left_out, needed)


def _frame(total, minutes):
    """Minutes a day for flashcards and for everything else, and on how many days new topics can start."""
    cards = 10 if minutes >= 30 else 5 if minutes >= BLOCK + 5 else 0
    practice_days = 0 if total < 3 else min(7, max(1, round(total * 0.15)))  # at the end
    return cards, minutes - cards, total - practice_days


def _fill(topics, learn, known, sizes, total, minutes, share):
    """The tasks of every day, or None if there is not enough time for all the topics in `learn`."""
    cards, room, learning = _frame(total, minutes)
    needs = {}
    for topic in learn:
        full = min(45, max(15, 10 + sizes.get(topic["id"], 0) / 100))
        needs[topic["id"]] = max(BLOCK, 5 * round(full * EFFORT[known[topic["id"]].level] * share / 5))
    queue, before = [], 0  # [(first possible day, topic, minutes, title, last part?)]
    for topic in learn:
        need = needs[topic["id"]]
        start = int(before / sum(needs.values()) * learning * 0.6)  # new topics end early enough to be reviewed
        before += need
        parts = ceil(need / room)  # a topic that is too long for one day is split
        for n in range(parts):
            part = max(BLOCK, 5 * (need // 5 // parts + (n < need // 5 % parts)))
            title = topic["title"] if parts == 1 else f"{topic['title']} (part {n + 1} of {parts})"
            queue.append((start, topic, part, title, n == parts - 1))
    queue.reverse()

    titles = {t["id"]: t["title"] for t in topics}
    strong = [t["id"] for t in topics if not EFFORT[known[t["id"]].level]]
    reviews = {topic_id: (1, n * learning // len(strong)) for n, topic_id in enumerate(strong)}  # {topic id: (reviews so far, day)}

    def review_later(topic_id, count, day):
        due = day + GAPS[min(count, len(GAPS) - 1)]
        if day < learning <= due and learning < total:
            due = learning + len(reviews) % (total - learning)  # once more in the last days
        reviews[topic_id] = (count, due)

    days = []
    for day in range(total):
        left, tasks = room, [Task(CARDS, "Cards that are due", cards)] if cards else []
        if day >= learning:
            if queue:
                return None
            tasks.append(Task(MIXED, "Questions on your weakest topics", min(left, 60)))
            left -= min(left, 60)
        while queue and queue[-1][0] <= day and queue[-1][2] <= left:
            _, topic, part, title, finished = queue.pop()
            tasks.append(Task(REVIEW if known[topic["id"]].level == FAIR else LEARN, title, part, topic["id"]))
            left -= part
            if finished:
                review_later(topic["id"], 0, day)
        waiting = sorted((count, due, topic_id) for topic_id, (count, due) in reviews.items() if due <= day)
        for count, _, topic_id in waiting[: left // BLOCK]:
            tasks.append(Task(REVIEW, titles[topic_id], BLOCK, topic_id))
            left -= BLOCK
            review_later(topic_id, count + 1, day)
        if day < learning and left >= BLOCK:
            tasks.append(Task(MIXED, "Questions chosen for you", min(left, 20)))
        days.append(tasks)
    return None if queue else days
