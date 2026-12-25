"""The arithmetic behind the progress page: mastery, what to study next, card timing, streaks and the exam plan."""
import time
import unittest
from datetime import date, datetime, timedelta

from companion import learner
from companion.learner import CARDS, FAIR, LEARN, MIXED, NOT_STARTED, REVIEW, STRONG, WEAK, Mastery

DAY = 86400
NOW = datetime(2027, 3, 10, 18, 0).timestamp()
OHM = {"id": 1, "title": "Ohm's Law"}


def practised(*scores, days_ago=0.0, hint=0, topic_id=1):
    """Practice answers, the oldest first, a minute apart."""
    return [{"topic_id": topic_id, "created": NOW - days_ago * DAY - 60 * (len(scores) - i), "score": s, "hint": hint} for i, s in enumerate(scores)]


def reviewed(*ratings, topic_id=1):
    return [{"topic_id": topic_id, "created": NOW - 60 * (len(ratings) - i), "rating": r} for i, r in enumerate(ratings)]


def mastery(attempts=(), reviews=(), now=NOW):
    return learner.mastery([OHM], attempts, reviews, now)[1]


class MasteryTest(unittest.TestCase):
    def test_nothing_answered_yet(self):
        self.assertEqual(mastery(), Mastery(0.0, NOT_STARTED, 0, 0, 0.0))

    def test_right_answers_raise_it_and_wrong_ones_lower_it(self):
        rising = [mastery(practised(*[1] * n)).value for n in range(1, 8)]
        falling = [mastery(practised(*[1] * 5, *[0] * n)).value for n in range(6)]
        self.assertEqual(rising, sorted(set(rising)))
        self.assertEqual(falling, sorted(set(falling), reverse=True))
        self.assertLess(rising[-1], 1)
        self.assertGreater(falling[-1], 0)
        self.assertGreater(mastery(practised(0.8)).value, mastery(practised(0.4)).value)

    def test_levels(self):
        self.assertEqual(mastery(practised(0)).level, WEAK)
        self.assertEqual(mastery(practised(1)).level, FAIR)
        self.assertEqual(mastery(practised(1, 1)).level, FAIR)
        self.assertEqual(mastery(practised(1, 1, 1)).level, STRONG)
        self.assertEqual(mastery(practised(1, 1, 1, 0)).level, FAIR)
        self.assertEqual(mastery(practised(1, 1, 1, 0, 0)).level, WEAK)

    def test_strong_is_not_lost_after_a_day_or_two(self):
        self.assertEqual(mastery(practised(1, 1, 1, days_ago=3)).level, STRONG)

    def test_recent_answers_count_more(self):
        self.assertGreater(mastery(practised(0, 0, 1, 1)).value, mastery(practised(1, 1, 0, 0)).value + 0.05)

    def test_the_order_of_the_records_does_not_matter(self):
        answers = practised(0, 1, 0, 1)
        self.assertEqual(mastery(answers[::-1]), mastery(answers))

    def test_a_hint_counts_less_but_the_answer_is_still_right(self):
        alone, helped, wrong = mastery(practised(1, 1)), mastery(practised(1, 1, hint=1)), mastery(practised(0, 0))
        self.assertGreater(alone.value, helped.value)
        self.assertGreater(helped.value, wrong.value)
        self.assertEqual((helped.answers, helped.right), (2, 2))
        self.assertEqual(mastery(practised(0.9, hint=1)).right, 1)

    def test_it_fades_with_time(self):
        fading = [mastery(practised(1, 1, 1, 1), now=NOW + days * DAY).value for days in (0, 7, 30, 90)]
        self.assertEqual(fading, sorted(set(fading), reverse=True))
        self.assertEqual(mastery(practised(1, 1, 1, 1), now=NOW + 60 * DAY).level, WEAK)

    def test_waiting_never_improves_it(self):
        for scores in [(0, 0, 0), (1, 0, 0), (0, 1), (0.5, 0.2, 1, 0), (0.4,)]:
            values = [mastery(practised(*scores), now=NOW + days * DAY).value for days in (0, 1, 10, 50, 200, 1000)]
            self.assertEqual(values, sorted(values, reverse=True), scores)

    def test_flashcards_count_less_than_questions(self):
        self.assertGreater(mastery(practised(1)).value, mastery(reviews=reviewed("easy")).value)
        self.assertGreater(mastery(reviews=reviewed("good", "good")).value, mastery(reviews=reviewed("good", "again")).value)
        both = mastery(practised(1, 1), reviewed("good"))
        self.assertEqual((both.answers, both.last), (2, NOW - 60))

    def test_flashcards_alone_never_make_a_topic_strong(self):
        self.assertEqual(mastery(reviews=reviewed(*["easy"] * 40)).level, FAIR)
        self.assertEqual(mastery(practised(1), reviewed(*["easy"] * 40)).level, FAIR)
        self.assertEqual(mastery(practised(1, 1), reviewed(*["easy"] * 40)).level, STRONG)

    def test_a_round_of_flashcards_does_not_wipe_out_practice_answers(self):
        cards = reviewed(*["good"] * 10)
        right, wrong = (mastery(practised(*[score] * 5, days_ago=1), cards).value for score in (1, 0))
        self.assertGreater(right - wrong, 0.2)

    def test_results_of_removed_topics_are_ignored(self):
        self.assertEqual(mastery(practised(1, topic_id=None) + practised(1, topic_id=99), reviewed("good", topic_id=None)).level, NOT_STARTED)

    def test_a_clock_that_was_set_back(self):
        self.assertAlmostEqual(mastery(practised(1, 1, days_ago=-40)).value, mastery(practised(1, 1)).value, 3)


class NextTopicsTest(unittest.TestCase):
    def suggest(self, *known, sizes=None, count=99):
        topics = [{"id": i, "title": f"T{i + 1}"} for i in range(len(known))]
        return [(t["title"], why) for t, why in learner.next_topics(topics, dict(enumerate(known)), sizes or {}, NOW, count)]

    def test_a_new_student_starts_at_the_beginning(self):
        found = self.suggest(*[Mastery()] * 5, sizes={0: 300, 1: 400, 2: 9000, 3: 9000, 4: 100}, count=3)
        self.assertEqual(found, [("T1", "Not started yet"), ("T2", "Not started yet"), ("T3", "Not started yet")])

    def test_the_order_of_the_groups(self):
        strong, nearly = Mastery(0.85, STRONG, 6, 6, NOW), Mastery(0.6, FAIR, 3, 2, NOW)
        old, weak = Mastery(0.7, FAIR, 3, 3, NOW - 9 * DAY), Mastery(0.3, WEAK, 3, 1, NOW)
        self.assertEqual(self.suggest(strong, nearly, old, Mastery(), weak), [
            ("T5", "You missed 2 of 3 questions"),
            ("T4", "Not started yet"),
            ("T3", "Last practised 9 days ago"),
            ("T2", "Nearly there: a few more questions"),
            ("T1", "Strong: try harder questions"),
        ])

    def test_the_weakest_comes_first_and_the_longer_one_of_two_equals(self):
        weak, weaker = Mastery(0.45, WEAK, 4, 2, NOW), Mastery(0.2, WEAK, 4, 1, NOW)
        self.assertEqual([t for t, _ in self.suggest(weak, weaker, weak, sizes={0: 100, 1: 100, 2: 900})], ["T2", "T3", "T1"])

    def test_the_reason_is_the_true_one(self):
        def reason(*args):
            return self.suggest(Mastery(*args))[0][1]

        self.assertEqual(reason(0.2, WEAK, 1, 0, NOW), "You missed the first question")
        self.assertEqual(reason(0.4, WEAK, 2, 2, NOW - 60 * DAY), "Last practised 60 days ago")
        self.assertEqual(reason(0.45, WEAK, 12, 10, NOW - 60 * DAY), "Last practised 60 days ago")
        self.assertEqual(reason(0.2, WEAK, 4, 1, NOW - 60 * DAY), "You missed 3 of 4 questions")
        self.assertEqual(reason(0.3, WEAK, 0, 0, NOW), "Only a little practice so far")

    def test_nothing_to_suggest(self):
        self.assertEqual(self.suggest(), [])

    def test_harder_questions_as_the_topic_gets_stronger(self):
        self.assertEqual([learner.question_level(Mastery(level=level)) for level in (NOT_STARTED, WEAK, FAIR, STRONG)], [1, 1, 2, 3])


class DescribeTest(unittest.TestCase):
    def describe(self, profile=None, level=NOT_STARTED, attempts=()):
        return learner.describe(profile or {}, [OHM], {1: Mastery(0.5, level)}, attempts)

    def test_nothing_to_say_about_a_new_student(self):
        self.assertEqual(self.describe(), "")

    def test_what_the_prompt_is_told(self):
        self.assertIn("basics", self.describe({"level": "Beginner"}))
        self.assertIn("concise", self.describe({"level": "Advanced"}))
        self.assertIn("cricket", self.describe({"interests": "cricket"}))
        self.assertIn("hard", self.describe(level=WEAK))
        self.assertIn("strong in: Ohm's Law", self.describe(level=STRONG))

    def test_only_the_latest_misunderstanding(self):
        attempts = [{"feedback": {"mistake": "Mixes up current and voltage"}}, {"feedback": {}}, {"feedback": {"mistake": "Forgets the unit"}}, {"feedback": {}}]
        text = self.describe(attempts=attempts)
        self.assertIn("Forgets the unit", text)
        self.assertNotIn("Mixes up", text)


def moment(day, hour, minute=0):
    return datetime(2027, 3, day, hour, minute).timestamp()


class CardTest(unittest.TestCase):
    NEW = {"ease": 2.5, "interval": 0, "repetitions": 0, "lapses": 0}

    def rate(self, card, *ratings, now=NOW, exam=None):
        """Rate a card several times, each time on the day it comes back."""
        for rating in ratings:
            card = learner.next_review(card, rating, now, exam)
            now = max(now, card["due"])
        return card

    def test_the_gaps_grow(self):
        gaps = [self.rate(self.NEW, *["good"] * n)["interval"] for n in range(1, 6)]
        self.assertEqual(gaps[:3], [1, 3, 7.5])
        self.assertEqual(gaps, sorted(set(gaps)))

    def test_forgetting_starts_again(self):
        card = self.rate(self.NEW, "good", "good", "good")
        again = learner.next_review(card, "again", NOW)
        self.assertEqual((again["interval"], again["repetitions"], again["lapses"], again["due"]), (0, 0, 1, NOW + 600))
        self.assertLess(again["ease"], card["ease"])
        self.assertEqual(learner.next_review(again, "good", NOW)["interval"], 1)

    def test_a_card_never_gets_impossible(self):
        card = self.rate(self.NEW, *["again"] * 20, *["hard"] * 20)
        self.assertEqual(card["ease"], 1.3)

    def test_a_better_answer_never_brings_the_card_back_sooner(self):
        for ease in (1.3, 1.7, 2.5, 3.1):
            for interval, repetitions in [(0, 0), (1, 1), (1.2, 2), (3, 2), (10, 3), (90, 7), (365, 9)]:
                for exam in (None, date(2027, 3, 14), date(2027, 5, 1)):
                    card = {"ease": ease, "interval": interval, "repetitions": repetitions, "lapses": 2}
                    due = [learner.next_review(card, rating, NOW, exam)["due"] for rating in ("again", "hard", "good", "easy")]
                    self.assertEqual(due, sorted(due), card)

    def test_reviewed_in_the_evening_and_ready_the_next_morning(self):
        due = learner.next_review(self.NEW, "good", moment(10, 21))["due"]
        self.assertGreater(due, moment(11, 0))
        self.assertLess(due, moment(11, 7))

    def test_after_midnight_still_belongs_to_the_evening_before(self):
        before, after = (learner.next_review(self.NEW, "easy", now)["due"] for now in (moment(10, 23, 50), moment(11, 0, 10)))
        self.assertEqual(before, after)

    def test_a_card_does_not_come_back_the_same_night(self):
        for now in (moment(11, 0, 30), moment(11, 3, 30), moment(11, 3, 59)):
            self.assertGreaterEqual(learner.next_review(self.NEW, "good", now)["due"] - now, 3 * 3600)
        self.assertGreaterEqual(learner.next_review(self.NEW, "good", moment(11, 3, 59))["due"], moment(11, 9))

    def test_every_card_comes_back_before_the_exam(self):
        card = {"ease": 2.5, "interval": 20, "repetitions": 4, "lapses": 0}
        capped = learner.next_review(card, "good", NOW, exam=date(2027, 3, 20))
        self.assertEqual(datetime.fromtimestamp(capped["due"]).date(), date(2027, 3, 19))
        self.assertEqual(capped["interval"], 9)
        self.assertEqual(learner.next_review(card, "good", NOW, exam=date(2028, 3, 20)), learner.next_review(card, "good", NOW))

    def test_the_exam_is_tomorrow_today_or_over(self):
        card = {"ease": 2.5, "interval": 20, "repetitions": 4, "lapses": 0}
        for exam in (date(2027, 3, 11), date(2027, 3, 10), date(2027, 3, 1)):
            self.assertEqual(learner.next_review(card, "good", NOW, exam), learner.next_review(card, "good", NOW))
            self.assertEqual(datetime.fromtimestamp(learner.next_review(self.NEW, "good", NOW, exam)["due"]).date(), date(2027, 3, 11))

    def test_at_least_once_a_year(self):
        card = self.rate(self.NEW, *["easy"] * 30)
        self.assertEqual(card["interval"], 365)

    def test_the_button_says_when_the_card_really_comes_back(self):
        for hour in (0, 3, 4, 9, 15, 23):
            now = moment(10, hour, 30)
            for interval, repetitions, days in [(0, 0, 1), (1, 1, 3), (4, 3, 10), (12, 3, 30)]:
                card = {"ease": 2.5, "interval": interval, "repetitions": repetitions, "lapses": 0}
                wait = learner.wait_text(learner.next_review(card, "good", now)["due"] - now)
                self.assertIn(wait, {f"{days} days", f"{days - 1} days"} if hour == 3 and days > 1 else {"1 day"} if days == 1 else {f"{days} days"})

    def test_waiting_times_in_words(self):
        for seconds, text in [(-5, "1 min"), (20, "1 min"), (600, "10 min"), (3 * 3600, "1 day"), (DAY, "1 day"), (2.2 * DAY, "3 days"),
                              (59 * DAY, "59 days"), (75 * DAY, "2 months"), (365 * DAY, "12 months")]:
            self.assertEqual(learner.wait_text(seconds), text)


class StreakTest(unittest.TestCase):
    TODAY = date(2027, 3, 10)

    def streak(self, *times):
        return learner.streak(times, self.TODAY)

    def test_days_in_a_row(self):
        self.assertEqual(self.streak(), 0)
        self.assertEqual(self.streak(moment(10, 9)), 1)
        self.assertEqual(self.streak(moment(10, 9), moment(10, 15), moment(9, 20), moment(8, 7)), 3)
        self.assertEqual(self.streak(moment(10, 9), moment(8, 9), moment(7, 9)), 1)

    def test_it_is_kept_until_the_day_is_over(self):
        self.assertEqual(self.streak(moment(9, 9), moment(8, 9)), 2)
        self.assertEqual(self.streak(moment(8, 9), moment(7, 9)), 0)

    def test_around_midnight(self):
        self.assertEqual(self.streak(moment(9, 23, 59), moment(10, 7)), 2)
        self.assertEqual(self.streak(moment(9, 23, 50), moment(10, 0, 10)), 1)  # one evening, not two days
        self.assertEqual(self.streak(moment(8, 21), moment(10, 0, 30), moment(10, 21)), 3)  # the 9th was studied after midnight

    def test_right_now(self):
        self.assertEqual(learner.streak([time.time()]), 1)


# ---------------------------------------------------------------- exam plan
TODAY = date(2027, 3, 10)


def topics(count):
    return [{"id": i, "title": f"T{i + 1}"} for i in range(count)]


def plan_for(count, days, minutes, levels=(NOT_STARTED,), sizes=(1000,)):
    """A plan for `count` topics; levels and sizes are repeated over them."""
    value = {NOT_STARTED: 0.0, WEAK: 0.3, FAIR: 0.6, STRONG: 0.85}
    known = {i: Mastery(value[levels[i % len(levels)]], levels[i % len(levels)], 4, 2, NOW) for i in range(count)}
    return learner.study_plan(topics(count), known, {i: sizes[i % len(sizes)] for i in range(count)}, TODAY, TODAY + timedelta(days=days), minutes)


def of_kind(plan, *kinds):
    """[(day number, task)] of these kinds."""
    return [(i, task) for i, (_, tasks) in enumerate(plan.days) for task in tasks if task.kind in kinds]


def first_days(plan):
    """{topic id: (first day, last day) of learning it}, for new topics."""
    found = {}
    for day, task in of_kind(plan, LEARN):
        found[task.topic_id] = (found.get(task.topic_id, (day,))[0], day)
    return found


class PlanTest(unittest.TestCase):
    def test_nothing_to_plan(self):
        for count, days in [(11, 0), (11, -3), (0, 7)]:
            plan = plan_for(count, days, 45)
            self.assertEqual((plan.days, plan.left_out, plan.minutes_needed), ([], [], 0))

    def test_rules_that_every_plan_follows(self):
        mixes = [(NOT_STARTED,), (WEAK,), (STRONG,), (NOT_STARTED, WEAK, FAIR, STRONG)]
        for count in (1, 4, 11, 40):
            for days in (1, 2, 3, 7, 14, 60):
                for minutes in (10, 15, 25, 45, 240):
                    for levels in mixes:
                        with self.subTest(topics=count, days=days, minutes=minutes, levels=levels):
                            self.check(plan_for(count, days, minutes, levels, (400, 1200, 5000)), count, days, minutes, levels)

    def check(self, plan, count, days, minutes, levels):
        self.assertEqual([day for day, _ in plan.days], [TODAY + timedelta(days=i) for i in range(days)])
        for _, tasks in plan.days:
            self.assertTrue(tasks)
            self.assertLessEqual(sum(task.minutes for task in tasks), minutes)
            for task in tasks:
                self.assertGreaterEqual(task.minutes, 5 if task.kind == CARDS else 10)
                self.assertEqual(task.minutes % 5, 0)
                self.assertLessEqual(task.minutes, 60)

        level = {i: levels[i % len(levels)] for i in range(count)}
        planned = {task.topic_id for _, task in of_kind(plan, LEARN, REVIEW)}
        left_out = {int(title[1:]) - 1 for title in plan.left_out}
        needed = {i for i in level if level[i] != STRONG}
        self.assertEqual(planned & left_out, set())
        self.assertEqual(needed - planned, left_out, "a topic is missing without being listed")
        self.assertEqual({task.topic_id for _, task in of_kind(plan, LEARN)}, {i for i in needed - left_out if level[i] != FAIR})

        learned = first_days(plan)
        for day, task in of_kind(plan, REVIEW):
            if task.topic_id in learned:
                self.assertGreater(day, learned[task.topic_id][1], "reviewed before it was learned")
        if days >= 3:
            self.assertFalse([task for task in plan.days[-1][1] if task.kind == LEARN], "a new topic on the last day")
            self.assertTrue([task for task in plan.days[-1][1] if task.kind == MIXED])

        if plan.left_out:
            self.assertEqual(plan_for(count, days, plan.minutes_needed, levels, (400, 1200, 5000)).left_out, [], "the promised minutes are not enough")
        else:
            self.assertEqual(plan.minutes_needed, 0)

    def test_two_weeks(self):
        plan = plan_for(11, 14, 45)
        learned = first_days(plan)
        self.assertEqual(plan.left_out, [])
        self.assertEqual(sorted(learned, key=learned.get), list(range(11)))  # in the order of the notes
        self.assertEqual({task.minutes for _, task in of_kind(plan, LEARN)}, {20})  # no topic is cut short
        reviews = {task.topic_id: day for day, task in reversed(of_kind(plan, REVIEW))}
        self.assertGreaterEqual(len(reviews), 9)
        for topic_id, day in reviews.items():
            self.assertGreaterEqual(day - learned[topic_id][1], 2)

    def test_ten_minutes_a_day_still_teaches_something(self):
        plan = plan_for(11, 14, 10)
        self.assertEqual((len(first_days(plan)), plan.left_out), (11, []))

    def test_the_exam_is_tomorrow(self):
        plan = plan_for(11, 1, 45)
        self.assertGreaterEqual(len(first_days(plan)), 3)  # several short topics instead of one long one
        self.assertEqual(len(plan.left_out) + len(first_days(plan)), 11)
        self.assertGreater(plan.minutes_needed, 45)

    def test_a_little_too_short_makes_every_topic_shorter(self):
        plan = plan_for(11, 9, 45)
        self.assertEqual((len(first_days(plan)), plan.left_out), (11, []))
        self.assertEqual({task.minutes for _, task in of_kind(plan, LEARN)}, {15})

    def test_far_too_short_keeps_the_topics_with_most_to_gain(self):
        plan = plan_for(40, 7, 45, sizes=(300,) * 20 + (2000,) * 20)
        self.assertGreater(len(plan.left_out), 10)
        learned = first_days(plan)
        long_topics = set(range(20, 40))
        self.assertTrue(set(learned) <= long_topics or long_topics <= set(learned), learned)
        self.assertEqual(sorted(learned, key=learned.get), sorted(learned))

    def test_four_months(self):
        plan = plan_for(11, 120, 45)
        learned = [first for first, _ in first_days(plan).values()]
        self.assertEqual(len(learned), 11)
        self.assertGreater(max(learned), 40)  # spread out, not crammed into the first week
        self.assertLess(max(learned), 90)  # and early enough to be reviewed
        days = [day for day, task in of_kind(plan, REVIEW) if task.topic_id == 0]
        gaps = [b - a for a, b in zip([0] + days, days)]
        self.assertGreaterEqual(len(gaps), 4)
        self.assertEqual(gaps[:4], sorted(gaps[:4]))
        self.assertLessEqual(max(day for day, _ in of_kind(plan, LEARN)), 112)

    def test_three_hours_a_day_is_not_one_endless_block(self):
        plan = plan_for(11, 5, 180)
        self.assertEqual(len(first_days(plan)), 11)
        self.assertLessEqual(max(task.minutes for _, task in of_kind(plan, MIXED)), 60)
        self.assertEqual({task.topic_id for day, task in of_kind(plan, REVIEW) if day == 4}, set(range(11)))  # the last day

    def test_a_long_topic_is_split_to_fit_the_day(self):
        plan = plan_for(1, 10, 30, sizes=(9000,))
        parts = [task for _, task in of_kind(plan, LEARN)]
        self.assertEqual([task.title for task in parts], ["T1 (part 1 of 3)", "T1 (part 2 of 3)", "T1 (part 3 of 3)"])
        self.assertEqual(sum(task.minutes for task in parts), 45)

    def test_nothing_new_when_everything_is_strong(self):
        plan = plan_for(11, 7, 45, (STRONG,))
        self.assertEqual(of_kind(plan, LEARN), [])
        self.assertEqual({task.topic_id for _, task in of_kind(plan, REVIEW)}, set(range(11)))

    def test_weak_topics_are_repaired_first_and_nearly_known_ones_come_last(self):
        plan = plan_for(4, 14, 45, (FAIR, NOT_STARTED, WEAK, STRONG))
        order = [task.topic_id for _, task in of_kind(plan, LEARN, REVIEW)]
        self.assertEqual(sorted({0, 1, 2}, key=order.index), [2, 1, 0])
        minutes = {task.topic_id: task.minutes for _, task in of_kind(plan, LEARN)}
        self.assertLess(minutes[2], minutes[1])  # it was started already, so it takes less time

    def test_a_large_textbook_is_planned_quickly(self):
        start = time.perf_counter()
        plan = plan_for(250, 60, 30, sizes=(500, 3000, 1200))
        self.assertLess(time.perf_counter() - start, 2)
        self.assertTrue(plan.left_out)
