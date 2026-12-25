"""Practice: one question at a time, marked against the notes. Results feed the topic map."""
import streamlit as st

from companion import rag, tutor
from companion.pdf import bare_title
from views import common, question

subject = common.need_notes()
subject_id, store = subject["id"], rag.store()
links = common.file_links(subject_id)
me = tutor.student(subject_id)
labels = common.topic_label(me.topics)
QUIZ = f"quiz-{subject_id}"  # saved with the notes, so a refresh does not lose the place
KINDS = {"Mixed": "mixed", "Multiple choice": "choice", "Written": "written"}


def start(count, kind, topics):
    before = [[t, m.value] for t, m in me.mastery.items()]
    common.start_job("quiz", subject_id, lambda job: tutor.make_quiz(subject_id, count=count, kind=kind, topic_ids=topics), before=before)


def setup():
    st.write("Questions are written from your notes. Your answers show which topics need more work.")
    chosen = st.segmented_control("Topics", ["Chosen for you", "Pick topics"], default="Chosen for you", required=True)
    topics = None
    if chosen == "Pick topics":
        topics = st.multiselect("Which topics?", [t["id"] for t in me.topics], format_func=labels.get, placeholder="Choose one or more topics", max_selections=6)
    else:
        st.markdown("\n".join(f"- **{common.plain(labels[t['id']])}:** {reason[0].lower() + reason[1:]}" for t, reason in me.next_topics(3)))
    with st.container(horizontal=True, gap="large"):
        count = st.segmented_control("How many questions?", [3, 5, 10], default=5, required=True)
        kind = st.segmented_control("Type", list(KINDS), default="Mixed", required=True)
    if st.button("Start practice", type="primary", icon=":material/play_arrow:"):
        if chosen == "Pick topics" and not topics:
            st.warning("Choose at least one topic, or switch to “Chosen for you”.", icon=":material/checklist:")
            return
        start(count, KINDS[kind], topics)
        st.rerun()


def move(quiz, at):
    store.put(QUIZ, {**quiz, "at": at})


def run(quiz, questions, results):
    total, at = len(questions), quiz["at"]
    current = questions[at]
    answered = current["id"] in results
    with st.container(horizontal=True, vertical_alignment="center"):
        st.progress((at + answered) / total, text=f"Question {at + 1} of {total}")
        st.button("Stop", type="tertiary", on_click=move, args=(quiz, total), help="Go to the summary. Your answers so far are saved.")
    question.show(subject_id, current, links, results, common.plain(labels.get(current["topic_id"], "")))
    common.bring_into_view(f"question-{current['id']}")
    if answered:
        st.button("Next question" if at + 1 < total else "See the result", type="primary", shortcut="Enter", on_click=move, args=(quiz, at + 1))


def keep(missed):
    added = sum(store.add_cards(subject_id, q["topic_id"], [{"front": q["question"], "back": q["answer"], "source": f"{q['file']}, p.{q['page']}"}]) for q in missed)
    st.session_state.notice = f"{common.count(added, 'flashcard')} added" if added else "These are already in your flashcards"


def summary(quiz, questions, results):
    answered = [q for q in questions if q["id"] in results]
    if not answered:
        store.put(QUIZ, None)
        st.rerun()
    common.title("🎯", f"{round(sum(results[q['id']]['score'] for q in answered), 1):g} of {len(answered)} right")
    missed = [q for q in answered if results[q["id"]]["score"] < 0.7]
    rows = []
    for topic_id, before in quiz["before"]:
        if topic_id in me.mastery and any(q["topic_id"] == topic_id for q in answered):
            known = me.mastery[topic_id]
            was = f"{100 * before:.0f}%" if before else "not started"
            rows.append(f"- **{common.plain(labels[topic_id])}:** {was} :material/arrow_forward: {100 * known.value:.0f}%, {known.level.lower()}")
    st.markdown("\n".join(rows))
    with st.container(horizontal=True):
        st.button("Practise more", type="primary", icon=":material/play_arrow:", on_click=store.put, args=(QUIZ, None))
        if missed:
            st.button("Make flashcards from what I missed", icon=":material/style:", on_click=keep, args=(missed,))
        if missed and st.button("Explain what I missed", icon=":material/chat_bubble:"):
            common.go("ask", ask_next={"question": f"Explain this to me: {missed[0]['question']}", "mode": "Explanations"})
    st.subheader("Your answers")
    for i, q in enumerate(answered, start=1):
        question.show(subject_id, q, links, results, f"Question {i}, {common.plain(bare_title(labels.get(q['topic_id'], 'removed topic')))}")


def main():
    job = common.find_job("quiz", subject_id)
    wanted = [t for t in st.session_state.pop("practise", []) if t in labels]  # asked for on another screen
    if wanted and not job:
        start(5, "mixed", wanted)
        job = common.find_job("quiz", subject_id)
    if job:
        common.title("✏️", "Practice")
        common.wait_for(job, "Writing questions from your notes and checking each answer")
        common.end_job("quiz", subject_id)
        if not job.error:
            store.put(QUIZ, {"ids": [q["id"] for q in job.result], "at": 0, "before": job.about["before"]})
            st.rerun()
        if isinstance(job.error, tutor.NotInNotes):
            st.info(str(job.error), icon=":material/search_off:")
        else:
            common.show_error(job.error)
    quiz = store.get(QUIZ)
    questions = [q for q in map(store.question, quiz["ids"]) if q] if quiz and not job else []
    if not questions:
        if not job:
            common.title("✏️", "Practice")
        setup()
        return
    results = common.results(subject_id)
    if quiz["at"] < len(questions):
        run(quiz, questions, results)
    else:
        summary(quiz, questions, results)


main()
