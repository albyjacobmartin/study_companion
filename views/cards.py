"""Flashcards: review what is due, make new cards from the notes, manage the deck."""
import html
import re
import time
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
import streamlit as st

from companion import learner, rag, tutor
from views import common

subject = common.need_notes()
subject_id, store = subject["id"], rag.store()
me = tutor.student(subject_id)
labels = common.topic_label(me.topics)
links = common.file_links(subject_id)
RATINGS = [("again", "Again", "1"), ("hard", "Hard", "2"), ("good", "Good", "3"), ("easy", "Easy", "4")]


def queue(cards, now):
    """Cards that are due. When none are left, cards just marked "Again" come back without the wait."""
    due = common.due_cards(cards, now)
    return due or [c for c in cards if c["repetitions"] == 0 and c["lapses"] and c["due"] - now < 900]


def rate(card, rating):
    store.review_card(card, rating, learner.next_review(card, rating, time.time(), me.exam))
    st.session_state.pop("flipped", None)


def review(card, left):
    now = time.time()
    flipped = st.session_state.get("flipped") == card["id"]
    with st.container(key="flashcard"):
        topic = labels.get(card["topic_id"], "Your notes")
        st.html(f'<div class="card-head"><span>{html.escape(topic)}</span><span>{left} left</span></div>')
        with st.container(key="front"):
            st.markdown(common.rich(card["front"]))
        if flipped:
            with st.container(key="back"):
                st.markdown(common.rich(card["back"]))
                source = re.fullmatch(r"(.+), p\.(\d+)", card["source"])
                if source:
                    st.markdown(common.page_link(source[1], source[2], links, f"Open page {source[2]}"))
    if not flipped:
        st.button("Show answer", type="primary", shortcut="Space", width="stretch", on_click=st.session_state.update, args=({"flipped": card["id"]},))
        return
    st.caption("How well did you know it? The time shows when the card comes back.")
    for column, (rating, name, key) in zip(st.columns(4), RATINGS):
        plan = learner.next_review(card, rating, now, me.exam)
        column.button(f"{name}  \n:small[{learner.wait_text(plan['due'] - now)}]", key=f"rate-{rating}", shortcut=key, width="stretch",
                      type="primary" if rating == "good" else "secondary", on_click=rate, args=(card, rating))


def make(topic_ids):
    """Write cards in the background, a few topics at a time. The student can go on reviewing."""

    def work(job):
        with ThreadPoolExecutor(3) as pool:
            parts = [pool.submit(tutor.make_cards, subject_id, topic_id) for topic_id in topic_ids]
        problems = [part.exception() for part in parts if part.exception()]
        if len(problems) == len(parts):
            raise problems[0]
        return sum(part.result() for part in parts if not part.exception())

    common.start_job("cards", subject_id, work)


def show_making(job):
    if job.is_alive():
        common.wait_for(job, "Writing flashcards from your notes and checking them")
    common.end_job("cards", subject_id)
    if not job.error:
        st.session_state.notice = f"{common.count(job.result, 'new card')} added" if job.result else "You already have these cards"
        st.rerun()
    if isinstance(job.error, tutor.NotInNotes):
        st.info(str(job.error), icon=":material/search_off:")
    else:
        common.show_error(job.error)


def make_form(cards, making):
    have = {c["topic_id"] for c in cards}
    suggested = [t["id"] for t, _ in me.next_topics(len(me.topics)) if t["id"] not in have][:2]
    with st.expander("Make cards from your notes", expanded=not cards, icon=":material/add:", key="make-cards"), st.form("make", border=False):
        picked = st.multiselect("Topics", [t["id"] for t in me.topics], default=suggested, format_func=labels.get, max_selections=5,
                                help="About 8 cards per topic. Every card is checked against your notes.")
        if st.form_submit_button("Make cards", type="secondary" if cards else "primary", disabled=making) and picked:
            make(picked)
            st.rerun()


def deck(cards):
    now = time.time()
    table = pd.DataFrame({
        "Front": [c["front"] for c in cards], "Back": [c["back"] for c in cards],
        "Topic": [labels.get(c["topic_id"], "") for c in cards],
        "Next review": ["now" if c["due"] <= now else f"in {learner.wait_text(c['due'] - now)}" for c in cards],
    })
    wide = st.column_config.TextColumn(width="medium")
    rows = st.dataframe(table, hide_index=True, on_select="rerun", selection_mode="multi-row", key="deck",
                        column_config={"Front": wide, "Back": wide, "Topic": st.column_config.TextColumn(width="small")}).selection.rows
    with st.container(horizontal=True):
        if st.button(f"Delete {common.count(len(rows), 'card')}" if rows else "Delete selected", disabled=not rows, icon=":material/delete:"):
            for row in rows:
                store.delete_card(cards[row]["id"])
            st.rerun()
        st.download_button("Export for Anki", lambda: tutor.cards_csv(cards), f"{subject['name']} flashcards.csv", "text/csv", icon=":material/download:")


common.title("🗂️", "Flashcards")
status = st.container()
wanted = st.session_state.pop("make_cards", None)  # asked for on another screen
job = common.find_job("cards", subject_id)
if wanted in labels and not (job and job.is_alive()):
    make([wanted])
    job = common.find_job("cards", subject_id)
making = bool(job and job.is_alive())
cards = store.cards(subject_id)
waiting = queue(cards, time.time())
if waiting:
    review(waiting[0], len(waiting))
elif cards:
    soonest = min(c["due"] for c in cards)
    st.success(f"All done for now. The next card comes back in {learner.wait_text(soonest - time.time())}.", icon=":material/check:")
elif not making:
    st.write("Cards come back just before you would forget them: a day later, then a few days, then weeks. A few minutes a day is enough.")
make_form(cards, making)
if cards:
    with st.expander(f"All cards ({len(cards)})", icon=":material/list:", key="all-cards"):
        deck(cards)
if job:
    with status:
        show_making(job)
