"""Today: what to do next, how well each topic is known, and the plan until the exam."""
import html
from datetime import date, timedelta

import streamlit as st

from companion import learner, rag, tutor
from companion.pdf import bare_title
from views import common

subject = common.need_notes()
subject_id, store = subject["id"], rag.store()
common.improve_search(subject_id)
me = tutor.student(subject_id)
labels = common.topic_label(me.topics)


def explain(topic):
    common.go("ask", ask_next={"question": f"Explain {bare_title(topic['title'])}", "mode": "Explanations"})


def practise(topic):
    common.go("practice", practise=[topic["id"]])


def make_cards(topic):
    common.go("cards", make_cards=topic["id"])


def change_look(look):
    with st.container(key="look"), st.popover("Change icon and cover", type="tertiary", icon=":material/palette:"):
        icon = st.pills("Icon", common.ICONS, default=look["icon"], required=True)
        cover = st.pills("Cover", common.COVERS, default=look["cover"], required=True, format_func=str.capitalize)
        if (icon, cover) != (look["icon"], look["cover"]):
            store.put(f"look-{subject_id}", {"icon": icon, "cover": cover})
            st.rerun()


def properties():
    levels = [me.mastery[t["id"]].level for t in me.topics]
    started, strong = sum(level != learner.NOT_STARTED for level in levels), levels.count(learner.STRONG)
    days = learner.streak([a["created"] for a in me.attempts] + [r["created"] for r in me.reviews])
    st.html(f"""<dl class="props"><dt>Practised</dt><dd>{started} of {common.count(len(levels), 'topic')}</dd>
        <dt>Strong</dt><dd>{common.count(strong, 'topic')}</dd>
        <dt>Streak</dt><dd>{common.count(days, 'day') if days else 'Starts with your next practice'}</dd></dl>""")
    with st.container(key="exam", horizontal=True, gap=None, vertical_alignment="center"):
        st.html('<div class="props"><dt>Exam</dt></div>', width="content")
        with st.popover(common.exam_text(me.exam) or "Set a date", type="tertiary"), st.form("exam", border=False):
            tomorrow = date.today() + timedelta(days=1)
            exam = st.date_input("Exam date", value=me.exam if me.exam and me.exam >= tomorrow else None, min_value=tomorrow, format="DD/MM/YYYY")
            minutes = st.slider("Minutes a day", 15, 240, subject["minutes"], 15)
            if st.form_submit_button("Save", type="primary"):
                store.plan_exam(subject_id, exam.isoformat() if exam else None, minutes)
                st.rerun()


TAGS = {learner.NOT_STARTED: "", learner.WEAK: "weak", learner.FAIR: "fair", learner.STRONG: "strong"}


def tag(level):
    return f'<span class="tag {TAGS[level]}">{level}</span>'


def next_up():
    st.subheader("Next up")
    due = len(common.due_cards(store.cards(subject_id)))
    if due:
        with st.container(horizontal=True, vertical_alignment="center", key="due"):
            st.markdown(f"🗂️ **{common.count(due, 'flashcard')} to review**, about {common.count(max(1, round(due * 0.4)), 'minute')}", width="stretch")
            if st.button("Review", type="primary"):
                common.go("cards")
    for i, (column, (topic, reason)) in enumerate(zip(st.columns(3), me.next_topics(3))):
        with column.container(key=f"next-{i}"):
            st.html(f'<p class="name">{html.escape(labels[topic["id"]])}</p>{tag(me.mastery[topic["id"]].level)}'
                    + (f'<p class="quiet" style="margin-top:.5rem">{reason}</p>' if reason != "Not started yet" else ""))
            with st.container(horizontal=True, gap="small"):
                if st.button("Practise", key=f"practise-{topic['id']}", type="primary" if not due and i == 0 else "secondary"):
                    practise(topic)
                if st.button("Explain", key=f"explain-{topic['id']}", type="tertiary"):
                    explain(topic)


def topic_table():
    st.subheader("Topics", help="Progress is a weighted average of your answers. Recent answers count more, hints count a little less, and it slowly drops if you do not practise.")
    menu = {"Explain it": explain, "Practise it": practise, "Make flashcards": make_cards}
    widths = [5, 6]
    with st.container(key="topics", gap=None):
        with st.container(key="topics-head"):
            left, right = st.columns(widths, vertical_alignment="center")
            left.html('<p class="row head first-head">Name</p>')
            right.html('<div class="row head"><span>Status</span><span>Progress</span><span>Practised</span></div>')
        for topic in me.topics:
            known = me.mastery[topic["id"]]
            percent = round(100 * known.value) if known.last else 0
            left, right = st.columns(widths, vertical_alignment="center")
            choice = left.menu_button(common.plain(labels[topic["id"]]), list(menu), key=f"topic-{topic['id']}", type="tertiary", wrap=True)
            right.html(f"""<div class="row">{tag(known.level)}<span class="bar"><i style="--w:{percent}%"></i><span>{percent}%</span></span>
                <span>{_ago(known.last) if known.last else ''}</span></div>""")
            if choice:
                menu[choice](topic)


def _ago(when):
    days = (date.today() - date.fromtimestamp(when)).days
    return "today" if days <= 0 else "yesterday" if days == 1 else f"{days} days ago"


def exam_plan():
    st.subheader("Plan")
    if not me.exam or me.exam <= date.today():
        st.html('<p class="callout"><span>🗓️</span><span>Set your exam date at the top of this page to get a plan for each day.</span></p>')
        return
    plan = learner.study_plan(me.topics, me.mastery, me.sizes, date.today(), me.exam, subject["minutes"])
    if plan.left_out:
        st.warning(f"This does not fit everything in. About {plan.minutes_needed} minutes a day would. "
                   f"Topics left out: {common.plain('; '.join(plan.left_out))}.", icon=":material/schedule:")
    rows = [_plan_row(day, tasks) for day, tasks in plan.days]
    st.markdown("\n".join(["| Day | What to do |", "|---|---|", *rows[:7]]))
    if len(rows) > 7:
        with st.expander(f"The other {common.count(len(rows) - 7, 'day')}", key="rest-of-plan"):
            st.markdown("\n".join(["| Day | What to do |", "|---|---|", *rows[7:]]))


def _plan_row(day, tasks):
    when = "**Today**" if day == date.today() else f"{day.strftime('%a')}\u00a0{day.day}\u00a0{day.strftime('%b')}"
    return f"| {when} | {', '.join(f'**{t.kind}:** {common.plain(t.title)} :gray[{t.minutes}\u00a0min]' for t in tasks)} |"


look = common.look(subject_id)
st.html(f'<div class="cover {look["cover"]}"></div><div class="subject-icon">{look["icon"]}</div>')
change_look(look)
st.title(common.plain(subject["name"]))
properties()
next_up()
st.space("small")
topic_table()
st.space("small")
exam_plan()
