"""Ask: a chat over the notes, in four modes. Every statement links to the page it came from."""
import streamlit as st

from companion import prompts, rag, tutor
from views import common, passage, question

subject = common.need_notes()
subject_id, store = subject["id"], rag.store()
links = common.file_links(subject_id)


def ask_next(text, mode):
    st.session_state.ask_next = {"question": text, "mode": mode}


def start(asked):
    """Answer in the background: the student can change the mode or look at another screen meanwhile."""

    def work(job):
        if asked["mode"] == prompts.PRACTICE:
            tutor.quiz_in_chat(subject_id, asked["question"])
            return
        for text in tutor.Answer(subject_id, asked["mode"], asked["question"]):
            job.text = text

    return common.start_job("ask", subject_id, work, **asked)


def clear():
    store.clear_messages(subject_id)
    common.end_job("ask", subject_id)


def show_asked(text, key):
    with st.container(key=f"asked-{key}"):
        st.markdown(common.rich(text))


def show_answer(message, results, last=False):
    with st.container(key=f"answer-{message['id']}"):
        if last:
            st.html('<i class="latest"></i>')  # leaves room below, so that its question can move to the top of the screen
        if message.get("questions"):
            for i, number in enumerate(message["questions"], start=1):
                item = store.question(number)
                if item:
                    question.show(subject_id, item, links, results, f"Question {i}")
            return
        content, sources, general = message["content"], message.get("sources", []), message["grounding"] == "general"
        if general:
            st.html('<p class="callout"><span>🌐</span><span><b>Not from your notes.</b> Nothing in your notes deals with this, so the answer below is general knowledge.</span></p>')
        st.markdown(common.answer_markdown(content, sources, links, label=not general))
        if message.get("cut_short"):
            st.caption("This answer stopped early. Ask again, or ask for a shorter version.")
        if sources:
            with st.expander(f"Where this comes from ({common.count(len(sources), 'passage')})", key=f"sources-{message['id']}", icon=":material/ink_highlighter:"):
                if message["grounding"] == "mixed":
                    st.caption("Lines with a page link come from your notes. Lines without one are explanation or general knowledge.")
                for source in sources:
                    passage.show(source, links, passage.statements(content, source["number"]))
        steps = st.empty()  # emptied at once when the next question is asked
        if last:
            with steps.container(horizontal=True, key="next-steps"):
                _next_steps(message, sources)


def _next_steps(message, sources):
    topic = sources[0]["topic_id"] if sources else None
    if topic and st.button("Practise this", icon=":material/edit:"):
        common.go("practice", practise=[topic])
    st.button("Make it simpler", on_click=ask_next, args=("Explain that again in a simpler way, with an everyday comparison.", "Explanations"))
    if message["mode"] != "Examples":
        st.button("Show an example", on_click=ask_next, args=("Show me a worked example of that.", "Examples"))
    if topic and st.button("Make flashcards", icon=":material/style:"):
        common.go("cards", make_cards=topic)


# ---------------------------------------------------------------- the page
with st.bottom:
    st.session_state.setdefault("mode", prompts.MODES[0])
    mode = st.segmented_control("How to answer", prompts.MODES, key="mode", required=True, label_visibility="collapsed", persist_state="session")
    typed = st.chat_input("What do you want to practise?" if mode == prompts.PRACTICE else "Ask about your notes", max_chars=2000, submit_mode="disable")
if typed:
    ask_next(typed, mode)

job = common.find_job("ask", subject_id)
if job and not job.is_alive() and not job.error:  # finished while the student was on another screen
    common.end_job("ask", subject_id)
    job = None
if "ask_next" in st.session_state and not (job and job.is_alive()):
    job = start(st.session_state.pop("ask_next"))
messages = store.messages(subject_id)

top = st.empty()  # emptied at once when the first question is asked
if messages:
    with top.container(horizontal=True, horizontal_alignment="distribute", vertical_alignment="center"):
        st.header("Ask", width="content")
        st.button("Clear chat", type="tertiary", icon=":material/delete_sweep:", on_click=clear)
elif not job:
    with top.container():
        common.title("💬", f"Ask about {common.plain(subject['name'])}")
        st.write("Answers come from your notes, with a link to the page. Anything that is not in your notes is labelled.")
        with st.container(key="starters"):
            columns = st.columns(2)
            for i, text in enumerate(common.starters(tutor.student(subject_id))):
                columns[i % 2].button(common.plain(text), key=f"start-{text}", on_click=ask_next, args=(text, prompts.MODES[0]), icon=":material/chat_bubble:")

results = common.results(subject_id)
for i, message in enumerate(messages):
    if message["role"] == "user":
        show_asked(message["content"], message["id"])
    else:
        show_answer(message, results, last=i == len(messages) - 1 and not job)

if job:
    show_asked(job.about["question"], "new")
    common.bring_into_view("asked-new")
    with st.container(key="answer-new"):
        if job.about["mode"] == prompts.PRACTICE:
            common.wait_for(job, "Writing questions from your notes and checking them")
        else:
            box = st.empty()
            while job.is_alive():
                box.markdown(common.answer_markdown(job.text, [], links, label=False) or ":gray[Looking through your notes]")
                job.join(0.1)
            if not job.text:
                box.empty()
        if not job.error:
            common.end_job("ask", subject_id)
            st.rerun()
        if isinstance(job.error, tutor.NotInNotes):
            st.info(str(job.error), icon=":material/search_off:")
        else:
            common.show_error(job.error)
            st.button("Try again", on_click=ask_next, args=(job.about["question"], job.about["mode"]), type="primary")
elif messages:
    common.bring_into_view(f"asked-{[m['id'] for m in messages if m['role'] == 'user'][-1]}")
