"""One practice question: answering, the hint, and the marked result. Used in the chat and on the Practice screen."""
import html

import streamlit as st

from companion import tutor
from views import common

TICK, HALF, CROSS = ":green[:material/check:]", ":orange[:material/check_small:]", ":red[:material/close:]"


def show(subject_id, question, links, results, heading=""):
    """Render a question, or its result when it is in `results` (see common.results)."""
    number = question["id"]
    with st.container(key=f"question-{number}"):
        if heading:
            st.caption(heading)
        st.markdown(f"##### {common.rich(question['question'])}")
        if number in results:
            _marked(question, results[number], links)
        else:
            _answering(subject_id, question)


def _answering(subject_id, question):
    number = question["id"]
    if question["type"] == "choice":
        answer = st.radio("Your answer", range(len(question["options"])), index=None, key=f"pick-{number}",
                          format_func=lambda i: common.rich(question["options"][i]), label_visibility="collapsed")
    else:
        answer = st.text_area("Your answer", key=f"text-{number}", height=110, label_visibility="collapsed", max_chars=4000,
                              placeholder="Answer in your own words. Short points are fine, in any language.")
    hint_key = f"hint-{number}"
    hinted = bool(st.session_state.get(hint_key))
    if hinted:
        st.markdown(f":material/lightbulb: {common.rich(question['hint'])}")
    with st.container(horizontal=True, vertical_alignment="center"):
        check = st.button("Check answer", key=f"check-{number}", type="primary")
        if not hinted:
            st.button("Show a hint", key=f"ask-{hint_key}", icon=":material/lightbulb:", on_click=st.session_state.update, args=({hint_key: True},),
                      help="A right answer after the hint counts for three quarters.")
        skip = st.button("I don't know", key=f"skip-{number}", type="tertiary")
    if check and (answer is None or not str(answer).strip()):
        st.warning("Write or choose an answer first. If you are stuck, use the hint.", icon=":material/edit:")
    elif check or skip:
        try:
            with st.spinner("Marking your answer"):
                if question["type"] == "choice":
                    result = tutor.mark_choice(question, None if skip else answer)
                else:
                    result = tutor.mark_written(question, "" if skip else answer)
        except Exception as exc:
            common.show_error(exc, key=f"error-{number}")
            return
        said = "" if skip else question["options"][answer] if question["type"] == "choice" else answer
        tutor.save_attempt(subject_id, question, {**result, "answer": said, "skipped": skip}, said, hinted)
        st.rerun()


def _marked(question, result, links):
    score, points = result["score"], result.get("points") or []
    look, words = ("good", "Correct") if score >= 0.99 else ("part", "Partly right") if score > 0 else ("bad", "Not correct")
    marks = f"{score * len(points):g} of {common.count(len(points), 'point')}" if points else ""
    if result.get("skipped"):
        look, words, marks = "part", "Here is the answer", ""
    st.html(f'<p class="verdict {look}">{words}<span class="score">{marks}</span></p>')
    if question["type"] == "choice":
        for i, option in enumerate(question["options"]):
            if i == question["correct"]:
                st.markdown(f"{TICK} **{common.rich(option)}**")
            elif option == result.get("answer"):
                st.markdown(f"{CROSS} {common.rich(option)} :gray[(your answer)]")
    elif not result.get("skipped"):
        if result.get("answer"):
            st.html(f'<p class="passage quiet">Your answer: {html.escape(result["answer"])}</p>')
        if result.get("feedback"):
            st.markdown(common.rich(result["feedback"]))
        marks = {"yes": TICK, "partly": HALF}
        st.markdown("  \n".join(f"{marks.get(point['met'], CROSS)} {common.rich(point['point'])}" for point in points))
        if result.get("mistake"):
            st.markdown(f":red[:material/report:] **Watch out:** {common.rich(result['mistake'])}")
    st.markdown(f"**{'Why' if question['type'] == 'choice' else 'Model answer'}:** {common.rich(question['answer'])}")
    common.quote(question["quote"], question["file"], question["page"], links)
