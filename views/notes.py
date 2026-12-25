"""Notes: add and remove PDFs, manage subjects, and set how explanations should sound."""
import streamlit as st

from companion import rag, search, tutor
from views import common

subject = common.current_subject()
store = rag.store()

if not subject:
    common.title("📚", "Add your notes")
    st.write("Name the subject and add its PDFs. You can add more subjects later.")
    common.add_notes_form(None)
    st.stop()

subject_id = subject["id"]
links = common.file_links(subject_id)


@st.dialog("Remove these notes?")
def confirm_file(file):
    st.write(f"“{common.plain(file['name'])}” and its topics will be removed. Your answers stay in your history. The original PDF on your computer is not touched.")
    if st.button("Remove notes", type="primary"):
        rag.remove_file(subject_id, file)
        st.rerun()


@st.dialog("Delete this subject?")
def confirm_subject():
    st.write(f"This deletes “{common.plain(subject['name'])}” with its notes, chat, answers and flashcards. It cannot be undone.")
    if st.button("Delete subject", type="primary"):
        rag.delete_subject(subject_id)
        st.rerun()


common.title("📚", "Notes")
files_tab, style_tab, subject_tab = st.tabs(["Files", "How I learn", "Subject"])

with files_tab:
    files = store.files(subject_id)
    for file in files:
        with st.container(horizontal=True, vertical_alignment="center", key=f"file-{file['id']}"):
            size = f"{common.count(file['topics'], 'topic')} on {common.count(file['pages'], 'page')}"
            st.markdown(f"📄 **{common.page_link(file['name'], 1, links, common.plain(file['name']))}** :gray[{size}]", width="stretch")
            if st.button("Remove", key=f"remove-{file['id']}", type="tertiary"):
                confirm_file(file)
        if file["unreadable"]:
            st.caption(f":orange[:material/warning:] {'Page' if len(file['unreadable']) == 1 else 'Pages'} {', '.join(map(str, file['unreadable'][:12]))} could not be read (probably scanned).")

    st.subheader("Add notes")
    common.add_notes_form(subject)

with style_tab:
    profile = {**tutor.DEFAULT_PROFILE, **store.get("profile", {})}
    with st.form("profile", border=False):
        levels = {"Beginner": "From the basics", "Standard": "Normal", "Advanced": "Short and deep"}
        level = st.segmented_control("Level", list(levels), default=profile["level"], format_func=levels.get, required=True)
        interests = st.text_input("Interests for examples", profile["interests"], max_chars=120, placeholder="Cricket, robotics, cooking")
        if st.form_submit_button("Save"):
            store.put("profile", {"level": level, "interests": interests.strip()})
            st.toast("Saved", icon=":material/check:")

with subject_tab:
    with st.form("rename_subject", border=False):
        name = st.text_input("Subject name", subject["name"], max_chars=80)
        if st.form_submit_button("Rename") and name.strip() != subject["name"]:
            try:
                store.rename_subject(subject_id, name)
                st.rerun()
            except ValueError as exc:
                st.warning(str(exc))
    if st.button("Delete this subject", type="tertiary", icon=":material/delete:"):
        confirm_subject()

    with st.expander("How search works right now", key="search-status"):
        label, _ = rag.engine(subject_id)
        st.write(f"In use: **{label}**.")
        problem = rag.hosted_status()
        if problem:
            st.write("NVIDIA's embedding service is not answering, so search uses keywords. It switches back by itself.")
            st.code(problem.detail[:300], language=None, wrap_lines=True)
            if st.button("Try NVIDIA again now"):
                search.hosted.down_until = 0
                common.improve_search(subject_id)
                st.toast("Trying again in the background")
