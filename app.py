"""Study Companion. Run it with:  streamlit run app.py"""
import hmac
import html
import os
import time

import streamlit as st

from companion import nim, rag
from views import common

st.set_page_config(page_title="Study Companion", page_icon="📖", initial_sidebar_state="auto")
common.style()

PAGES = {
    "today": st.Page("views/today.py", title="Today", icon=":material/home:", default=True),
    "ask": st.Page("views/ask.py", title="Ask", icon=":material/chat_bubble:"),
    "practice": st.Page("views/practice.py", title="Practice", icon=":material/edit_note:"),
    "cards": st.Page("views/cards.py", title="Flashcards", icon=":material/style:"),
    "notes": st.Page("views/notes.py", title="Notes", icon=":material/description:"),
}
page = st.navigation(list(PAGES.values()), position="hidden")

# ---------------------------------------------------------------- sign in. Only an app for this computer alone may go without
password = os.getenv("APP_PASSWORD")
if not password and st.get_option("server.address") != "localhost":  # other people could open it
    st.error("Set `APP_PASSWORD` first: in the app's secrets online, or in the `.env` file on your computer. To run it for this "
             "computer only, use `streamlit run app.py --server.address localhost`.", icon=":material/lock:")
    st.stop()
if password and not st.session_state.get("signed_in"):
    with st.form("sign_in", border=False), st.container(key="sign-in"):
        st.html('<div class="page-icon">📖</div>')
        st.header("Study Companion")
        typed = st.text_input("Password", type="password", autocomplete="current-password")
        if st.form_submit_button("Continue", type="primary", width="stretch"):
            if hmac.compare_digest(typed.encode(), password.encode()):
                st.session_state.signed_in = True
                st.rerun()
            time.sleep(1.5)  # slows down guessing
            st.error("That password is not right.")
    st.stop()


# ---------------------------------------------------------------- sidebar: subjects, with the pages under the open one
@st.dialog("New subject")
def new_subject():
    with st.form("new_subject", border=False):
        name = st.text_input("Name", max_chars=80, placeholder="Operating Systems")
        if st.form_submit_button("Create", type="primary") and name.strip():
            common.open_subject(rag.store().add_subject(name))
            st.rerun()


subject = common.current_subject()
with st.sidebar, st.container(key="tree", gap="xxsmall"):
    st.html('<p class="brand">📖&ensp;Study Companion</p>')
    if subject:
        st.html('<p class="group">Subjects</p>')
    for item in rag.store().subjects() if subject else [None]:
        is_open = item is None or item["id"] == subject["id"]
        if item:
            st.button(f"{common.look(item['id'])['icon']}  {common.plain(item['name'])}", key=f"open-{item['id']}", type="tertiary",
                      width="stretch", on_click=common.open_subject, args=(item["id"],))
        if is_open:
            due = len(common.due_cards(rag.store().cards(item["id"]))) if item else 0
            with st.container(key="pages", gap=None):
                for name, target in PAGES.items():
                    st.page_link(target, label=f"Flashcards :blue-badge[{due}]" if name == "cards" and due else None, width="stretch")
    if subject and st.button("Add a subject", key="add-subject", type="tertiary", icon=":material/add:", width="stretch"):
        new_subject()
    if password:
        st.button("Sign out", key="sign-out", type="tertiary", icon=":material/logout:", width="stretch", on_click=st.session_state.pop, args=("signed_in",))

if "notice" in st.session_state:
    st.toast(st.session_state.pop("notice"), icon=":material/check:")
if subject:
    where = f"<span>{common.look(subject['id'])['icon']}&ensp;{html.escape(subject['name'])}</span> / <b>{page.title}</b>"
    st.html(f'<p class="crumbs">{where}</p>')
if not nim.has_key("LLM"):
    st.error(
        "There is no NVIDIA API key yet, so questions cannot be answered. Create a free key at build.nvidia.com, add the line "
        "`NVIDIA_LLM_API_KEY=nvapi-...` to the `.env` file next to app.py, and restart. Your notes can still be added and searched.",
        icon=":material/key:",
    )

page.run()
