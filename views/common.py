"""Shared by all screens: styling, the current subject, links into the PDFs, background work, adding notes, errors."""
import html
import re
import threading
import time
from datetime import date
from pathlib import Path

import streamlit as st

from companion import citations, nim, rag, search
from companion.pdf import UnreadablePDF, bare_title


def style():
    st.html(Path(__file__).with_name("style.css"))


# ---------------------------------------------------------------- the current subject
def current_subject():
    """The subject chosen in the sidebar. A page that creates one sets st.session_state.next_subject and reruns."""
    subjects = rag.store().subjects()
    if not subjects:
        return None
    ids = [s["id"] for s in subjects]
    wanted = st.session_state.pop("next_subject", None) or st.session_state.get("subject_id") or rag.store().get("last_subject")
    chosen = wanted if wanted in ids else ids[-1]
    if st.session_state.get("subject_id") != chosen:
        st.session_state.subject_id = chosen
    if rag.store().get("last_subject") != chosen:
        rag.store().put("last_subject", chosen)
    return next(s for s in subjects if s["id"] == chosen)


def open_subject(subject_id):
    st.session_state.next_subject = subject_id


ICONS = "📘 📗 📙 💻 🧮 📐 🧪 🔬 ⚗️ 🌱 🌍 ⚡ 🔋 ⚙️ 🛠️ 🏗️ 🧠 📡 🛰️ 📊 💡 🎯 ✏️".split()
COVERS = ["sea", "sand", "moss", "plum", "brick", "night"]


def look(subject_id):
    """The icon and cover of a subject. Until the student picks one, every subject gets its own."""
    turn = [s["id"] for s in rag.store().subjects()].index(subject_id)
    return {"icon": ICONS[turn % 3], "cover": COVERS[turn % len(COVERS)], **rag.store().get(f"look-{subject_id}", {})}


def title(icon, text):
    st.html(f'<div class="page-icon">{icon}</div>')
    st.title(text)


def need_notes():
    """The current subject, or an invitation to add notes (and stop) when there is nothing to work with yet."""
    subject = current_subject()
    if subject and subject["files"] and not find_job("notes"):
        return subject
    title("📚", "Add your notes first")
    st.write("Everything here is built from your own notes: answers, practice questions, flashcards and your plan.")
    add_notes_form(subject)
    st.stop()


def go(page, **state):
    """Open another screen and hand it something to do."""
    for key, value in state.items():
        st.session_state[key] = value
    st.switch_page(f"views/{page}.py")


def bring_into_view(key):
    """Scroll to the container with this key, once per key. Only our own keys go into the script, never text from the notes or the model."""
    assert re.fullmatch(r"[a-z]+-(?:new|\d+)", key)
    # twice, because the content below it may still be on its way the first time
    st.html(f"<script>for (const wait of [60, 400]) setTimeout(() => document.querySelector('.st-key-{key}')?.scrollIntoView(), wait)</script>",
            unsafe_allow_javascript=True)


# ---------------------------------------------------------------- work that takes a few seconds
class Job(threading.Thread):
    """Goes on while the student clicks around, so a stray click never throws away an answer or a quiz."""

    def __init__(self, work, about):
        super().__init__(daemon=True)
        self.work, self.about = work, about
        self.text, self.lines, self.progress = "", [], None  # what to show meanwhile
        self.result, self.error = None, None

    def run(self):
        try:
            self.result = self.work(self)
        except Exception as exc:
            self.error = exc


_jobs = {}


def start_job(kind, subject_id, work, **about):
    job = _jobs[kind, subject_id] = Job(work, about)
    job.start()
    return job


def find_job(kind, subject_id=0):
    return _jobs.get((kind, subject_id))


def end_job(kind, subject_id=0):
    _jobs.pop((kind, subject_id), None)


def wait_for(job, label):
    """Count the seconds until a job is done. Each update also lets Streamlit follow a click to another screen."""
    with st.spinner(label, show_time=True):
        pulse = st.empty()
        while job.is_alive():
            pulse.empty()
            job.join(0.2)


# ---------------------------------------------------------------- links into the PDFs
def file_links(subject_id):
    """{file name: (sha, short label)}. The label is only needed when a subject has several files."""
    files = rag.store().files(subject_id)
    return {f["name"]: (f["sha"], "" if len(files) == 1 else short_name(f["name"])) for f in files}


def short_name(name):
    name = re.sub(r"\.pdf$", "", name, flags=re.I).replace("_", " ")
    name = re.sub(r"[\[\]()*`$]", "", name)
    return name if len(name) <= 20 else name[:19].rstrip() + "…"


def page_link(file, page, links, text=None):
    """Markdown that opens the PDF at this page. Falls back to plain text when the file is gone."""
    sha, label = links.get(file, (None, short_name(file)))
    text = text or (f"{label}, p. {page}" if label else f"p. {page}")
    return f"[{text}]({_address(sha, page)})" if sha else f":gray-badge[{text}]"


def _address(sha, page):
    return f"app/static/notes/{sha}.pdf#page={page}"


def quote(text, file, page, links):
    """A highlighted line from the notes, with a link to its page."""
    sha, _ = links.get(file, (None, ""))
    link = f' <a href="{_address(sha, page)}" target="_blank">Open page {page}</a>' if sha else ""
    st.html(f'<p class="passage">In your notes: <mark class="notes">{html.escape(text)}</mark>{link}</p>')


# ---------------------------------------------------------------- text
def rich(text):
    """Text from the model as safe markdown, formulas included."""
    return citations.to_markdown(text, general="")


def plain(text):
    """A title or file name, shown exactly as it is inside markdown. "1. Parsing" must not turn into a list."""
    text = re.sub(r"([\\\[\]*_`$:<>|~#])", r"\\\1", text)
    return re.sub(r"^(\s*)(\d*)([.)+-])(?=\s)", r"\1\2\\\3", text)


def answer_markdown(content, sources, links, label=True):
    """An answer with its page links. `label=False` leaves out the "not from your notes" marks."""
    by_number = {s["number"]: s for s in sources}

    def chip(number):
        source = by_number.get(number)
        return page_link(source["file"], source["page"], links) if source else ""

    text = re.sub(r"^\W*Understood need:?\W*", "> ", content, count=1)
    return citations.to_markdown(text, chip, general=":gray-badge[Not from your notes]" if label else "")


def exam_text(exam):
    if not exam:
        return ""
    days = (exam - date.today()).days
    if days < 0:
        return ""
    return "Your exam is today" if days == 0 else "Your exam is tomorrow" if days == 1 else f"Your exam is in {days} days"


def count(number, one, many=None):
    return f"{number} {one if number == 1 else many or one + 's'}"


def topic_label(topics):
    """Topic id -> title, with the file name added only when two topics share a title."""
    titles = [t["title"] for t in topics]
    return {t["id"]: t["title"] if titles.count(t["title"]) == 1 else f"{t['title']} ({short_name(t['file'])})" for t in topics}


def starters(me, limit=4):
    """Questions to begin with, taken from the notes' own headings, for the topics that need it most."""
    return [f"Explain {bare_title(topic['title'])}" for topic, _ in me.next_topics(limit)]


# ---------------------------------------------------------------- practice results and cards
def results(subject_id):
    """{question id: how it was marked}, from everything answered so far."""
    return {a["question_id"]: {**a["feedback"], "score": a["score"]} for a in rag.store().attempts(subject_id) if a["question_id"]}


def due_cards(cards, now=None):
    now = now or time.time()
    return [c for c in cards if c["due"] <= now]


# ---------------------------------------------------------------- errors
def show_error(exc, key=None):
    """Say what went wrong and what to do. Technical details stay behind one click."""
    known = isinstance(exc, (nim.ModelError, UnreadablePDF))
    st.error(str(exc) if known else "Something went wrong here. Please try again.", icon=":material/error:")
    detail = getattr(exc, "detail", "") if known else repr(exc)
    if detail:
        with st.expander("Technical details", key=key):
            st.code(detail[:600], language=None, wrap_lines=True)


# ---------------------------------------------------------------- adding notes
def add_notes_form(subject):
    """Upload PDFs into a subject, creating the subject when there is none yet."""
    job = find_job("notes")
    if job:
        _show_indexing(job)
        return
    with st.form("add_notes", clear_on_submit=True, border=False):
        name = None if subject else st.text_input("Subject", placeholder="Compiler Design", max_chars=80)
        files = st.file_uploader("PDF notes", type="pdf", accept_multiple_files=True,
                                 help="Typed notes, slides and textbook chapters work best. Scanned pages have no text to read.")
        ready = st.form_submit_button("Add notes", type="primary", icon=":material/add:")
    if not ready:
        return
    if not files:
        st.warning("Choose at least one PDF first.", icon=":material/upload_file:")
        return
    subject_id = subject["id"] if subject else rag.store().add_subject(name.strip() or short_name(files[0].name))
    st.session_state.next_subject = subject_id
    files = [(f.name, f.getvalue()) for f in files]
    start_job("notes", 0, lambda job: _index(job, subject_id, files))
    st.rerun()


def _index(job, subject_id, files):
    """Read, save and index the files. Returns (files saved, whether everything went well)."""
    clean, saved = True, 0
    for name, data in files:
        job.text, name_text = "Reading your notes", f"**{plain(name)}**"
        try:
            added = rag.add_pdf(subject_id, name, data)
        except UnreadablePDF as exc:
            clean = False
            job.lines.append(f":red[:material/close:] {name_text} {exc}")
            continue
        if added.status == "empty":
            clean = False
            job.lines.append(f":red[:material/close:] {name_text} has no text to read. It is probably a scan. "
                             "Export the original document as a PDF, or run it through a text recognition (OCR) tool first.")
            continue
        saved += 1
        note = {"unchanged": "is already here", "updated": f"updated: {count(added.topics, 'topic')}",
                "added": f"{count(added.topics, 'topic')} on {count(added.pages, 'page')}"}[added.status]
        job.lines.append(f":green[:material/check:] {name_text} {note}")
        if added.unreadable:
            clean = False
            pages = f"Page {added.unreadable[0]}" if len(added.unreadable) == 1 else f"Pages {', '.join(map(str, added.unreadable[:12]))}"
            job.lines.append(f":orange[:material/warning:] {pages} could not be read (probably scanned), so nothing from there will show up in answers.")
    if saved:
        improve_search(subject_id)
    return saved, clean


def _show_indexing(job):
    with st.status("Reading your notes", expanded=True) as status:
        lines, bar = st.empty(), st.empty()
        while job.is_alive():
            status.update(label=job.text or "Reading your notes", expanded=True)  # it closes itself on every update without this
            lines.markdown("\n\n".join(job.lines))
            if job.progress is not None:
                bar.progress(job.progress)
            job.join(0.15)
        bar.empty()
        lines.markdown("\n\n".join(job.lines))
        saved, clean = job.result or (0, False)
        status.update(label="Your notes are ready" if saved else "No notes were added", expanded=True, state="complete" if saved else "error")
    if job.error:
        show_error(job.error)
    if saved and clean:
        end_job("notes")
        st.session_state.notice = "Your notes are ready"
        time.sleep(0.6)  # long enough to see that it worked
        st.rerun()
    st.button("Continue" if saved else "Choose another file", type="primary", on_click=end_job, args=("notes",))


_improving = set()


def improve_search(subject_id):
    """Fill in missing vectors in the background, so nobody waits for a slow or broken service."""
    if subject_id in _improving:
        return
    _improving.add(subject_id)

    def work():
        try:
            if search.hosted.available():
                rag.build_vectors(subject_id, search.hosted)
        except Exception:
            pass  # the embedder remembers the problem; search carries on with keywords
        _improving.discard(subject_id)

    threading.Thread(target=work, daemon=True).start()
