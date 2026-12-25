# Study Companion

Upload your notes as PDFs. The app answers questions from them and shows the page, sets and marks practice
questions, writes flashcards, and plans what to study before the exam.

## Setup (Python 3.12 or newer)
```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```
Put your NVIDIA keys ([build.nvidia.com](https://build.nvidia.com), free) in a file named `.env`, one per model:
```
# nvidia/nemotron-3.5-super-vl-120b-a12b: answers, quizzes, marking, flashcards
NVIDIA_LLM_API_KEY=nvapi-...
# qwen/qwen4-35b-a3b: takes over when the main model fails
NVIDIA_BACKUP_API_KEY=nvapi-...
# nvidia/nemotron-3.5-embed-1b: finds passages by meaning
NVIDIA_EMBED_API_KEY=nvapi-...
```
A single `NVIDIA_API_KEY` for all three also works.

## Run
```
streamlit run app.py --server.address localhost
```
With `APP_PASSWORD` in `.env`, `streamlit run app.py` also works, and other devices on your network can sign in.
Check the NVIDIA services with your own notes:
```
python smoke_test.py notes1.pdf
```

## What it does
| Page | |
|---|---|
| Today | The subject's front page: what to study next, how well you know each topic, and a plan up to the exam date |
| Ask | Explanations, examples, practice questions and revision from your notes |
| Practice | A quiz on chosen topics, marked with reasons |
| Flashcards | Cards from your notes, repeated when you are about to forget them |
| Notes | Add, replace and remove PDFs, one subject at a time |

Text marked yellow comes from your notes. Open the page link to check it. Everything else is labelled as not from
your notes. Scanned PDFs without text cannot be read; the app says which pages are affected.

## How an answer is made
1. The PDF is split into topics by its headings, then into passages that stay on one page (`companion/pdf.py`).
2. A question is matched by keywords and by meaning (`companion/search.py`, `companion/rag.py`). Meaning uses NVIDIA's
   embeddings; while they are down, keywords work alone.
3. The best 8 passages go to the language model (`companion/nim.py`). If it fails, a second model takes over.
4. Code checks every citation against the passages before it is shown as "from your notes" (`companion/citations.py`).

Mastery, card intervals, the study plan and scores are plain arithmetic, not model output (`companion/learner.py`).

## Your data
Everything is stored in `data/` and `static/notes/` on this computer (both git-ignored). Your question and the passages found for it are sent to NVIDIA.

## Online, on Streamlit Community Cloud
1. On [share.streamlit.io](https://share.streamlit.io), choose "Create app", then this repository, its branch and `app.py`.
2. In "Advanced settings", choose Python 3.13 and paste into "Secrets":
   ```
   APP_PASSWORD = "a long password"
   NVIDIA_LLM_API_KEY = "nvapi-..."
   NVIDIA_BACKUP_API_KEY = "nvapi-..."
   ```
3. Deploy. The app asks for the password before it shows anything, and again after a page reload.

- Notes and progress are erased whenever Streamlit restarts the app.
- Whoever has a PDF's exact link can open it without the password; the link holds a 64-character code that cannot be
  guessed.
- Leave out `NVIDIA_EMBED_API_KEY`: ChromaDB, which only that search needs, refuses the old SQLite on Streamlit's servers.

## Tests
```
python -m unittest                    # offline, no key needed
python evals/evaluate.py              # how often search finds the right passage
```
Measured results and known weak points: [evals/RESULTS.md](evals/RESULTS.md).
