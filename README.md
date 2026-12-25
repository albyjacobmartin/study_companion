# Study Companion

A private study app for your own PDF notes. It answers questions and shows the page, sets and marks practice questions,
writes flashcards, and plans what to study before the exam. Built with Streamlit and free NVIDIA models.

| Page | What it does |
|---|---|
| Today | What to study next, how well you know each topic, and a plan up to the exam |
| Ask | Explanations, examples, practice questions and revision, with links to the pages |
| Practice | A quiz on chosen topics, marked with reasons |
| Flashcards | Cards from your notes that come back just before you would forget them |
| Notes | Add and remove PDFs, set how explanations should sound, rename or delete the subject |

## Run it on your computer
You need Python 3.12 or newer and two free keys from [build.nvidia.com](https://build.nvidia.com).

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```
Create a file named `.env` next to `app.py`:
```
# nvidia/nemotron-3.5-super-vl-120b-a12b, the main model
NVIDIA_LLM_API_KEY=nvapi-...
# qwen/qwen4-35b-a3b, used when the main model fails
NVIDIA_BACKUP_API_KEY=nvapi-...
```
Then start it, for this computer only:
```
streamlit run app.py --server.address localhost
```

## Run it online
1. On [share.streamlit.io](https://share.streamlit.io), choose "Create app", then this repository, `main` and `app.py`.
2. In "Advanced settings", choose Python 3.13 and paste into "Secrets":
   ```
   APP_PASSWORD = "a long password"
   NVIDIA_LLM_API_KEY = "nvapi-..."
   NVIDIA_BACKUP_API_KEY = "nvapi-..."
   ```
3. Deploy. The app stays locked until `APP_PASSWORD` is set, and asks for it again after a page reload.

## Good to know
- **Your data** is stored in `data/` and `static/notes/`, never in git. Online, a restart erases it.
- **NVIDIA** receives your questions and answers, and the parts of your notes that they are about.
- **PDF links** work without the password, but each holds a 64-character code that cannot be guessed.
- **Scanned pages** without text cannot be read. The app says which pages are affected.
- **Check by hand:** step-by-step shift-reduce parsing tables are often wrong.

## How an answer is made
1. The PDF is split into topics by its headings, then into short passages (`companion/pdf.py`).
2. Keyword search finds the best 8 passages (`companion/search.py`, `companion/rag.py`).
3. The language model answers from them (`companion/nim.py`, `companion/prompts.py`).
4. Code checks every citation. Whatever the notes do not back is labelled "Not from your notes" (`companion/citations.py`).

Progress, card timing and the study plan are plain arithmetic, not AI (`companion/learner.py`). The pages are in `views/`.

## Check that it works
```
python -m unittest                  # needs no key and no internet
python smoke_test.py notes.pdf      # tries your keys and reads a PDF
```
