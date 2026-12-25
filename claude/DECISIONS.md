# Decisions
Current as of 2026-12-25. Ask before changing one or adding a dependency. Earlier versions are in the git history.

| Topic | Decision |
|---|---|
| Purpose | A personal study tool for one user. The hackathon it started in is over |
| Models | Only NVIDIA NIM, free tier, one key per model, nothing on the user's computer. Main: nemotron-3.5-super-vl-120b. Backup: qwen4-35b |
| Search | Keywords only. NVIDIA's embedding model had no key available, so ChromaDB was removed |
| Dependencies | streamlit, openai (client only), pypdf |
| Storage | One SQLite file in `data/`, PDFs in `static/notes/` |
| Online | Streamlit Community Cloud, one password (`APP_PASSWORD`). Notes may be erased on restart |
| Look | Notion style. Blue: actions. Yellow: from the notes. Green, yellow and red: how well known |
| Trust | Code checks every citation. Anything else is labelled "Not from your notes" |
| Off-notes questions | Answered from general knowledge, with a clear label |
| Answers | Four modes: Explanations, Examples, Practice questions, Revision. The model's thinking mode is off, for speed |
