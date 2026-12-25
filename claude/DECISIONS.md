# DECISIONS (confirmed by the user, 2026-11-25; do not change without asking)

## Product
| Topic | Decision |
|---|---|
| Solution | Grounded Q&A over uploaded notes, 4 modes (Explanations, Examples, Practice questions, Revision) |
| Scope | One subject per session, session reset, no weak-topic tracking or learner profile |
| UI | Collapsible left sidebar (upload, Index notes, Clear notes), main chat, mode selector above the chatbox |
| Prompting | Mode rewrites the prompt; fixed markdown template per mode, streamed (Practice renders after generation) |
| Trust | "Understood need" line; per-section tags [Notes: file, p.N] or [Not from your notes]; citation post-check; Sources expander |
| Off-notes questions | Answer from general knowledge with a "Not from your notes" banner |
| Practice | Questions visible; one hint and the answer hidden in expanders |
| Follow-ups | Retrieval query = last two student messages; last 4 turns in the prompt |
| Chunking | About 600 characters, overlap about 100, file and page metadata |

## Architecture
| Topic | Decision |
|---|---|
| Files | app.py, rag.py, prompts.py |
| Dependencies | streamlit, chromadb, openai (client only), pypdf; any addition needs approval |
| Storage | On-disk ChromaDB; Clear notes uses delete_collection |
| Python | 3.13 venv; fallback to 3.12 if chromadb will not install |

## Models (NVIDIA NIM, base URL https://integrate.api.nvidia.com/v1)
| Task | Model | Status |
|---|---|---|
| Embeddings | nvidia/nemotron-3.5-embed-1b | ID verified. query input_type unverified |
| Generation (answers, practice, revision) | nvidia/nemotron-3.5-lightning-30b-a3b | ID verified. Thinking off (unverified); sampling 1.0 / 0.95 to start |

Out of scope, on purpose:
- nemotron-3.5-parse: PDFs are text-selectable.
- nemotron-3.5-rerank-8b: about 30 chunks, unverified API, extra call. Hook kept: retrieve() returns a plain top-k list.
- nemotron-3.5-content-safety: no safety model in the demo; scope rule in the system prompt only.
- nemotron-3-embed-1b: deprecated (unsupported from 2026-11-23).
- embed-8b, other models: not needed.

## Risk rules
- Retry once on 429 or timeout, then show a friendly error.
- Model ID lives in one constant; swapping is manual.
- Day-one gates before any UI work. Freeze before the demo; record a backup run.
- Key in .env; .env and chroma_db/ in .gitignore before the first commit.
- Free tier is about 40 RPM (forum-reported, unverified); the design uses 2 calls per question.

---

# Changed on 2026-12-25, NOT yet confirmed by the user
The user asked to improve the project without limits. These points differ from the decisions above. To go back, see git commit 2871e43.

| Topic | Before | Now | Why |
|---|---|---|---|
| Learner profile | None | Mastery per topic, quiz results, flashcards, exam plan | The problem statement asks for a personalized companion |
| Subjects | One per session, "Clear notes" | Several, stored on disk; notes managed on the Notes page | A refresh lost the chat |
| Language model | lightning-30b | super-vl-120b, with qwen4-35b as automatic backup, one key each | More worked problems right (evals/RESULTS.md) |
| Search | Hosted embeddings only | Keywords plus NVIDIA embeddings; keywords alone while those are down (user, 2026-12-25: only NVIDIA models, none on the computer) | The hosted embeddings did not respond in any test on 2026-12-25 |
| Practice | Hint and answer hidden | Also takes the student's answer and marks it | Shows what the student knows |
| Files | app.py, rag.py, prompts.py | app.py, companion/, views/, evals/, tests/ | The three files grew too large |
| Storage | ChromaDB (`chroma_db/`) | ChromaDB for vectors, SQLite for the rest (`data/`) | `chroma_db/` is no longer used |
| Network | Any computer on the network could open the app | Only with `APP_PASSWORD`, or only this computer | The notes are private |
| Look | Streamlit's default | Notion style: cover, icon, page tree, tables (user, 2026-12-25) | The default looked plain |
| Online | Not planned | For one user, on Streamlit Community Cloud, behind one password: `APP_PASSWORD`. Notes may be erased on restart (user, 2026-12-25) | The hackathon is over; this is now a personal tool |

Unchanged: the four dependencies, free tier only, no "Load demo notes" button, key in `.env`.
