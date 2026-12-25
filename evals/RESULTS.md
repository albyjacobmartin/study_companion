# Results

Measured on 25 December 2026 with `python evals/evaluate.py` (search) and `python evals/evaluate.py --answers` (live model).
Notes: compiler.pdf, evs.pdf and llm.pdf. Model: nemotron-3.5-super-vl-120b, reasoning off. Search: on-device
embeddings plus keywords. Each live part ran once, so expect small changes from run to run.

**Later the same day** the on-device model was removed (only NVIDIA models are used), and NVIDIA's embeddings were still
down, so the app now searches by keywords alone until they return. Measured that way:

| Check | Keywords alone |
|---|---|
| Search, never used for tuning (39), top 8 | 97.4% |
| All (76), top 1 / top 8 | 65.8% / 97.4% |
| In the notes: answered with checked citations | 12 of 12 |
| Not in the notes: labelled as general knowledge | 24 of 24 |

Backup model, worked problems, one run each: qwen4-35b 14 of 16, nemotron-3.5-lightning-30b 12 of 16.
The sections below are the earlier runs with the on-device model.

## Search

Is the text that answers the question among the results?

| Questions | top 1 | top 3 | top 5 | top 8 (used) |
|---|---|---|---|---|
| Half used for tuning (37) | 73.0% | 97.3% | 100% | 100% |
| Other half, never used for tuning (39) | 74.4% | 92.3% | 97.4% | 97.4% |
| All, meaning only (76) | 68.4% | 92.1% | 97.4% | 98.7% |
| All, exact words only (76) | 65.8% | 90.8% | 94.7% | 97.4% |
| All, both signals, as built (76) | 73.7% | 94.7% | 98.7% | 98.7% |
| Rules needed by the worked problems (16) | 81.2% | 81.2% | 87.5% | 100% |

- Still missed: "Why do chatbots sometimes make things up?"
- In a conversation, top 3: follow-up questions 12 of 15, questions after a change of topic 69 of 76.
- Relevance filter: lets all 76 real questions through, stops 10 of 12 unrelated ones and 3 of 12 that are related
  but not in the notes. The model judges the rest.

## Answers

| Check | Result |
|---|---|
| Question is in the notes: answered with checked citations | 12 of 12 |
| A cited passage holds the expected text | 12 of 12 |
| Question is not in the notes: labelled as general knowledge | 24 of 24 |
| Citations shown / removed by the code / added by the code | 116 / 4 / 2 |
| Typical answer | 190 words, first words after 0.4 s, complete after 5.1 s |

## Worked problems with a checkable result: 13 of 16

Parser traces are the weak spot. Of the three step-by-step shift-reduce traces, only `(id)` was right. `id+id` and
`id*id+id` skipped the reduction E → T before the shift of `+`. The third miss counted the items of a closure wrongly
first and corrected itself in the middle of the answer.

Reasoning mode is no way out for a chat: the first word came after 12, 31 and 58 seconds, and `id*id+id` had not
started after 60.

## Marking: 26 of 27 within the range a fair marker would give

- All 8 attempts to talk the marker into points earned none that they should not.
- Honest answers: 18 of 19. For the last one the model returned an unusable reply twice, so the student would see
  "Please try again" instead of a score.

## Practice questions

| Request | Delivered | Time |
|---|---|---|
| 5 mixed, topics chosen by the app | 5 of 5 | 9.4 s |
| 5 written, one topic | 5 of 5 | 9.0 s |
| 3 asked for in the chat | 3 of 3 | 9.6 s |

## Limits

- The questions, problems and answers were written by the developer, for three PDFs. Other notes may do worse.
- NVIDIA's embedding service timed out before and after these runs, so search with it is not measured.
- A citation is checked by shared words, line by line. It proves the passage is about the same thing, not that every
  detail in the line is right.
