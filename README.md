# Study Companion

## 7CS1018 Generative AI

During my 7th semester of B.Tech, the final assessment for the subject Generative AI (7CS1018) was conducted as a hackathon.

### Hackathon problem statement:

Personalized AI Learning Companion for Engineering Students

Develop an intelligent learning assistant that analyzes a student's learning requirements and generates personalized explanations, examples, practice questions, and revision materials based on the prescribed syllabus. 

RAG-based learning assistant with personalized content generation.

### Solution

During the hackathon time period, I built a prototype using python, streamlit, API key's from NVIDIA NIM inside a RAG pipeline architecture with the help of Claude Opus 5.5 and Claude Sonnet 5.5.

After 1 month, I decided to update the project. After planning with Claude Opus 5.6, the final version of the project was completed.

### The final version:

The UI design is recreated from Notion and implemented using Python and Streamlit.

There are 2 Large language models used in this, one is the main model (nvidia/nemotron-3.5-super-vl-120b-a12b) & a backup model (qwen/qwen4-35b-a3b). Both are hosted by NVIDIA, I used free endpoint API keys inside my projects.

Using keyword search, the system finds relevant information from uploaded notes. The model then uses the information from notes to help the user learn about the topic. Other features includes:

1. Creates a day-by-day plan up to exam day.
2. A chat interface with 4 modes: Explanation, Examples, Practice and Revision.
3. Practice section which includes quiz of multiple choice and long sentence with hints, marking and summary.
4. Creates flashcards from choosen topics, brings them back on a schedule and exports them for Anki.
5. Notes section for adding and removing notes for each subject, setting up user's level and interests, deleting a subject after use.
6. Handling multiple subjects in seperate chat, and sections.
7. Citation for each explanation from the notes.

After the implementation, the project was hosted in Streamlit Cloud. Later it was tested and reviewed by my friends.

After completion of implementation, deployement and user testing. The deployement was deleted and project was marked finished.
