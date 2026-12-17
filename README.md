# RAG Quiz System

An adaptive science quiz with a built-in AI tutor. Students answer open-ended science
questions, get graded by semantic similarity, and can ask the tutor doubts at any point.
The tutor answers with **Retrieval-Augmented Generation (RAG)**, using a local LLM run by
[Ollama](https://ollama.com), so nothing leaves your machine.

## Features

- **Adaptive questioning.** The quiz keeps asking related questions until a topic is
  mastered, then moves to a new topic.
- **Semantic grading.** SciBERT embeddings compare the student's answer with the ideal
  answer, and the score is turned into a grade (A+ to F).
- **RAG doubt solver.** The student asks a question in plain language, the system pulls
  the most relevant Q&A pairs from the knowledge base, and a local LLM writes an answer
  that cites them.
- **Hint mode.** Until the student submits an answer, the tutor won't reveal the answer
  to the current question. It gives hints instead. After the student submits, it can
  explain the answer fully.
- **Per-student progress.** Each student's progress is saved as JSON.

## How the RAG pipeline works

```
Student doubt ──► embed (nomic-embed-text) ──► ChromaDB similarity search
                                                       │
                                     top-4 relevant Q&A pairs from science_qa.csv
                                                       ▼
              prompt = tutor rules + current question + references + chat history
                                                       ▼
                                         llama3.1:8b (Ollama) ──► answer + sources
```

1. **Retrieve.** The doubt, plus the current quiz question for context, is embedded and
   matched against 980 science Q&A pairs stored in `rag_db/`.
2. **Augment.** The matching pairs go into the prompt as numbered references, along
   with the last few doubt/answer turns so follow-up questions work.
3. **Generate.** The local LLM writes a short answer that cites its references, e.g. `[1]`.

In hint mode, the current question's own Q&A pair is left out of retrieval, and the
prompt tells the model not to give the answer away.

## Project structure

| File | Purpose |
|---|---|
| `app.py` | Flask web app: quiz API, `/api/ask` doubt endpoint, and the web UI |
| `rag.py` | RAG doubt solver (indexing, retrieval, prompting, Ollama calls). Also works as a CLI |
| `build_vector_db.py` | Builds the SciBERT `vector_db/` used for topic clustering and next-question selection |
| `adaptive_learning.py` | Command-line version of the adaptive quiz |
| `models.py` | LSTM/GRU encoder experiments with grid search |
| `test.py` | Evaluation suite for the quiz system |
| `topic_distribution.py` | Topic analysis of the question bank |
| `*.ipynb` | Dataset analysis, preprocessing and feature extraction notebooks |
| `science_qa.csv` | Knowledge base: 980 science question/answer pairs |

## Setup

### 1. Install Ollama and pull the models

Install Ollama from [ollama.com/download](https://ollama.com/download) (on Windows:
`winget install Ollama.Ollama`), then run:

```bash
ollama pull llama3.1:8b         # chat model, ~4.9 GB
ollama pull nomic-embed-text    # embedding model, ~270 MB
```

`llama3.1:8b` runs comfortably on a GPU with 8 GB of VRAM. On smaller machines, use
`llama3.2:3b` (see [Configuration](#configuration)).

### 2. Install the Python dependencies

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows  (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
```

### 3. Generate the data files

`preprocessed_science_qa.csv` comes from `preprocessing.ipynb`. Run that notebook first,
then build the SciBERT vector database:

```bash
python build_vector_db.py
```

The RAG index (`rag_db/`) is built automatically the first time the app or `rag.py` runs.

### 4. Run

```bash
python app.py
```

Open http://localhost:5000, enter a student ID and start the quiz. Use the
**Ask a Doubt** panel at any time.

The first doubt can take a minute or two while Ollama loads the model into memory.
After that, answers take a few seconds.

### Terminal-only doubt chat

```bash
python rag.py                          # interactive
python rag.py "why do plants need sunlight?"
python rag.py --build                  # rebuild the RAG index
```

## Configuration

Set these environment variables to change models or the server address:

| Variable | Default |
|---|---|
| `RAG_LLM_MODEL` | `llama3.1:8b` |
| `RAG_EMBED_MODEL` | `nomic-embed-text` |
| `OLLAMA_URL` | `http://localhost:11434` |

If you change `RAG_EMBED_MODEL`, rebuild the index with `python rag.py --build`.

## API

| Method | Endpoint | Body | Description |
|---|---|---|---|
| POST | `/api/start` | `{"student_id": "..."}` | Start a session and get the first question |
| POST | `/api/submit` | `{"answer": "..."}` | Grade the answer |
| POST | `/api/next` | | Get the next question (adaptive) |
| POST | `/api/ask` | `{"doubt": "..."}` | Ask the RAG tutor; returns `answer`, `sources`, `hint_mode` |
| GET | `/api/progress` | | Progress summary |
| POST | `/api/reset` | | Reset the student's progress |

## Known limitations

- **Hint mode depends on the prompt.** The model is instructed not to reveal answers, but
  the instruction can't be strictly enforced. Also, the Flask session cookie is signed,
  not encrypted, and it contains the current question's ideal answer.
- **Grading is similarity-based.** SciBERT similarity measures how alike two texts are,
  not whether an answer is correct, so vague answers can still score moderately.
- **An 8B local model can make mistakes,** especially when it goes beyond the reference
  material. It labels such answers as general knowledge.
