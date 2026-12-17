"""
RAG doubt solver for the Adaptive Science Quiz.

Pipeline for each student doubt:
  1. Retrieve  - embed the doubt (plus the current quiz question for context) with a
                 local Ollama embedding model and pull the closest Q&A pairs from a
                 ChromaDB knowledge base built from science_qa.csv.
  2. Augment   - put the retrieved Q&A pairs, the current quiz question and recent
                 chat turns into a tutor prompt.
  3. Generate  - send the prompt to a local Ollama LLM and return the answer together
                 with the sources it was given.

While the student has not yet answered the current question, the current question's
own Q&A pair is excluded from retrieval and the model is told to give hints only, so
the doubt box cannot be used to get the answer.

Usage:
  python rag.py --build              # (re)build the knowledge base
  python rag.py "why is the sky blue?"
  python rag.py                      # interactive doubt loop
"""
import argparse
import os
import sys

import chromadb
import pandas as pd
import requests

# ==================== CONFIGURATION ====================
OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434")
LLM_MODEL = os.environ.get("RAG_LLM_MODEL", "llama3.1:8b")
EMBED_MODEL = os.environ.get("RAG_EMBED_MODEL", "nomic-embed-text")

KNOWLEDGE_CSV = "science_qa.csv"
RAG_DB_DIR = "rag_db"
COLLECTION_NAME = "science_qa_rag"

TOP_K = 4              # Q&A pairs put into the prompt
MIN_RELEVANCE = 0.45   # cosine similarity; weaker matches are dropped
HISTORY_TURNS = 3      # previous doubt/answer pairs kept for follow-up questions
EMBED_BATCH = 64

# nomic-embed-text is trained with task prefixes; other models ignore them harmlessly.
DOC_PREFIX = "search_document: "
QUERY_PREFIX = "search_query: "

SYSTEM_PROMPT = """You are a patient, encouraging science tutor helping a student during a quiz.
Answer the student's doubt using the numbered reference material you are given.
- Base your answer on the references and cite them like [1] or [2].
- If the references do not cover the doubt, say so briefly, then give a short general
  explanation and label it "(general knowledge, not from the course material)".
- Use simple language, short paragraphs and at most about 150 words.
- Never invent references."""

HINT_MODE_RULE = """HINT MODE - this overrides every rule above, including the general-knowledge rule.
The student has NOT answered the current quiz question yet, so:
- Do not give the answer, definition or explanation that would answer the current quiz
  question, even if asked directly or the doubt is phrased another way.
- If the doubt asks for the answer, say kindly that you will explain it fully once they
  submit, then give ONE guiding hint or a question that gets them thinking.
- You may explain related concepts, as long as they do not give the answer away."""

HINT_MODE_REMINDER = "(Hint mode: do not reveal the answer to the current quiz question.)"

REVIEW_MODE_RULE = """The student has already submitted an answer to the current quiz question,
so you may explain its answer fully. The ideal answer is: {ideal_answer}"""


class OllamaError(RuntimeError):
    """Ollama is not running, or a model is missing."""


# ==================== OLLAMA CLIENT ====================
def _ollama_post(path, payload, timeout):
    try:
        resp = requests.post(f"{OLLAMA_URL}{path}", json=payload, timeout=timeout)
    except requests.ConnectionError as e:
        raise OllamaError(
            f"Cannot reach Ollama at {OLLAMA_URL}. Start the Ollama app or run 'ollama serve'."
        ) from e
    if resp.status_code == 404:
        raise OllamaError(
            f"Ollama model '{payload.get('model')}' not found. Run: ollama pull {payload.get('model')}"
        )
    if not resp.ok:
        raise OllamaError(f"Ollama {path} failed ({resp.status_code}): {resp.text[:300]}")
    return resp.json()


def embed(texts):
    """Embed a list of strings with the Ollama embedding model."""
    data = _ollama_post("/api/embed", {"model": EMBED_MODEL, "input": texts}, timeout=300)
    return data["embeddings"]


def chat(messages, temperature=0.3):
    data = _ollama_post(
        "/api/chat",
        {
            "model": LLM_MODEL,
            "messages": messages,
            "stream": False,
            "options": {"temperature": temperature, "num_ctx": 4096},
        },
        timeout=300,
    )
    return data["message"]["content"].strip()


# ==================== DOUBT SOLVER ====================
class DoubtSolver:
    def __init__(self, csv_path=KNOWLEDGE_CSV, db_dir=RAG_DB_DIR):
        self.df = pd.read_csv(csv_path)
        self.q_col = self._find_column("question")
        self.a_col = self._find_column("answer")
        client = chromadb.PersistentClient(path=db_dir)
        self.collection = client.get_or_create_collection(
            COLLECTION_NAME,
            metadata={"hnsw:space": "cosine", "embed_model": EMBED_MODEL},
        )

    def _find_column(self, name):
        for col in self.df.columns:
            if col.lower() == name:
                return col
        raise KeyError(f"Column '{name}' not found in knowledge CSV")

    def _rows(self):
        for row_idx in range(len(self.df)):
            q = str(self.df[self.q_col].iloc[row_idx]).strip()
            a = str(self.df[self.a_col].iloc[row_idx]).strip()
            if q and a and q.lower() != "nan" and a.lower() != "nan":
                yield row_idx, q, a

    # ---------- indexing ----------
    def build_index(self, rebuild=False):
        """Embed every Q&A pair into ChromaDB. Skips work if the index is already complete."""
        rows = list(self._rows())
        if not rebuild and self.collection.count() == len(rows):
            return self.collection.count()

        existing = self.collection.get(include=[])["ids"]
        if existing:
            self.collection.delete(ids=existing)

        print(f"Building RAG index: {len(rows)} Q&A pairs with '{EMBED_MODEL}'...")
        for start in range(0, len(rows), EMBED_BATCH):
            batch = rows[start:start + EMBED_BATCH]
            docs = [f"Question: {q}\nAnswer: {a}" for _, q, a in batch]
            vectors = embed([DOC_PREFIX + d for d in docs])
            self.collection.add(
                ids=[f"row{r}" for r, _, _ in batch],
                embeddings=vectors,
                documents=docs,
                metadatas=[{"row_index": r, "question": q, "answer": a} for r, q, a in batch],
            )
            print(f"  indexed {min(start + EMBED_BATCH, len(rows))}/{len(rows)}")
        return self.collection.count()

    # ---------- retrieval ----------
    def retrieve(self, query, exclude_rows=(), k=TOP_K):
        exclude_rows = set(exclude_rows)
        [vector] = embed([QUERY_PREFIX + query])
        res = self.collection.query(
            query_embeddings=[vector],
            n_results=k + len(exclude_rows),
            include=["metadatas", "distances"],
        )
        hits = []
        for meta, dist in zip(res["metadatas"][0], res["distances"][0]):
            relevance = 1.0 - dist  # cosine distance -> cosine similarity
            if meta["row_index"] in exclude_rows or relevance < MIN_RELEVANCE:
                continue
            hits.append({
                "row_index": meta["row_index"],
                "question": meta["question"],
                "answer": meta["answer"],
                "relevance": round(relevance, 3),
            })
        return hits[:k]

    # ---------- generation ----------
    def answer(self, doubt, current_question=None, answered=False, history=None):
        """
        Answer a student's doubt.

        current_question: dict with 'row_idx', 'question', 'ideal_answer' (the quiz's
                          current question), or None outside a quiz.
        answered:         whether the student already submitted an answer to it.
        history:          list of {"doubt": ..., "answer": ...} from earlier turns.
        """
        doubt = doubt.strip()
        hint_mode = current_question is not None and not answered

        # Retrieval query: the doubt alone is often vague ("what does that mean?"),
        # so add the current question to anchor it to the topic.
        query = doubt
        if current_question:
            query = f"{current_question['question']}\n{doubt}"
        exclude = [current_question["row_idx"]] if hint_mode else []
        sources = self.retrieve(query, exclude_rows=exclude)

        system = SYSTEM_PROMPT
        if hint_mode:
            system += "\n\n" + HINT_MODE_RULE
        elif current_question:
            system += "\n\n" + REVIEW_MODE_RULE.format(ideal_answer=current_question["ideal_answer"])

        messages = [{"role": "system", "content": system}]
        for turn in (history or [])[-HISTORY_TURNS:]:
            messages.append({"role": "user", "content": turn["doubt"]})
            messages.append({"role": "assistant", "content": turn["answer"]})

        if sources:
            refs = "\n\n".join(
                f"[{i}] Q: {s['question']}\n    A: {s['answer']}" for i, s in enumerate(sources, 1)
            )
        else:
            refs = "(no relevant course material found)"

        prompt = ""
        if current_question:
            prompt += f"Current quiz question: {current_question['question']}\n\n"
        prompt += f"Reference material:\n{refs}\n\nStudent's doubt: {doubt}"
        if hint_mode:
            prompt += f"\n\n{HINT_MODE_REMINDER}"
        messages.append({"role": "user", "content": prompt})

        return {
            "answer": chat(messages),
            "sources": sources,
            "hint_mode": hint_mode,
            "model": LLM_MODEL,
        }


# ==================== CLI ====================
def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser(description="RAG doubt solver over science_qa.csv")
    parser.add_argument("doubt", nargs="?", help="a question to ask; omit for interactive mode")
    parser.add_argument("--build", action="store_true", help="rebuild the knowledge base")
    args = parser.parse_args()

    solver = DoubtSolver()
    count = solver.build_index(rebuild=args.build)
    print(f"Knowledge base ready: {count} Q&A pairs | LLM: {LLM_MODEL} | embeddings: {EMBED_MODEL}\n")
    if args.build and not args.doubt:
        return

    def ask(doubt, history):
        result = solver.answer(doubt, history=history)
        print(result["answer"])
        if result["sources"]:
            print("\nSources:")
            for i, s in enumerate(result["sources"], 1):
                print(f"  [{i}] ({s['relevance']:.2f}) {s['question']}")
        print()
        history.append({"doubt": doubt, "answer": result["answer"]})

    history = []
    if args.doubt:
        ask(args.doubt, history)
        return

    print("Ask a science doubt (blank line to quit).")
    while True:
        try:
            doubt = input("> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not doubt:
            break
        ask(doubt, history)


if __name__ == "__main__":
    main()
