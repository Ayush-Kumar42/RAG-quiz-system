"""
Rebuild vector_db/ (the SciBERT collections the quiz uses for topic clustering and
next-question selection).

Script version of feature_extraction.ipynb cell 3: both collections are indexed by
the QUESTION embedding of each preprocessed row, with row_index metadata.

Usage: python build_vector_db.py
"""
import os

import chromadb
import numpy as np
import pandas as pd
import torch
from transformers import AutoModel, AutoTokenizer

CSV_FILE = "preprocessed_science_qa.csv"
VECTOR_DB_DIR = "vector_db"
MODEL_NAME = "allenai/scibert_scivocab_uncased"
BATCH_SIZE = 32


def find_column(df, name):
    for col in df.columns:
        if col.lower() == name:
            return col
    raise KeyError(f"Column '{name}' not found in {CSV_FILE}")


def embed_texts(texts, tokenizer, model, device):
    out = []
    for i in range(0, len(texts), BATCH_SIZE):
        inputs = tokenizer(texts[i:i + BATCH_SIZE], return_tensors="pt", truncation=True,
                           padding=True, max_length=512).to(device)
        with torch.no_grad():
            hidden = model(**inputs).last_hidden_state
        mask = inputs["attention_mask"].unsqueeze(-1).expand(hidden.size()).float()
        pooled = (hidden * mask).sum(dim=1) / torch.clamp(mask.sum(dim=1), min=1e-9)
        out.append(torch.nn.functional.normalize(pooled, p=2, dim=1).cpu().numpy())
        print(f"  embedded {min(i + BATCH_SIZE, len(texts))}/{len(texts)}")
    return np.vstack(out)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Loading SciBERT on {device}...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModel.from_pretrained(MODEL_NAME).to(device).eval()

    df = pd.read_csv(CSV_FILE)
    q_col, a_col = find_column(df, "question"), find_column(df, "answer")
    questions = df[q_col].fillna("").astype(str).tolist()
    answers = df[a_col].fillna("").astype(str).tolist()
    pairs = [
        (i, q.strip(), a.strip()) for i, (q, a) in enumerate(zip(questions, answers))
        if q.strip() and a.strip() and q.strip().lower() != "nan" and a.strip().lower() != "nan"
    ]
    print(f"{len(pairs)} valid Q&A pairs")

    q_emb = embed_texts([q for _, q, _ in pairs], tokenizer, model, device).tolist()

    os.makedirs(VECTOR_DB_DIR, exist_ok=True)
    client = chromadb.PersistentClient(path=VECTOR_DB_DIR)
    for name in ("science_qa_answers", "science_qa_questions"):
        try:
            client.delete_collection(name)
        except Exception:
            pass

    answers_col = client.create_collection(
        "science_qa_answers", metadata={"description": "Answers indexed by question embeddings"})
    questions_col = client.create_collection(
        "science_qa_questions", metadata={"description": "Question embeddings for topic clustering"})

    answers_col.add(
        ids=[f"answer_{r}" for r, _, _ in pairs],
        documents=[a for _, _, a in pairs],
        metadatas=[{"row_index": r, "question": q[:200], "answer_length": len(a.split())}
                   for r, q, a in pairs],
        embeddings=q_emb,
    )
    questions_col.add(
        ids=[f"question_{r}" for r, _, _ in pairs],
        documents=[q for _, q, _ in pairs],
        metadatas=[{"row_index": r, "answer_snippet": a[:200], "question_length": len(q.split())}
                   for r, q, a in pairs],
        embeddings=q_emb,
    )
    print(f"Done: {answers_col.count()} answers, {questions_col.count()} questions in {VECTOR_DB_DIR}/")


if __name__ == "__main__":
    main()
