"""
Simple RAG Document Q&A - Project 1 for Rahul's portfolio.

This is a learning project. It uses only Python standard library,
so it runs anywhere without installing packages.

How it works (the RAG idea, in simple steps):
1. Load documents from the sample_docs folder.
2. Split each document into small pieces called "chunks".
3. Turn words into numbers with TF-IDF (important words get more weight).
4. For a question, find the chunks most similar to the question.
5. Answer using sentences from those chunks, with the source file name.

Note: This version does retrieval + extractive answering. It does not call
an LLM. A real company RAG system would send the found chunks to an LLM
(like ChatGPT) to write the final answer. That is the next learning step.
"""

import argparse
import math
import re
from collections import Counter
from pathlib import Path

STOP_WORDS = {
    "a", "an", "the", "is", "are", "was", "were", "what", "why", "how",
    "when", "where", "who", "which", "do", "does", "did", "can", "could",
    "in", "on", "of", "to", "for", "and", "or", "with", "by", "at",
    "from", "it", "this", "that", "i", "you", "we", "they", "me", "my",
}


def _stem(word):
    """Very simple stemming: documents/document, checks/check become equal."""
    for suffix in ("ing", "ed", "es", "s"):
        if word.endswith(suffix) and len(word) - len(suffix) >= 3:
            return word[: -len(suffix)]
    return word


def tokenize(text):
    """Split text into simple lowercase words, removing stop words."""
    words = re.findall(r"[a-z0-9]+", text.lower())
    return [_stem(w) for w in words if w not in STOP_WORDS and len(w) > 1]


def split_into_chunks(text, max_words=60):
    """Split a document into small chunks of about max_words words."""
    sentences = re.split(r"(?<=[.!?])\s+", text.strip())
    chunks, current = [], []
    for sentence in sentences:
        if not sentence.strip():
            continue
        current.append(sentence.strip())
        if len(" ".join(current).split()) >= max_words:
            chunks.append(" ".join(current))
            current = []
    if current:
        chunks.append(" ".join(current))
    return chunks


class RagIndex:
    """A tiny TF-IDF search index over document chunks."""

    def __init__(self):
        self.chunks = []       # list of {"source": file name, "text": chunk}
        self.vectors = []      # TF-IDF vector for each chunk
        self.idf = {}          # word -> importance weight

    def add_document(self, source, text):
        for chunk in split_into_chunks(text):
            self.chunks.append({"source": source, "text": chunk})

    def build(self):
        # Count in how many chunks each word appears (document frequency).
        doc_freq = Counter()
        chunk_words = []
        for chunk in self.chunks:
            words = tokenize(chunk["text"])
            chunk_words.append(words)
            doc_freq.update(set(words))

        total = len(self.chunks)
        self.idf = {
            word: math.log((total + 1) / (count + 1)) + 1
            for word, count in doc_freq.items()
        }
        self.vectors = [self._vectorize(words) for words in chunk_words]

    def _vectorize(self, words):
        counts = Counter(words)
        vector = {w: c * self.idf.get(w, 0) for w, c in counts.items()}
        length = math.sqrt(sum(v * v for v in vector.values())) or 1.0
        return {w: v / length for w, v in vector.items()}

    def search(self, question, top_k=3):
        """Return the top_k chunks most similar to the question."""
        q_vector = self._vectorize(tokenize(question))
        scored = []
        for chunk, vector in zip(self.chunks, self.vectors):
            score = sum(q_vector.get(w, 0) * v for w, v in vector.items())
            if score > 0:
                scored.append((score, chunk))
        scored.sort(key=lambda item: item[0], reverse=True)
        if not scored:
            return []
        # Keep only chunks reasonably close to the best match.
        best_score = scored[0][0]
        return [item for item in scored if item[0] >= 0.35 * best_score][:top_k]

    def answer(self, question, top_k=3):
        """Answer a question from the documents, with sources."""
        results = self.search(question, top_k=top_k)
        if not results:
            return ("I could not find this in the documents. "
                    "Please ask about the topics in the sample_docs folder.")

        question_words = set(tokenize(question))
        lines = []
        for _score, chunk in results:
            # Pick the sentence in the chunk that matches the question best.
            sentences = re.split(r"(?<=[.!?])\s+", chunk["text"])
            best = max(
                sentences,
                key=lambda s: len(question_words & set(tokenize(s))),
            )
            lines.append(f"- {best.strip()} (Source: {chunk['source']})")
        return "\n".join(lines)


def load_index(docs_folder):
    index = RagIndex()
    folder = Path(docs_folder)
    for path in sorted(folder.glob("*.txt")):
        index.add_document(path.name, path.read_text(encoding="utf-8"))
    index.build()
    return index


def main():
    parser = argparse.ArgumentParser(description="Simple RAG Document Q&A")
    parser.add_argument("--question", help="Ask one question and exit")
    parser.add_argument(
        "--docs",
        default=str(Path(__file__).parent / "sample_docs"),
        help="Folder with .txt documents",
    )
    args = parser.parse_args()

    index = load_index(args.docs)
    print(f"Loaded {len(index.chunks)} chunks from {args.docs}")

    if args.question:
        print(f"\nQuestion: {args.question}")
        print(index.answer(args.question))
        return

    print("Ask a question. Type 'exit' to stop.")
    while True:
        question = input("\nYour question: ").strip()
        if question.lower() in {"exit", "quit", ""}:
            break
        print(index.answer(question))


if __name__ == "__main__":
    main()
