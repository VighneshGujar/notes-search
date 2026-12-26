"""Ask a question and get the closest paragraphs from your notes."""
import sys
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


def load_chunks(folder):
    """Split every .txt file into paragraphs, remembering the file name."""
    chunks = []
    for path in sorted(Path(folder).glob("*.txt")):
        for para in path.read_text(encoding="utf-8").split("\n\n"):
            if para.strip():
                chunks.append((path.name, para.strip()))
    return chunks


def search(question, chunks, top_k=2):
    """Return up to top_k (score, file, paragraph) matches, best first."""
    if not chunks:
        return []
    vectorizer = TfidfVectorizer(stop_words="english")
    matrix = vectorizer.fit_transform(text for _, text in chunks)
    scores = cosine_similarity(vectorizer.transform([question]), matrix)[0]
    ranked = sorted(zip(scores, chunks), reverse=True)[:top_k]
    return [(float(s), name, text) for s, (name, text) in ranked if s > 0]


if __name__ == "__main__":
    question = " ".join(sys.argv[1:]) or input("Question: ")
    results = search(question, load_chunks(Path(__file__).parent / "notes"))
    if not results:
        print("No matching notes found.")
    for score, name, text in results:
        print(f"[{name} | score {score:.2f}]\n{text}\n")
