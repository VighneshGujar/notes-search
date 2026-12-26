# notes-search
Finds the paragraph in your study notes that best matches a question.

## Run
    pip install -r requirements.txt
    python search.py "what is a primary key"

Add your own `.txt` files to `notes/`, with a blank line between paragraphs.

## How it works
Each paragraph and the question become TF-IDF vectors, ranked by cosine similarity.

## Limitations
It matches words, not meaning, so synonyms are missed. It does not generate answers.

## Next steps
- Compare with sentence embeddings
- Add PDF support and a web interface
