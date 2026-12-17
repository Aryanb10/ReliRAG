from sentence_transformers import SentenceTransformer
from src.ingestion.pdf_loader import load_pdf
from src.ingestion.chunker import chunk_documents
import numpy as np

model = SentenceTransformer("all-MiniLM-L6-v2")

documents = load_pdf("data/sample.pdf")

chunks = chunk_documents(documents)

if not chunks:
    raise ValueError("No text chunks could be extracted from the PDF.")

texts = [chunk["text"] for chunk in chunks]

print("Generating document embeddings...")

embeddings = model.encode(
    texts,
    normalize_embeddings=True
)

print("Indexed", len(chunks), "chunks.")

while True:

    query = input("\nAsk a question (or type exit): ")

    if query.lower() == "exit":
        break

    query_embedding = model.encode(
        query,
        normalize_embeddings=True
    )

    scores = np.dot(embeddings, query_embedding)

    ranked_indices = np.argsort(scores)[::-1][:3]

    for i in ranked_indices:

        print("\nSimilarity:", round(float(scores[i]), 4))
        print("Source:", chunks[i]["source"])
        print("Page:", chunks[i]["page"])
        print("Text:", chunks[i]["text"])
        print("-" * 60)