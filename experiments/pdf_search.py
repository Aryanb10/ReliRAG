from pathlib import Path
from sentence_transformers import SentenceTransformer
from src.ingestion.pdf_loader import load_pdf
from src.ingestion.chunker import chunk_documents
import numpy as np


# Define the project root and PDF path
BASE_DIR = Path(__file__).resolve().parents[1]
PDF_PATH = BASE_DIR / "data" / "sample.pdf"


# Check whether the PDF exists
if not PDF_PATH.is_file():
    raise FileNotFoundError(
        f"Please add a sample PDF at {PDF_PATH}"
    )


# Load and extract PDF content
print("Loading PDF...")

documents = load_pdf(PDF_PATH)


# Divide documents into overlapping chunks
chunks = chunk_documents(documents)

if not chunks:
    raise ValueError(
        "No text chunks could be extracted from the PDF."
    )


# Load the embedding model
print("Loading embedding model...")

model = SentenceTransformer("all-MiniLM-L6-v2")


# Extract text from chunks
texts = [chunk["text"] for chunk in chunks]


# Generate normalized document embeddings
print("Generating document embeddings...")

embeddings = model.encode(
    texts,
    normalize_embeddings=True
)


# Display indexing information
print("\n" + "=" * 60)
print("ReliRAG - Semantic Document Retrieval")
print("=" * 60)
print("PDF:", PDF_PATH.name)
print("Extracted pages:", len(documents))
print("Indexed chunks:", len(chunks))
print("Embedding dimensions:", embeddings.shape[1])
print("=" * 60)


# Interactive semantic search
while True:

    query = input("\nAsk a question (or type exit): ").strip()

    # Exit the application
    if query.lower() == "exit":
        print("\nExiting ReliRAG. Goodbye!")
        break

    # Handle empty queries
    if not query:
        print("Please enter a valid question.")
        continue

    # Generate query embedding
    query_embedding = model.encode(
        query,
        normalize_embeddings=True
    )

    # Calculate cosine similarity
    scores = np.dot(embeddings, query_embedding)

    # Retrieve the top 3 most relevant chunks
    ranked_indices = np.argsort(scores)[::-1][:3]

    print("\nTop Relevant Results:")
    print("=" * 60)

    for rank, i in enumerate(ranked_indices, start=1):

        print(f"\nResult #{rank}")
        print("Similarity:", round(float(scores[i]), 4))
        print("Chunk ID:", chunks[i]["chunk_id"])
        print("Source:", chunks[i]["source"])
        print("Page:", chunks[i]["page"])
        print("\nText:", chunks[i]["text"])
        print("-" * 60)