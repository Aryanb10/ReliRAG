from sentence_transformers import SentenceTransformer
import numpy as np

model = SentenceTransformer("all-MiniLM-L6-v2")

documents = [
    "Employees receive 24 paid leaves every year.",
    "Employees can work from home twice a week.",
    "The company provides health insurance.",
    "Unused vacation days can be carried forward.",
    "Employees receive their salary on the first day of every month."
]

# Generate document embeddings
document_embeddings = model.encode(
    documents,
    normalize_embeddings=True
)

# User question
query = input("Ask a question: ")

# Generate query embedding
query_embedding = model.encode(
    query,
    normalize_embeddings=True
)

# Calculate cosine similarity
similarities = np.dot(
    document_embeddings,
    query_embedding
)

# Sort documents by similarity
ranked_indices = np.argsort(similarities)[::-1]

print("\nTop 3 relevant documents:\n")

for i in ranked_indices[:3]:
    print("Document:", documents[i])
    print("Similarity:", round(float(similarities[i]), 4))
    print()