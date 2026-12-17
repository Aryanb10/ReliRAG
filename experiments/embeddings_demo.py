from sentence_transformers import SentenceTransformer

# Load a pretrained embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")

# Sample sentences
sentences = [
    "I love playing football",
    "I enjoy playing soccer",
    "Python is a programming language",
    "The weather is pleasant today"
]

# Convert sentences into embeddings
embeddings = model.encode(sentences)

# Display results
for sentence, embedding in zip(sentences, embeddings):
    print("Sentence:", sentence)
    print("Embedding shape:", embedding.shape)
    print("First 5 values:", embedding[:5])
    print()