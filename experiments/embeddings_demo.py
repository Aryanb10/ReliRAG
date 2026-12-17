from sentence_transformers import SentenceTransformer

model = SentenceTransformer("all-MiniLM-L6-v2")

sentences = [
    "I love playing football",
    "I enjoy playing soccer",
    "Python is a programming language",
    "The weather is pleasant today"
]

embeddings = model.encode(sentences)

for sentence, embedding in zip(sentences, embeddings):
    print("Sentence:", sentence)
    print("Dimensions:", embedding.shape)
    print("First 5 values:", embedding[:5])
    print()