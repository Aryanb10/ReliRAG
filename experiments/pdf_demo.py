from src.ingestion.pdf_loader import load_pdf
from src.ingestion.chunker import chunk_documents

documents = load_pdf("data/sample.pdf")

chunks = chunk_documents(documents)

print("Total extracted pages:", len(documents))
print("Total chunks:", len(chunks))

print("\nFirst 3 chunks:\n")

for chunk in chunks[:3]:

    print("Chunk ID:", chunk["chunk_id"])
    print("Source:", chunk["source"])
    print("Page:", chunk["page"])
    print("Text:", chunk["text"])
    print("-" * 60)