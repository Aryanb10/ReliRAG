def chunk_documents(documents, chunk_size=100, overlap=20):

    if chunk_size <= 0 or not 0 <= overlap < chunk_size:
        raise ValueError("Invalid chunk size or overlap")

    chunks = []

    for document in documents:

        words = document["text"].split()

        start = 0

        while start < len(words):

            end = start + chunk_size

            chunk_text = " ".join(words[start:end])

            chunks.append({
                "chunk_id": len(chunks),
                "text": chunk_text,
                "page": document["page"],
                "source": document["source"]
            })

            if end >= len(words):
                break

            start = end - overlap

    return chunks