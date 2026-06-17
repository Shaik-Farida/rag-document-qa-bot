from typing import List, Dict


def chunk_text(text: str, chunk_size: int = 500, overlap: int = 100):
    words = text.split()
    chunks = []

    start = 0

    while start < len(words):
        end = start + chunk_size
        chunk = " ".join(words[start:end])

        if chunk.strip():
            chunks.append(chunk)

        start += chunk_size - overlap

    return chunks


def create_chunks(documents: List[Dict], chunk_size: int, overlap: int):
    final_chunks = []

    for doc in documents:
        text_chunks = chunk_text(doc["text"], chunk_size, overlap)

        for i, chunk in enumerate(text_chunks):
            metadata = doc["metadata"].copy()
            metadata["chunk_id"] = i + 1

            final_chunks.append({
                "text": chunk,
                "metadata": metadata
            })

    return final_chunks