import chromadb
from rich import print

from src.config import (
    DATA_DIR,
    CHROMA_DIR,
    COLLECTION_NAME,
    EMBEDDING_MODEL_NAME,
    CHUNK_SIZE,
    CHUNK_OVERLAP
)
from src.document_loader import load_documents
from src.chunker import create_chunks
from src.embedder import Embedder


def main():
    print("[bold blue]Starting document indexing...[/bold blue]")

    documents = load_documents(DATA_DIR)
    print(f"Loaded {len(documents)} document pages/sections.")

    chunks = create_chunks(
        documents,
        chunk_size=CHUNK_SIZE,
        overlap=CHUNK_OVERLAP
    )
    print(f"Created {len(chunks)} chunks.")

    texts = [chunk["text"] for chunk in chunks]
    metadatas = [chunk["metadata"] for chunk in chunks]
    ids = [
        f"{metadata['source']}_page_{metadata['page']}_chunk_{metadata['chunk_id']}"
        for metadata in metadatas
    ]

    embedder = Embedder(EMBEDDING_MODEL_NAME)
    embeddings = embedder.embed_texts(texts)

    client = chromadb.PersistentClient(path=str(CHROMA_DIR))

    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"}
    )

    collection.add(
        ids=ids,
        documents=texts,
        metadatas=metadatas,
        embeddings=embeddings
    )

    print("[bold green]Indexing completed successfully![/bold green]")
    print(f"Vector database saved to: {CHROMA_DIR}")


if __name__ == "__main__":
    main()