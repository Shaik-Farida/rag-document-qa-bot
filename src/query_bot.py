import chromadb
import ollama
from rich import print
from rich.panel import Panel

from src.config import (
    CHROMA_DIR,
    COLLECTION_NAME,
    EMBEDDING_MODEL_NAME,
    LLM_MODEL_NAME,
    TOP_K
)
from src.embedder import Embedder


SYSTEM_PROMPT = """
You are a document Q&A assistant.

Rules:
1. Answer only using the provided context.
2. If the answer is not present in the context, say:
   "I could not find this information in the provided documents."
3. Include source citations using filename and page number.
4. Do not use outside knowledge.
"""


def build_context(results):
    context_blocks = []

    documents = results["documents"][0]
    metadatas = results["metadatas"][0]

    for i, (doc, meta) in enumerate(zip(documents, metadatas), start=1):
        source = meta.get("source", "Unknown")
        page = meta.get("page", "N/A")
        chunk_id = meta.get("chunk_id", "N/A")

        context_blocks.append(
            f"[Source {i}] File: {source}, Page: {page}, Chunk: {chunk_id}\n{doc}"
        )

    return "\n\n".join(context_blocks)


def generate_answer(question: str, context: str):
    user_prompt = f"""
Context:
{context}

Question:
{question}

Answer with citations:
"""

    response = ollama.chat(
        model=LLM_MODEL_NAME,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt}
        ]
    )

    return response["message"]["content"]


def show_sources(results):
    documents = results["documents"][0]
    metadatas = results["metadatas"][0]
    distances = results["distances"][0]

    print("\n[bold yellow]Retrieved Source Chunks:[/bold yellow]")

    for i, (doc, meta, distance) in enumerate(zip(documents, metadatas, distances), start=1):
        source = meta.get("source", "Unknown")
        page = meta.get("page", "N/A")
        chunk_id = meta.get("chunk_id", "N/A")

        snippet = doc[:500] + "..." if len(doc) > 500 else doc

        print(Panel(
            f"[bold]File:[/bold] {source}\n"
            f"[bold]Page:[/bold] {page}\n"
            f"[bold]Chunk:[/bold] {chunk_id}\n"
            f"[bold]Distance:[/bold] {distance:.4f}\n\n"
            f"{snippet}",
            title=f"Source {i}"
        ))


def main():
    print("[bold blue]Document Q&A Bot started[/bold blue]")
    print("Type your question. Type 'exit' to quit.\n")

    embedder = Embedder(EMBEDDING_MODEL_NAME)

    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    collection = client.get_collection(name=COLLECTION_NAME)

    while True:
        question = input("\nAsk a question: ").strip()

        if not question:
            print("Please enter a valid question.")
            continue

        if question.lower() in ["exit", "quit"]:
            print("Goodbye!")
            break

        query_embedding = embedder.embed_query(question)

        results = collection.query(
            query_embeddings=[query_embedding],
            n_results=TOP_K,
            include=["documents", "metadatas", "distances"]
        )

        context = build_context(results)
        answer = generate_answer(question, context)

        print("\n[bold green]Answer:[/bold green]")
        print(Panel(answer))

        show_sources(results)


if __name__ == "__main__":
    main()