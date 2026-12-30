import hashlib
from collections import defaultdict

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings

from config import (
    CHROMA_DIR,
    COLLECTION_NAME,
    EMBEDDING_MODEL_NAME
)


def create_embedding_model() -> HuggingFaceEmbeddings:
    return HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL_NAME,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True}
    )


def create_vector_store(embedding_model: HuggingFaceEmbeddings) -> Chroma:
    CHROMA_DIR.mkdir(parents=True, exist_ok=True)

    return Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embedding_model,
        persist_directory=str(CHROMA_DIR)
    )


def _make_chunk_id(source: str, chunk_index: int, content: str) -> str:
    value = f"{source}|{chunk_index}|{content}"
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def index_documents(
    vector_store: Chroma,
    chunks: list[Document]
) -> int:
    chunks_by_source = defaultdict(list)

    for chunk in chunks:
        source = chunk.metadata.get("source", "unknown")
        chunks_by_source[source].append(chunk)

    indexed_count = 0

    for source, source_chunks in chunks_by_source.items():
        vector_store.delete(where={"source": source})

        chunk_ids = []

        for chunk_index, chunk in enumerate(source_chunks):
            chunk.metadata = {
                **chunk.metadata,
                "chunk_index": chunk_index
            }
            chunk_ids.append(
                _make_chunk_id(
                    source,
                    chunk_index,
                    chunk.page_content
                )
            )

        vector_store.add_documents(
            documents=source_chunks,
            ids=chunk_ids
        )

        indexed_count += len(source_chunks)
        print(f"Indexed {len(source_chunks)} chunk(s): {source}")

    return indexed_count
