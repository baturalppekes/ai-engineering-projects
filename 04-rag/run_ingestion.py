from config import (
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    DOCUMENTS_DIR
)
from chunking import split_documents
from indexing import (
    create_embedding_model,
    create_vector_store,
    index_documents
)
from ingestion import load_documents


def main():
    print(f"Reading documents from: {DOCUMENTS_DIR}")
    documents = load_documents(DOCUMENTS_DIR)
    print(f"Loaded {len(documents)} document(s).")

    chunks = split_documents(
        documents,
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP
    )
    print(f"Created {len(chunks)} chunk(s).")

    embedding_model = create_embedding_model()
    vector_store = create_vector_store(embedding_model)

    indexed_count = index_documents(vector_store, chunks)

    print(f"\nIngestion complete. Indexed {indexed_count} chunk(s).")
    from config import CHROMA_DIR
    print(f"Chroma data is stored in: {CHROMA_DIR}")


if __name__ == "__main__":
    main()
