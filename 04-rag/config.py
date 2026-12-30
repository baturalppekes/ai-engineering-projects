import os
from pathlib import Path

from dotenv import load_dotenv


BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

DOCUMENTS_DIR = Path(
    os.getenv("DOCUMENTS_DIR", str(BASE_DIR / "data" / "sample_docs"))
)
CHROMA_DIR = Path(
    os.getenv("CHROMA_DIR", str(BASE_DIR / "data" / "chroma"))
)

COLLECTION_NAME = os.getenv("CHROMA_COLLECTION", "enterprise_knowledge")
EMBEDDING_MODEL_NAME = os.getenv(
    "EMBEDDING_MODEL",
    "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
)

CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "500"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "80"))
