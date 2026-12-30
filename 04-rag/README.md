# 04 — Enterprise Knowledge Assistant: RAG Ingestion

This project is a practical implementation of a document-based knowledge assistant. I am starting with the part every RAG application needs: loading company documents, splitting their text, creating embeddings, and storing the results in a persistent vector database.

The first version uses fictional IT, HR, and Finance documents. They are included so the project can be tested without using confidential company information.

## What the first version does

1. Reads PDF, Word (DOCX), plain text (TXT), and Markdown (MD) files from `data/sample_docs/`.
2. Extracts text and attaches source metadata such as document name, department, file type, and PDF page number.
3. Splits long text into smaller chunks with a configurable overlap.
4. Converts each chunk into an embedding using a multilingual Sentence Transformers model.
5. Stores the text, embedding, and metadata in a local Chroma collection.
6. Replaces the indexed chunks for a document when that document is ingested again.

This is the document-ingestion and indexing part of RAG. The question-answering API and LLM generation stage will be added in later steps.

## Project structure

```text
04-rag/
├── README.md
├── requirements.txt
├── .env.example
├── .gitignore
├── config.py
├── ingestion.py
├── chunking.py
├── indexing.py
├── run_ingestion.py
└── data/
    ├── chroma/                 # Created locally; ignored by Git
    └── sample_docs/
        ├── IT/
        ├── HR/
        └── Finance/
```

## Technology choices

| Component | Choice | Why it is used |
|---|---|---|
| PDF reading | pypdf | Extracts text and page numbers from PDFs. |
| Word reading | python-docx | Reads paragraphs and tables from DOCX files. |
| Document format | LangChain Document | Keeps page text together with metadata. |
| Chunking | RecursiveCharacterTextSplitter | Splits long documents into smaller, overlapping pieces. |
| Embeddings | Hugging Face Sentence Transformers | Runs an embedding model locally without a paid API. |
| Embedding model | `paraphrase-multilingual-MiniLM-L12-v2` | Supports multilingual text, including Turkish and English. |
| Vector store | Chroma | Stores vectors, original chunk text, and metadata on local disk. |

The same embedding model must be used for both document chunks and future user queries. Do not mix vectors produced by different embedding models in one collection.

## 1. Set up the environment on Windows

Python 3.12 is the recommended starting point for this project.

Open PowerShell in the `04-rag` folder and create a Pipenv environment:

```powershell
py -3.12 -m pipenv --python 3.12
py -3.12 -m pipenv install -r requirements.txt
```

Create your local configuration file:

```powershell
Copy-Item .env.example .env
```

The default settings are already suitable for the sample project. The local `.env` file is ignored by Git.

If you prefer a standard virtual environment instead of Pipenv:

```powershell
py -3.12 -m venv .venv
.venv\\Scripts\\Activate.ps1
python -m pip install -r requirements.txt
```

## 2. Add documents

Place documents in the sample document directory. The first subfolder is used as the department metadata.

```text
data/sample_docs/
├── IT/
│   ├── VPN_Access_Policy.pdf
│   └── Password_Reset_Guide.docx
├── HR/
│   └── Leave_Policy.pdf
└── Finance/
    └── Travel_Expense_Policy.txt
```

Supported file extensions are `.pdf`, `.docx`, `.txt`, and `.md`.

The included documents are fictional training examples. Do not add confidential company documents, personal data, customer records, passwords, or API keys to this public repository.

Scanned PDFs that contain only page images may not produce text with pypdf. OCR support is not included in this first version.

## 3. Configure the pipeline

Copy `.env.example` to `.env` and adjust the settings if needed:

| Variable | Default | Meaning |
|---|---|---|
| `DOCUMENTS_DIR` | `data/sample_docs` | Folder containing source documents. |
| `CHROMA_DIR` | `data/chroma` | Local persistent Chroma storage. |
| `CHROMA_COLLECTION` | `enterprise_knowledge` | Chroma collection name. |
| `EMBEDDING_MODEL` | `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` | Embedding model downloaded from Hugging Face. |
| `CHUNK_SIZE` | `500` | Target chunk length in tokens. |
| `CHUNK_OVERLAP` | `80` | Number of overlapping tokens between chunks. |

These chunk settings are starting values, not universal best settings. Different document types may need different chunk sizes. I will compare retrieval results and adjust them as the project grows.

## 4. Run document ingestion

With Pipenv:

```powershell
py -3.12 -m pipenv run python run_ingestion.py
```

With the standard virtual environment:

```powershell
python run_ingestion.py
```

On the first run, Sentence Transformers downloads the embedding model from Hugging Face. An internet connection is needed for that initial download. Once cached, the model can run locally.

The script prints the loaded document count, chunk count, and number of chunks indexed. Chroma data is saved to `data/chroma/` and remains available across runs.

## 5. How the code is organized

### `config.py`

Reads local settings from `.env` and defines paths, collection name, embedding model, and chunking parameters.

### `ingestion.py`

Contains the file readers. Each PDF page becomes a LangChain `Document` with its source and page number. DOCX, TXT, and MD files are also converted into Document objects. Department is inferred from the first folder under the document directory.

### `chunking.py`

Uses `RecursiveCharacterTextSplitter.from_tiktoken_encoder()` to split documents. The splitter tries to preserve natural text boundaries while keeping chunks near the configured token size. Metadata is carried into the resulting chunks.

### `indexing.py`

Loads the local embedding model and creates a persistent Chroma vector store. Each chunk is embedded and stored with its original text and metadata. Before indexing a source again, the pipeline deletes the previous chunks for that source to avoid keeping duplicate versions.

### `run_ingestion.py`

Connects the modules and runs the full ingestion pipeline from the terminal.

## 6. Concepts covered

By implementing this stage, I am practising:

- Document loading and text extraction.
- LangChain Document objects and metadata.
- Chunk size and chunk overlap.
- Multilingual text embeddings.
- Vector dimensions and embedding normalization.
- Persistent vector storage with Chroma.
- Deterministic chunk IDs and re-indexing.
- Separating ingestion, chunking, configuration, and indexing code.

## 7. Current limitations

This is the first working ingestion stage, not yet a complete enterprise RAG product.

- It does not answer user questions yet.
- It does not include the LLM generation step.
- It does not include user login or department-based access enforcement.
- It does not process scanned PDF pages with OCR.
- It replaces chunks when an existing source is re-ingested, but does not yet remove indexed sources that have been deleted from the input folder.
- It uses local Chroma persistence. The database directory is intentionally excluded from Git and can be rebuilt from the source documents.

Access filtering must be enforced in the backend before this system is used with real company data. Metadata alone is not an authorization system.

## Next steps

1. Add a retrieval module that searches Chroma using a user's question.
2. Return the most relevant chunks together with their source and page metadata.
3. Add a local LLM through Ollama and generate answers from retrieved context.
4. Include source citations in the final answer and test what happens when the documents do not contain the answer.
5. Add a simple user interface, then authentication and department-level authorization.

The purpose of this project is to learn how the pieces of a RAG application fit together by building them, testing them, and documenting what works.
