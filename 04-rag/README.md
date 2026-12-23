# 04 — Chat with PDFs Using RAG

Build a document question-answering application that retrieves relevant PDF passages and generates answers grounded in those sources.

## Objective

This project is part of my hands-on journey to strengthen my AI Engineering skills. The objective is to implement the concept, understand the underlying components, and document the technical decisions and lessons learned.

## Key Learning Topics

- Document loading and PDF text extraction
- Chunking and chunk-size trade-offs
- Embedding documents and queries
- Storing and retrieving vectors with Chroma
- Top-k retrieval and relevance
- Grounded prompting and reducing unsupported answers
- Returning source references and citations

## Planned Deliverables

- [ ] A PDF ingestion and indexing pipeline
- [ ] A Chroma-backed retrieval component
- [ ] A question-answering flow with source citations

## Technology Stack

- Python
- LLM API
- Sentence Transformers
- Chroma
- PDF processing libraries

## Project Structure

The implementation and supporting materials will be added here as the project develops. A typical structure may look like:

```text
04-rag/
├── README.md
├── requirements.txt
├── .env.example
└── src/
    └── ...
```

## Setup

Setup instructions will be added once the implementation and dependencies are in place. Do not commit API keys or other secrets; use environment variables and a local `.env` file.

## Notes and Lessons Learned

I will use this section to document implementation notes, challenges, experiments, and what I learn while building the project.

## Status

**Planned / In progress** — this README describes the learning objectives and intended implementation. It will be updated as the project is built.
