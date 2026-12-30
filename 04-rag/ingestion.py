from pathlib import Path

from docx import Document as WordDocument
from pypdf import PdfReader
from langchain_core.documents import Document


def _get_metadata(file_path: Path, input_dir: Path, file_type: str) -> dict:
    relative_path = file_path.relative_to(input_dir)
    department = relative_path.parts[0] if len(relative_path.parts) > 1 else "General"

    return {
        "source": relative_path.as_posix(),
        "department": department,
        "file_type": file_type
    }


def _read_pdf(file_path: Path, input_dir: Path) -> list[Document]:
    documents = []
    reader = PdfReader(str(file_path))
    base_metadata = _get_metadata(file_path, input_dir, "pdf")

    for page_number, page in enumerate(reader.pages, start=1):
        page_text = page.extract_text() or ""

        if not page_text.strip():
            print(f"Skipping empty or image-only page: {file_path.name}, page {page_number}")
            continue

        metadata = {**base_metadata, "page": page_number}
        documents.append(
            Document(page_content=page_text, metadata=metadata)
        )

    return documents


def _read_docx(file_path: Path, input_dir: Path) -> list[Document]:
    word_file = WordDocument(str(file_path))

    paragraphs = [
        paragraph.text.strip()
        for paragraph in word_file.paragraphs
        if paragraph.text.strip()
    ]

    table_rows = []
    for table in word_file.tables:
        for row in table.rows:
            values = [cell.text.strip() for cell in row.cells]
            table_rows.append(" | ".join(value for value in values if value))

    content = "\n".join(paragraphs + table_rows).strip()

    if not content:
        return []

    metadata = _get_metadata(file_path, input_dir, "docx")
    return [Document(page_content=content, metadata=metadata)]


def _read_text(file_path: Path, input_dir: Path) -> list[Document]:
    content = file_path.read_text(encoding="utf-8", errors="replace").strip()

    if not content:
        return []

    file_type = file_path.suffix.lower().lstrip(".")
    metadata = _get_metadata(file_path, input_dir, file_type)
    return [Document(page_content=content, metadata=metadata)]


def load_documents(input_dir: Path) -> list[Document]:
    if not input_dir.exists():
        raise FileNotFoundError(f"Document directory does not exist: {input_dir}")

    documents = []
    supported_extensions = {".pdf", ".docx", ".txt", ".md"}

    for file_path in sorted(input_dir.rglob("*")):
        if not file_path.is_file() or file_path.suffix.lower() not in supported_extensions:
            continue

        try:
            if file_path.suffix.lower() == ".pdf":
                loaded = _read_pdf(file_path, input_dir)
            elif file_path.suffix.lower() == ".docx":
                loaded = _read_docx(file_path, input_dir)
            else:
                loaded = _read_text(file_path, input_dir)

            documents.extend(loaded)
            print(f"Loaded: {file_path.relative_to(input_dir)} ({len(loaded)} document(s))")

        except Exception as error:
            print(f"Could not process {file_path.name}: {error}")

    if not documents:
        raise ValueError(
            f"No readable documents found in {input_dir}. "
            "Add PDF, DOCX, TXT, or MD files and try again."
        )

    return documents
