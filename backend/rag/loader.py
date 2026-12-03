import logging

from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from backend.config import settings

logger = logging.getLogger(__name__)


class NoDocumentsError(RuntimeError):
    """Raised when no readable PDF content is found."""


def load_pdfs() -> list[Document]:
    """Load every PDF in the documents folder (one Document per page)."""
    settings.documents_dir.mkdir(parents=True, exist_ok=True)
    pdf_files = sorted(settings.documents_dir.rglob("*.pdf"))

    if not pdf_files:
        raise NoDocumentsError(
            f"No PDF files found in '{settings.documents_dir}'. "
            "Add at least one PDF there and restart the backend."
        )

    pages: list[Document] = []
    for pdf_path in pdf_files:
        try:
            loaded = PyPDFLoader(str(pdf_path)).load()
            pages.extend(loaded)
            logger.info("Loaded %s (%d pages)", pdf_path.name, len(loaded))
        except Exception as exc:  # a corrupt PDF should not stop the others
            logger.warning("Skipping %s: %s", pdf_path.name, exc)

    # Scanned PDFs (images only) produce empty text; drop those pages.
    pages = [p for p in pages if p.page_content.strip()]
    if not pages:
        raise NoDocumentsError(
            "PDFs were found but no text could be extracted. "
            "Scanned/image-only PDFs need OCR first."
        )
    return pages


def split_documents(documents: list[Document]) -> list[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        add_start_index=True,
    )
    chunks = splitter.split_documents(documents)
    logger.info("Split %d pages into %d chunks", len(documents), len(chunks))
    return chunks


def load_and_split_documents() -> list[Document]:
    return split_documents(load_pdfs())