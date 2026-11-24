"""Loading plain-text and Markdown files into documents."""

from pathlib import Path

from simple_rag.models import Document, LoaderError

SUPPORTED_SUFFIXES = {".txt", ".md"}


def load_directory(path: str | Path) -> list[Document]:
    """Load every non-empty ``.txt``/``.md`` file under ``path``, ordered by path.

    Each document's ``source`` metadata is the file path as a string.
    """
    root = Path(path)
    if not root.exists():
        raise LoaderError(f"directory does not exist: {root}")
    if not root.is_dir():
        raise LoaderError(f"not a directory: {root}")

    files = sorted(
        p
        for p in root.rglob("*")
        if p.is_file() and p.suffix.lower() in SUPPORTED_SUFFIXES
    )
    documents = []
    for file in files:
        text = file.read_text(encoding="utf-8")
        if text.strip():
            documents.append(Document(text=text, metadata={"source": str(file)}))
    return documents
