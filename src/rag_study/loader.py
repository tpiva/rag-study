import logging
from dataclasses import dataclass
from pathlib import Path

from llama_index.core import SimpleDirectoryReader
from llama_index.core.schema import Document

from rag_study.ocr import OcrEngine


@dataclass
class PageText:
    page: int
    text: str
    via_ocr: bool


def load_documents(docs_dir: Path) -> list[Document]:
    logger = logging.getLogger(__name__)
    documents: list[Document] = []
    file_paths = sorted(
        p for p in docs_dir.rglob("*") if p.is_file() and not p.name.startswith(".")
    )
    for file_path in file_paths:
        try:
            loaded = SimpleDirectoryReader(
                input_files=[str(file_path)], raise_on_error=True
            ).load_data()
        except Exception as exc:
            logger.warning("Skipping '%s': could not extract text (%s)", file_path.name, exc)
            continue

        documents.extend(loaded)
    return documents


def load_file(path: Path, ocr: OcrEngine | None, ocr_min_chars: int) -> list[PageText]:
    reader = SimpleDirectoryReader(input_files=[str(path)], raise_on_error=True)
    docs = reader.load_data()

    return [
        PageText(page=i, text=doc.text, via_ocr=False)
        for i, doc in enumerate(docs, start=1)
    ]
