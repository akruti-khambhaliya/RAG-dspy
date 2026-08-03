import json
import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

import pandas as pd
import pypdf
import yaml
from docx import Document as DocxDocument

SUPPORTED_EXTENSIONS = {"pdf", "docx", "md", "txt", "json", "yaml", "yml", "csv"}

logger = logging.getLogger(__name__)

@dataclass
class Document:
    text: str
    metadata: dict


def load_file(file_path: Path) -> Optional[Document]:
    extension = file_path.suffix.lower().lstrip('.')
    if extension not in SUPPORTED_EXTENSIONS:
        logger.warning("Unsupported file extension for %s", file_path)
        return None

    try:
        if extension == "pdf":
            document = load_pdf(file_path)
        elif extension == "docx":
            document = load_docx(file_path)
        elif extension in {"md", "txt"}:
            document = load_text(file_path)
        elif extension == "json":
            document = load_json(file_path)
        elif extension in {"yaml", "yml"}:
            document = load_yaml(file_path)
        elif extension == "csv":
            document = load_csv(file_path)
        else:
            logger.warning("No loader registered for extension %s", extension)
            return None

        logger.info("Loaded %s (%s characters)", file_path.name, len(document.text or ""))
        return document
    except Exception as error:
        logger.error("Failed to load %s: %s", file_path, error)
        return None

    return None


def load_pdf(file_path: Path) -> Document:
    reader = pypdf.PdfReader(str(file_path))
    pages = []
    for page_number, page in enumerate(reader.pages, start=1):
        try:
            pages.append(page.extract_text() or "")
        except Exception:
            pages.append("")
    text = "\n\n".join(pages).strip()
    metadata = {
        "source": file_path.name,
        "file_type": "pdf",
        "page_count": len(reader.pages),
    }
    return Document(text=text, metadata=metadata)


def load_docx(file_path: Path) -> Document:
    doc = DocxDocument(str(file_path))
    paragraphs = [p.text for p in doc.paragraphs if p.text.strip()]
    text = "\n\n".join(paragraphs).strip()
    metadata = {
        "source": file_path.name,
        "file_type": "docx",
    }
    return Document(text=text, metadata=metadata)


def load_text(file_path: Path) -> Document:
    text = file_path.read_text(encoding="utf-8", errors="ignore").strip()
    metadata = {
        "source": file_path.name,
        "file_type": file_path.suffix.lower().lstrip('.'),
    }
    return Document(text=text, metadata=metadata)


def load_json(file_path: Path) -> Document:
    data = json.loads(file_path.read_text(encoding="utf-8", errors="ignore"))
    text = json.dumps(data, ensure_ascii=False)
    metadata = {
        "source": file_path.name,
        "file_type": "json",
    }
    return Document(text=text, metadata=metadata)


def load_yaml(file_path: Path) -> Document:
    data = yaml.safe_load(file_path.read_text(encoding="utf-8", errors="ignore"))
    text = yaml.safe_dump(data, allow_unicode=True)
    metadata = {
        "source": file_path.name,
        "file_type": "yaml",
    }
    return Document(text=text, metadata=metadata)


def load_csv(file_path: Path) -> Document:
    df = pd.read_csv(file_path)
    text = df.to_csv(index=False)
    metadata = {
        "source": file_path.name,
        "file_type": "csv",
    }
    return Document(text=text, metadata=metadata)
