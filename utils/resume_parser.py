"""
resume_parser.py

Converts uploaded resume files (PDF, DOCX) to clean plain text.

Why separate from LLM logic:
- Text extraction is deterministic I/O, not intelligence
- Keeps LLM components focused on reasoning, not file handling
- Makes it easy to test extraction without involving Ollama
"""

import re
from pathlib import Path


def extract_text_from_pdf(file_bytes: bytes) -> str:
    """Extract text from PDF bytes using PyPDF2."""
    try:
        import io
        import PyPDF2

        reader = PyPDF2.PdfReader(io.BytesIO(file_bytes))
        pages = []
        for page in reader.pages:
            text = page.extract_text()
            if text:
                pages.append(text)
        return "\n".join(pages)
    except Exception as e:
        raise ValueError(f"PDF extraction failed: {e}") from e


def extract_text_from_docx(file_bytes: bytes) -> str:
    """Extract text from DOCX bytes using python-docx."""
    try:
        import io
        import docx

        doc = docx.Document(io.BytesIO(file_bytes))
        paragraphs = [p.text for p in doc.paragraphs if p.text.strip()]
        return "\n".join(paragraphs)
    except Exception as e:
        raise ValueError(f"DOCX extraction failed: {e}") from e


def clean_text(text: str) -> str:
    """
    Normalize extracted resume text.
    - Collapse excessive whitespace/newlines
    - Remove non-printable characters
    - Preserve structure by keeping single blank lines
    """
    # Remove non-printable characters except newlines and tabs
    text = re.sub(r"[^\x09\x0A\x0D\x20-\x7E\u00A0-\uFFFF]", " ", text)
    # Collapse multiple spaces on a single line
    text = re.sub(r"[ \t]+", " ", text)
    # Collapse 3+ consecutive newlines to 2
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def parse_resume(file_bytes: bytes, filename: str) -> str:
    """
    Main entry point. Accepts raw file bytes and filename.
    Returns clean plain text or raises ValueError with a user-friendly message.
    """
    if not file_bytes:
        raise ValueError("The uploaded file is empty.")

    suffix = Path(filename).suffix.lower()

    if suffix == ".pdf":
        raw_text = extract_text_from_pdf(file_bytes)
    elif suffix in (".docx", ".doc"):
        raw_text = extract_text_from_docx(file_bytes)
    else:
        raise ValueError(
            f"Unsupported file type: '{suffix}'. Please upload a PDF or DOCX file."
        )

    text = clean_text(raw_text)

    if len(text) < 100:
        raise ValueError(
            "Resume appears to be too short or could not be read properly. "
            "Please ensure the file is not scanned/image-based and contains selectable text."
        )

    return text
