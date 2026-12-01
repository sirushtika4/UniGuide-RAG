"""Discover handbook PDFs and extract searchable text one page at a time."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from pypdf import PdfReader


@dataclass
class PDFLoadResult:
    """Extracted pages and diagnostics from a PDF directory scan."""

    pages: list[dict[str, Any]] = field(default_factory=list)
    pdf_count: int = 0
    total_pages: int = 0
    extraction_failures: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def extracted_pages(self) -> int:
        """Number of pages containing extracted text."""
        return len(self.pages)

    @property
    def total_characters(self) -> int:
        """Total number of characters in extracted page text."""
        return sum(len(page["text"]) for page in self.pages)


def clean_text(text: str) -> str:
    """Normalize whitespace without joining meaningful paragraph lines."""
    cleaned_lines: list[str] = []
    for line in text.replace("\r\n", "\n").replace("\r", "\n").split("\n"):
        # Collapse repeated spaces and tabs inside a line, retaining the line break.
        normalized = " ".join(line.split())
        cleaned_lines.append(normalized)

    # Remove excess blank lines but preserve single blank lines between paragraphs.
    paragraphs: list[str] = []
    blank_line = False
    for line in cleaned_lines:
        if line:
            paragraphs.append(line)
            blank_line = False
        elif paragraphs and not blank_line:
            paragraphs.append("")
            blank_line = True
    return "\n".join(paragraphs).strip()


def discover_pdfs(data_dir: Path) -> list[Path]:
    """Return PDF files under ``data_dir`` in stable, case-insensitive order."""
    if not data_dir.exists() or not data_dir.is_dir():
        return []
    return sorted(
        (path for path in data_dir.rglob("*") if path.is_file() and path.suffix.lower() == ".pdf"),
        key=lambda path: str(path).casefold(),
    )


def load_pdfs(data_dir: Path) -> PDFLoadResult:
    """Extract non-empty pages from every PDF under ``data_dir``.

    Unreadable files and individual page extraction problems are recorded in
    ``extraction_failures``. Empty pages are skipped and noted in ``warnings``;
    they may be blank pages or scanned images that need OCR.
    """
    result = PDFLoadResult()
    pdf_paths = discover_pdfs(data_dir)
    result.pdf_count = len(pdf_paths)

    if not data_dir.exists() or not data_dir.is_dir():
        result.warnings.append(f"Data folder not found: {data_dir}")
        return result

    for pdf_path in pdf_paths:
        filename = pdf_path.name
        try:
            reader = PdfReader(str(pdf_path), strict=False)
            if reader.is_encrypted:
                try:
                    # Many password-protected PDFs use an empty user password.
                    if reader.decrypt("") == 0:
                        result.extraction_failures.append(
                            f"{filename}: encrypted PDF requires a password; skipped."
                        )
                        continue
                except Exception as exc:
                    result.extraction_failures.append(
                        f"{filename}: could not decrypt PDF ({exc}); skipped."
                    )
                    continue

            page_count = len(reader.pages)
            result.total_pages += page_count
            for page_index in range(page_count):
                page_number = page_index + 1
                try:
                    text = clean_text(reader.pages[page_index].extract_text() or "")
                except Exception as exc:
                    result.extraction_failures.append(
                        f"{filename}, page {page_number}: text extraction failed ({exc})."
                    )
                    continue

                if not text:
                    result.warnings.append(
                        f"{filename}, page {page_number}: no extractable text; "
                        "if this is a scanned page, OCR may be required."
                    )
                    continue

                result.pages.append(
                    {"filename": filename, "page_number": page_number, "text": text}
                )
        except Exception as exc:
            result.extraction_failures.append(
                f"{filename}: could not read PDF ({type(exc).__name__}: {exc})."
            )

    return result
