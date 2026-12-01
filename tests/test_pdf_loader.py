"""Tests for PDF discovery, page extraction, and graceful error handling."""

from pathlib import Path

import pytest

from src import pdf_loader


class FakePage:
    """Small stand-in for a PyPDF page in isolated unit tests."""

    def __init__(self, text: str = "", error: Exception | None = None) -> None:
        self.text = text
        self.error = error

    def extract_text(self) -> str:
        if self.error:
            raise self.error
        return self.text


class FakeReader:
    """Small stand-in for a PyPDF reader."""

    def __init__(self, pages: list[FakePage], encrypted: bool = False) -> None:
        self.pages = pages
        self.is_encrypted = encrypted

    def decrypt(self, _password: str) -> int:
        return 0


def test_discover_pdfs_finds_nested_files_case_insensitively(tmp_path: Path) -> None:
    (tmp_path / "handbook.PDF").touch()
    (tmp_path / "archive").mkdir()
    (tmp_path / "archive" / "older.pdf").touch()
    (tmp_path / "notes.txt").touch()

    found = pdf_loader.discover_pdfs(tmp_path)

    assert [path.name for path in found] == ["older.pdf", "handbook.PDF"]
    assert pdf_loader.discover_pdfs(tmp_path / "missing") == []


def test_clean_text_preserves_paragraphs_and_line_breaks() -> None:
    raw = "  First   line\twith spaces.  \r\n\r\n\r\nSecond line.  \r\n"

    assert pdf_loader.clean_text(raw) == "First line with spaces.\n\nSecond line."


def test_load_pdfs_preserves_filename_page_number_and_text(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pdf_file = tmp_path / "Student Handbook.pdf"
    pdf_file.touch()
    monkeypatch.setattr(
        pdf_loader,
        "PdfReader",
        lambda *_args, **_kwargs: FakeReader(
            [FakePage("First page text."), FakePage("  Second   page.  ")]
        ),
    )

    result = pdf_loader.load_pdfs(tmp_path)

    assert result.pdf_count == 1
    assert result.total_pages == 2
    assert result.pages == [
        {"filename": "Student Handbook.pdf", "page_number": 1, "text": "First page text."},
        {"filename": "Student Handbook.pdf", "page_number": 2, "text": "Second page."},
    ]
    assert result.total_characters == len("First page text.") + len("Second page.")


def test_load_pdfs_skips_empty_pages_and_reports_scanned_page_warning(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "scanned.pdf").touch()
    monkeypatch.setattr(
        pdf_loader,
        "PdfReader",
        lambda *_args, **_kwargs: FakeReader([FakePage("  \n "), FakePage("Recognized text")]),
    )

    result = pdf_loader.load_pdfs(tmp_path)

    assert result.total_pages == 2
    assert result.extracted_pages == 1
    assert result.pages[0]["page_number"] == 2
    assert any("OCR may be required" in warning for warning in result.warnings)


def test_load_pdfs_reports_page_and_file_errors_and_skips_encrypted_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for name in ("broken.pdf", "encrypted.pdf", "page-error.pdf"):
        (tmp_path / name).touch()

    def fake_reader(path: str, **_kwargs: object) -> FakeReader:
        name = Path(path).name
        if name == "broken.pdf":
            raise ValueError("invalid PDF header")
        if name == "encrypted.pdf":
            return FakeReader([], encrypted=True)
        return FakeReader([FakePage(error=RuntimeError("bad page content"))])

    monkeypatch.setattr(pdf_loader, "PdfReader", fake_reader)

    result = pdf_loader.load_pdfs(tmp_path)

    assert result.pdf_count == 3
    assert result.total_pages == 1
    assert result.extracted_pages == 0
    assert any("broken.pdf" in error for error in result.extraction_failures)
    assert any("encrypted.pdf" in error and "password" in error for error in result.extraction_failures)
    assert any("page-error.pdf, page 1" in error for error in result.extraction_failures)


def test_load_pdfs_handles_missing_data_folder(tmp_path: Path) -> None:
    result = pdf_loader.load_pdfs(tmp_path / "does-not-exist")

    assert result.pdf_count == 0
    assert result.total_pages == 0
    assert result.pages == []
    assert any("Data folder not found" in warning for warning in result.warnings)
