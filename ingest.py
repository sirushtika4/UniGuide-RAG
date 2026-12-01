"""Run PDF text extraction and save the page records as JSON."""

import json
from pathlib import Path

from src.pdf_loader import PDFLoadResult, load_pdfs


PROJECT_DIR = Path(__file__).resolve().parent
DATA_DIR = PROJECT_DIR / "data"
OUTPUT_FILE = DATA_DIR / "extracted_pages.json"
PREVIEW_LENGTH = 500


def save_pages(result: PDFLoadResult, output_file: Path) -> None:
    """Save extracted page records as readable UTF-8 JSON."""
    output_file.parent.mkdir(parents=True, exist_ok=True)
    with output_file.open("w", encoding="utf-8", newline="\n") as output:
        json.dump(result.pages, output, ensure_ascii=False, indent=2)
        output.write("\n")


def run_ingestion(data_dir: Path = DATA_DIR, output_file: Path = OUTPUT_FILE) -> PDFLoadResult:
    """Extract PDFs, save results, and print a concise run report."""
    result = load_pdfs(data_dir)
    save_pages(result, output_file)

    print(f"PDFs found: {result.pdf_count}")
    print(f"Total pages processed: {result.total_pages}")
    print(f"Successfully extracted pages: {result.extracted_pages}")
    print(f"Total extracted characters: {result.total_characters}")

    if result.pages:
        first_page = result.pages[0]
        preview = first_page["text"][:PREVIEW_LENGTH]
        if len(first_page["text"]) > PREVIEW_LENGTH:
            preview += "..."
        print("\nPreview:")
        print(f"Source: {first_page['filename']} (page {first_page['page_number']})")
        print(preview)
    else:
        print("\nPreview: No page text was extracted.")

    for warning in result.warnings:
        print(f"WARNING: {warning}")
    for failure in result.extraction_failures:
        print(f"ERROR: {failure}")

    print(f"\nSaved extracted pages to: {output_file}")
    return result


if __name__ == "__main__":
    run_ingestion()
