import argparse

from core.ingestion.ingest_pipeline import ingest_sources


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest PDF & URLs into RAG index.")
    parser.add_argument("--pdf", required=True, help="Path to PDF file")
    parser.add_argument("--urls", required=True, help="Path to urls.txt file")
    parser.add_argument(
        "--style", required=False, help="Optional path to admin_style.txt"
    )
    args = parser.parse_args()

    ingest_sources(pdf_path=args.pdf, urls_path=args.urls, style_path=args.style)


if __name__ == "__main__":
    main()

