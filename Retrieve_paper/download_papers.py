import argparse
import json
from pathlib import Path

from legal_paper_pipeline import run_download_pipeline


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download PDFs from an exported papers.json file")
    parser.add_argument(
        "--config",
        default="paper_pipeline_config.json",
        help="Path to the JSON config file.",
    )
    parser.add_argument(
        "--records-json",
        default="",
        help="Optional path to a papers.json file. Defaults to <output_dir>/papers.json from the config. Unpaywall enrichment runs here before download.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    records_json_path = Path(args.records_json) if args.records_json else None
    records, json_path, csv_path = run_download_pipeline(Path(args.config), records_json_path)
    summary = {
        "records": len(records),
        "with_pdf_url": sum(1 for record in records if record.pdf_url),
        "downloaded": sum(1 for record in records if record.local_pdf_path),
        "skipped": sum(1 for record in records if record.skip_reason),
        "json": str(json_path),
        "csv": str(csv_path),
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()