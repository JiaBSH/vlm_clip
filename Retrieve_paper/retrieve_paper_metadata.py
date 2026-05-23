import argparse
from pathlib import Path

from legal_paper_pipeline import run_retrieval_pipeline, summarize


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Retrieve paper metadata and export JSON/CSV")
    parser.add_argument(
        "--config",
        default="paper_pipeline_config.json",
        help="Path to the JSON config file.",
    )
    parser.add_argument(
        "--with-unpaywall",
        action="store_true",
        help="Explicitly request DOI-level Unpaywall enrichment during metadata retrieval. This is already on by default.",
    )
    parser.add_argument(
        "--without-unpaywall",
        action="store_true",
        help="Skip DOI-level Unpaywall enrichment during metadata retrieval for the fastest possible export.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    enrich_unpaywall = True
    if args.without_unpaywall:
        enrich_unpaywall = False
    elif args.with_unpaywall:
        enrich_unpaywall = True
    records, json_path, csv_path = run_retrieval_pipeline(
        Path(args.config),
        enrich_unpaywall=enrich_unpaywall,
    )
    summarize(records, json_path, csv_path, downloaded=False)


if __name__ == "__main__":
    main()