import csv
from concurrent.futures import ThreadPoolExecutor, as_completed
import html
import json
import math
import re
import socket
import sys
import time
import unicodedata
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple


DEFAULT_USER_AGENT = "OM-Agent-LegalPaperPipeline/0.1"
OPENALEX_URL = "https://api.openalex.org/works"
UNPAYWALL_URL = "https://api.unpaywall.org/v2/"
ARXIV_URL = "https://export.arxiv.org/api/query"
ATOM_NS = {"atom": "http://www.w3.org/2005/Atom"}


@dataclass
class SourceConfig:
    enabled: bool = True
    per_query_limit: int = 25


@dataclass
class PipelineConfig:
    topic: str
    queries: List[str]
    exclude_terms: List[str] = field(default_factory=list)
    required_keyword_groups: List[List[str]] = field(default_factory=list)
    penalty_terms: List[str] = field(default_factory=list)
    minimum_relevance_score: float = 0.0
    sources: Dict[str, SourceConfig] = field(default_factory=dict)
    unpaywall_email: str = ""
    output_dir: str = "output"
    download_pdfs: bool = True
    request_timeout: int = 30
    request_pause_seconds: float = 1.0
    unpaywall_workers: int = 4
    download_workers: int = 4


@dataclass
class PaperRecord:
    title: str
    source: str
    query: str
    doi: str = ""
    publication_year: Optional[int] = None
    venue: str = ""
    authors: List[str] = field(default_factory=list)
    abstract: str = ""
    landing_page_url: str = ""
    pdf_url: str = ""
    open_access: bool = False
    cited_by_count: int = 0
    relevance_score: float = 0.0
    local_pdf_path: str = ""
    source_id: str = ""
    license: str = ""
    matched_terms: List[str] = field(default_factory=list)
    skip_reason: str = ""
    provenance: List[str] = field(default_factory=list)

    def dedupe_key(self) -> Tuple[str, str, Optional[int]]:
        if self.doi:
            return ("doi", self.doi.lower(), self.publication_year)
        return ("title", normalize_title(self.title), self.publication_year)


def format_bytes(num_bytes: float) -> str:
    units = ["B", "KB", "MB", "GB"]
    value = float(num_bytes)
    for unit in units:
        if value < 1024.0 or unit == units[-1]:
            return f"{value:.1f} {unit}"
        value /= 1024.0
    return f"{value:.1f} GB"


class ProgressBar:
    def __init__(self, label: str, total: Optional[int], unit: str) -> None:
        self.label = label
        self.total = total
        self.unit = unit
        self.start_time = time.perf_counter()
        self.completed = 0
        self.byte_count = 0
        self.last_render = 0.0
        self.is_tty = sys.stdout.isatty()

    def update(self, completed: int, extra: str = "", byte_count: Optional[int] = None) -> None:
        self.completed = completed
        if byte_count is not None:
            self.byte_count = byte_count
        self._render(extra)

    def advance(self, step: int = 1, extra: str = "", byte_delta: int = 0) -> None:
        self.completed += step
        self.byte_count += byte_delta
        self._render(extra)

    def close(self, extra: str = "done") -> None:
        self._render(extra, force=True)
        sys.stdout.write("\n")
        sys.stdout.flush()

    def _render(self, extra: str, force: bool = False) -> None:
        now = time.perf_counter()
        if not force and now - self.last_render < 0.05:
            return
        self.last_render = now
        elapsed = max(now - self.start_time, 1e-9)
        rate = self.completed / elapsed
        speed = f"{rate:.1f} {self.unit}/s"
        if self.byte_count > 0:
            speed = f"{speed} | {format_bytes(self.byte_count / elapsed)}/s"

        if self.total:
            ratio = min(1.0, self.completed / max(self.total, 1))
            filled = int(ratio * 24)
            bar = "#" * filled + "." * (24 - filled)
            progress_text = f"[{bar}] {self.completed}/{self.total}"
        else:
            progress_text = f"{self.completed}"

        message = f"{self.label}: {progress_text} | {speed}"
        if self.byte_count > 0:
            message += f" | {format_bytes(self.byte_count)}"
        if extra:
            message += f" | {extra}"

        prefix = "\r" if self.is_tty else ""
        suffix = "" if self.is_tty else "\n"
        sys.stdout.write(prefix + message + suffix)
        sys.stdout.flush()


def load_config(path: Path) -> PipelineConfig:
    data = json.loads(path.read_text(encoding="utf-8"))
    sources = {
        name: SourceConfig(**settings)
        for name, settings in data.get("sources", {}).items()
    }
    return PipelineConfig(
        topic=data["topic"],
        queries=data.get("queries", []) or [data["topic"]],
        exclude_terms=data.get("exclude_terms", []),
        required_keyword_groups=data.get("required_keyword_groups", []),
        penalty_terms=data.get("penalty_terms", []),
        minimum_relevance_score=float(data.get("minimum_relevance_score", 0.0)),
        sources=sources,
        unpaywall_email=data.get("unpaywall_email", ""),
        output_dir=data.get("output_dir", "output"),
        download_pdfs=data.get("download_pdfs", True),
        request_timeout=data.get("request_timeout", 30),
        request_pause_seconds=data.get("request_pause_seconds", 1.0),
        unpaywall_workers=max(1, int(data.get("unpaywall_workers", 4))),
        download_workers=max(1, int(data.get("download_workers", 4))),
    )


def build_opener(user_agent: str) -> urllib.request.OpenerDirector:
    opener = urllib.request.build_opener()
    opener.addheaders = [("User-Agent", user_agent), ("Accept", "application/json, application/atom+xml, */*")]
    return opener


def http_get_json(opener: urllib.request.OpenerDirector, url: str, timeout: int) -> dict:
    with opener.open(url, timeout=timeout) as response:
        charset = response.headers.get_content_charset("utf-8")
        return json.loads(response.read().decode(charset))


def http_get_text(opener: urllib.request.OpenerDirector, url: str, timeout: int) -> str:
    with opener.open(url, timeout=timeout) as response:
        charset = response.headers.get_content_charset("utf-8")
        return response.read().decode(charset)


def safe_request_json(opener: urllib.request.OpenerDirector, url: str, timeout: int) -> Optional[dict]:
    try:
        return http_get_json(opener, url, timeout)
    except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, socket.timeout, json.JSONDecodeError):
        return None


def safe_request_text(opener: urllib.request.OpenerDirector, url: str, timeout: int) -> Optional[str]:
    try:
        return http_get_text(opener, url, timeout)
    except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, socket.timeout, UnicodeDecodeError):
        return None


def reconstruct_abstract(inverted_index: Optional[dict]) -> str:
    if not inverted_index:
        return ""
    positions: Dict[int, str] = {}
    for token, indexes in inverted_index.items():
        for idx in indexes:
            positions[idx] = token
    return " ".join(token for _, token in sorted(positions.items()))


def normalize_doi(value: str) -> str:
    if not value:
        return ""
    cleaned = value.strip()
    cleaned = re.sub(r"^https?://(dx\.)?doi\.org/", "", cleaned, flags=re.IGNORECASE)
    return cleaned.strip().lower()


def normalize_title(value: str) -> str:
    normalized = unicodedata.normalize("NFKD", value.lower())
    normalized = "".join(ch for ch in normalized if not unicodedata.combining(ch))
    normalized = re.sub(r"[^a-z0-9\s]", " ", normalized)
    normalized = re.sub(r"\s+", " ", normalized)
    return normalized.strip()


def slugify(value: str) -> str:
    normalized = normalize_title(value)
    return normalized.replace(" ", "-")[:80] or "paper"


def extract_url_from_text(value: str) -> str:
    if not value:
        return ""
    match = re.search(r"https?://\S+", html.unescape(value))
    if not match:
        return ""
    return match.group(0).rstrip(').,;\"\'')


def choose_openalex_location(item: dict) -> Tuple[str, str, str, bool]:
    candidates: List[dict] = []
    for key in ("best_oa_location", "primary_location"):
        location = item.get(key)
        if isinstance(location, dict):
            candidates.append(location)
    for location in item.get("locations", []):
        if isinstance(location, dict):
            candidates.append(location)

    seen: set[Tuple[str, str]] = set()
    filtered_candidates: List[dict] = []
    for candidate in candidates:
        dedupe = (candidate.get("landing_page_url") or "", candidate.get("pdf_url") or "")
        if dedupe in seen:
            continue
        seen.add(dedupe)
        filtered_candidates.append(candidate)

    best_landing_page = ""
    best_pdf_url = ""
    best_license = ""
    any_open_access = False

    for candidate in filtered_candidates:
        landing_page_url = candidate.get("landing_page_url") or ""
        pdf_url = candidate.get("pdf_url") or ""
        raw_source_name = candidate.get("raw_source_name") or ""
        raw_url = extract_url_from_text(raw_source_name)
        if raw_url and (".pdf" in raw_url.lower() or "/pdf" in raw_url.lower()):
            pdf_url = pdf_url or raw_url
        elif raw_url and not landing_page_url:
            landing_page_url = raw_url

        if landing_page_url and not best_landing_page:
            best_landing_page = landing_page_url
        if pdf_url and not best_pdf_url:
            best_pdf_url = pdf_url
        if candidate.get("license") and not best_license:
            best_license = candidate["license"]
        any_open_access = any_open_access or bool(candidate.get("is_oa"))

        if best_landing_page and best_pdf_url and best_license:
            break

    return best_landing_page, best_pdf_url, best_license, any_open_access


def source_enabled(config: PipelineConfig, name: str) -> bool:
    source = config.sources.get(name)
    return bool(source.enabled) if source else False


def per_query_limit(config: PipelineConfig, name: str, fallback: int) -> int:
    source = config.sources.get(name)
    if not source:
        return fallback
    return max(1, source.per_query_limit)


def search_openalex(
    config: PipelineConfig,
    opener: urllib.request.OpenerDirector,
    query: str,
) -> List[PaperRecord]:
    limit = per_query_limit(config, "openalex", 25)
    page = 1
    results: List[PaperRecord] = []
    progress = ProgressBar(f"OpenAlex [{query}]", total=limit, unit="records")
    while len(results) < limit:
        page_size = min(25, limit - len(results))
        params = {
            "search": query,
            "page": page,
            "per-page": page_size,
            "mailto": config.unpaywall_email or "noreply@example.com",
        }
        url = f"{OPENALEX_URL}?{urllib.parse.urlencode(params)}"
        payload = safe_request_json(opener, url, config.request_timeout)
        if not payload:
            break
        items = payload.get("results", [])
        if not items:
            break
        for item in items:
            title = (item.get("display_name") or "").strip()
            if not title:
                continue
            landing_page_url, pdf_url, license_name, location_is_oa = choose_openalex_location(item)
            results.append(
                PaperRecord(
                    title=title,
                    source="openalex",
                    query=query,
                    doi=normalize_doi(item.get("doi") or ""),
                    publication_year=item.get("publication_year"),
                    venue=((item.get("primary_location") or {}).get("source") or {}).get("display_name", ""),
                    authors=[auth.get("author", {}).get("display_name", "") for auth in item.get("authorships", []) if auth.get("author")],
                    abstract=reconstruct_abstract(item.get("abstract_inverted_index")),
                    landing_page_url=(landing_page_url or item.get("id") or ""),
                    pdf_url=pdf_url,
                    open_access=bool((item.get("open_access") or {}).get("is_oa")) or location_is_oa,
                    cited_by_count=int(item.get("cited_by_count") or 0),
                    source_id=item.get("id") or "",
                    license=license_name,
                    provenance=["openalex"],
                )
            )
        progress.update(len(results), extra=f"page {page}")
        if len(items) < page_size:
            break
        page += 1
        time.sleep(config.request_pause_seconds)
    progress.close(extra="complete")
    return results


def enrich_with_unpaywall(
    config: PipelineConfig,
    records: Iterable[PaperRecord],
) -> None:
    if not config.unpaywall_email:
        return

    unique_records: Dict[str, PaperRecord] = {}
    for record in records:
        if record.doi and record.doi not in unique_records:
            unique_records[record.doi] = record

    progress = ProgressBar("Unpaywall DOI enrichment", total=len(unique_records), unit="DOIs")

    def fetch_unpaywall(doi: str) -> Tuple[str, Optional[dict]]:
        params = urllib.parse.urlencode({"email": config.unpaywall_email})
        url = f"{UNPAYWALL_URL}{urllib.parse.quote(doi)}?{params}"
        opener = build_opener(DEFAULT_USER_AGENT)
        return doi, safe_request_json(opener, url, config.request_timeout)

    with ThreadPoolExecutor(max_workers=config.unpaywall_workers) as executor:
        future_map = {
            executor.submit(fetch_unpaywall, doi): doi
            for doi in unique_records
        }
        for future in as_completed(future_map):
            doi, payload = future.result()
            if not payload:
                progress.advance(1, extra="miss")
                continue
            record = unique_records[doi]
            best_location = payload.get("best_oa_location") or {}
            if best_location.get("url_for_pdf"):
                record.pdf_url = best_location["url_for_pdf"]
            if best_location.get("url") and not record.landing_page_url:
                record.landing_page_url = best_location["url"]
            record.open_access = bool(payload.get("is_oa")) or record.open_access
            record.license = best_location.get("license") or record.license
            if "unpaywall" not in record.provenance:
                record.provenance.append("unpaywall")
            progress.advance(1, extra="updated")
    progress.close(extra="complete")


def tokenize_arxiv_query(query: str) -> List[str]:
    normalized = query.strip()
    if not normalized:
        return []
    return list(dict.fromkeys(re.findall(r"[A-Za-z0-9][A-Za-z0-9.+\-/]*", normalized)))


def build_arxiv_query(query: str, exclude_terms: Sequence[str]) -> str:
    query_tokens = tokenize_arxiv_query(query)
    if query_tokens:
        parts = [f'all:"{token}"' for token in query_tokens]
    else:
        parts = [f'all:"{query}"']
    for term in exclude_terms:
        if term:
            parts.append(f"ANDNOT all:\"{term}\"")
    return " AND ".join(parts[: len(query_tokens) or 1]) + (" " + " ".join(parts[len(query_tokens) or 1 :]) if len(parts) > (len(query_tokens) or 1) else "")


def search_arxiv(
    config: PipelineConfig,
    opener: urllib.request.OpenerDirector,
    query: str,
) -> List[PaperRecord]:
    limit = per_query_limit(config, "arxiv", 25)
    progress = ProgressBar(f"arXiv [{query}]", total=limit, unit="records")
    params = {
        "search_query": build_arxiv_query(query, config.exclude_terms),
        "start": 0,
        "max_results": limit,
        "sortBy": "relevance",
        "sortOrder": "descending",
    }
    url = f"{ARXIV_URL}?{urllib.parse.urlencode(params)}"
    payload = safe_request_text(opener, url, config.request_timeout)
    if not payload:
        progress.close(extra="no response")
        return []

    try:
        root = ET.fromstring(payload)
    except ET.ParseError:
        progress.close(extra="parse failed")
        return []
    results: List[PaperRecord] = []
    for entry in root.findall("atom:entry", ATOM_NS):
        title = (entry.findtext("atom:title", default="", namespaces=ATOM_NS) or "").strip()
        summary = (entry.findtext("atom:summary", default="", namespaces=ATOM_NS) or "").strip()
        entry_id = (entry.findtext("atom:id", default="", namespaces=ATOM_NS) or "").strip()
        published = entry.findtext("atom:published", default="", namespaces=ATOM_NS) or ""
        pdf_url = ""
        for link in entry.findall("atom:link", ATOM_NS):
            if link.attrib.get("title") == "pdf":
                pdf_url = link.attrib.get("href", "")
                break
        if not pdf_url and entry_id:
            pdf_url = entry_id.replace("/abs/", "/pdf/") + ".pdf"
        results.append(
            PaperRecord(
                title=title,
                source="arxiv",
                query=query,
                publication_year=int(published[:4]) if len(published) >= 4 and published[:4].isdigit() else None,
                authors=[author.findtext("atom:name", default="", namespaces=ATOM_NS) or "" for author in entry.findall("atom:author", ATOM_NS)],
                abstract=summary,
                landing_page_url=entry_id,
                pdf_url=pdf_url,
                open_access=True,
                source_id=entry_id,
                provenance=["arxiv"],
            )
        )
        progress.update(len(results), extra="retrieved")
    progress.close(extra="complete")
    return results


def contains_excluded_term(text: str, exclude_terms: Sequence[str]) -> bool:
    haystack = normalize_title(text)
    return any(normalize_title(term) in haystack for term in exclude_terms if term)


def matching_required_terms(text: str, required_keyword_groups: Sequence[Sequence[str]]) -> List[str]:
    haystack = normalize_title(text)
    matches: List[str] = []
    for group in required_keyword_groups:
        normalized_group = [normalize_title(term) for term in group if term]
        match = next((term for term in normalized_group if term and term in haystack), "")
        if not match:
            return []
        matches.append(match)
    return matches


def compute_relevance_score(
    record: PaperRecord,
    topic: str,
    queries: Sequence[str],
    required_keyword_groups: Sequence[Sequence[str]],
    penalty_terms: Sequence[str],
) -> Tuple[float, List[str]]:
    text = normalize_title(" ".join([record.title, record.abstract]))
    title_text = normalize_title(record.title)
    matched: List[str] = []
    score = 0.0
    for phrase in dict.fromkeys([topic, *queries]):
        normalized_phrase = normalize_title(phrase)
        if normalized_phrase and normalized_phrase in text:
            matched.append(phrase)
            score += 20.0 if normalized_phrase in title_text else 10.0
    required_matches = matching_required_terms(" ".join([record.title, record.abstract]), required_keyword_groups)
    if required_matches:
        matched.extend(required_matches)
        score += 8.0 * len(required_matches)
    title_terms = set(title_text.split())
    for token in set(normalize_title(topic).split()):
        if token in title_terms:
            score += 3.0
    for penalty_term in dict.fromkeys(penalty_terms):
        normalized_penalty = normalize_title(penalty_term)
        if not normalized_penalty or normalized_penalty not in text:
            continue
        score -= 12.0 if normalized_penalty in title_text else 6.0
    if record.open_access:
        score += 5.0
    if record.pdf_url:
        score += 5.0
    if record.source == "arxiv":
        score += 1.5
    if record.source == "openalex":
        score += 1.0
    if record.cited_by_count:
        score += min(15.0, math.log1p(record.cited_by_count) * 2.5)
    if record.publication_year:
        score += max(0.0, (record.publication_year - 2015) * 0.2)
    return score, sorted(dict.fromkeys(matched))


def merge_record(existing: PaperRecord, incoming: PaperRecord) -> PaperRecord:
    if incoming.relevance_score > existing.relevance_score:
        preferred, secondary = incoming, existing
    else:
        preferred, secondary = existing, incoming

    merged = PaperRecord(**asdict(preferred))
    merged.authors = preferred.authors or secondary.authors
    merged.abstract = preferred.abstract or secondary.abstract
    merged.doi = preferred.doi or secondary.doi
    merged.venue = preferred.venue or secondary.venue
    merged.publication_year = preferred.publication_year or secondary.publication_year
    merged.landing_page_url = preferred.landing_page_url or secondary.landing_page_url
    merged.pdf_url = preferred.pdf_url or secondary.pdf_url
    merged.open_access = preferred.open_access or secondary.open_access
    merged.cited_by_count = max(preferred.cited_by_count, secondary.cited_by_count)
    merged.license = preferred.license or secondary.license
    merged.matched_terms = sorted(set(preferred.matched_terms + secondary.matched_terms))
    merged.provenance = sorted(set(preferred.provenance + secondary.provenance))
    merged.query = preferred.query
    return merged


def deduplicate_records(records: Iterable[PaperRecord]) -> List[PaperRecord]:
    deduped: Dict[Tuple[str, str, Optional[int]], PaperRecord] = {}
    for record in records:
        key = record.dedupe_key()
        if key in deduped:
            deduped[key] = merge_record(deduped[key], record)
        else:
            deduped[key] = record
    return sorted(deduped.values(), key=lambda item: item.relevance_score, reverse=True)


def export_records(records: Sequence[PaperRecord], output_dir: Path) -> Tuple[Path, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "papers.json"
    csv_path = output_dir / "papers.csv"
    json_path.write_text(json.dumps([asdict(record) for record in records], ensure_ascii=False, indent=2), encoding="utf-8")

    fieldnames = [
        "title",
        "source",
        "query",
        "doi",
        "publication_year",
        "venue",
        "authors",
        "abstract",
        "landing_page_url",
        "pdf_url",
        "open_access",
        "cited_by_count",
        "relevance_score",
        "local_pdf_path",
        "source_id",
        "license",
        "matched_terms",
        "skip_reason",
        "provenance",
    ]
    with csv_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for record in records:
            row = asdict(record)
            row["authors"] = "; ".join(record.authors)
            row["matched_terms"] = "; ".join(record.matched_terms)
            row["provenance"] = "; ".join(record.provenance)
            writer.writerow(row)
    return json_path, csv_path


def load_records(json_path: Path) -> List[PaperRecord]:
    data = json.loads(json_path.read_text(encoding="utf-8"))
    return [PaperRecord(**item) for item in data]


def existing_manifest(manifest_path: Path) -> Dict[str, str]:
    if not manifest_path.exists():
        return {}
    try:
        return json.loads(manifest_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {}


def persist_manifest(manifest_path: Path, manifest: Dict[str, str]) -> None:
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")


def download_pdfs(
    config: PipelineConfig,
    records: Sequence[PaperRecord],
    output_dir: Path,
) -> None:
    pdf_dir = output_dir / "pdfs"
    pdf_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = output_dir / "download_manifest.json"
    manifest = existing_manifest(manifest_path)

    download_jobs: List[Tuple[int, PaperRecord, str, Path]] = []
    for index, record in enumerate(records, start=1):
        if not record.pdf_url:
            record.skip_reason = record.skip_reason or "no_pdf_url"
            continue
        if not record.open_access and record.source != "arxiv":
            record.skip_reason = record.skip_reason or "not_open_access"
            continue
        key = record.doi or record.source_id or normalize_title(record.title)
        if key in manifest:
            record.local_pdf_path = manifest[key]
            continue
        filename = f"{index:04d}-{slugify(record.title)}.pdf"
        download_jobs.append((index, record, key, pdf_dir / filename))

    progress = ProgressBar("PDF download", total=len(download_jobs), unit="files")

    def fetch_pdf(job: Tuple[int, PaperRecord, str, Path]) -> Tuple[PaperRecord, str, Path, str, Optional[bytes]]:
        _, record, key, target = job
        opener = build_opener(DEFAULT_USER_AGENT)
        try:
            with opener.open(record.pdf_url, timeout=config.request_timeout) as response:
                content_type = response.headers.get("Content-Type", "")
                payload = response.read()
                if (
                    "pdf" not in content_type.lower()
                    and not record.pdf_url.lower().endswith(".pdf")
                    and not payload.startswith(b"%PDF-")
                ):
                    return record, key, target, "non_pdf_response", None
                return record, key, target, "", payload
        except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, socket.timeout):
            return record, key, target, "download_failed", None

    with ThreadPoolExecutor(max_workers=config.download_workers) as executor:
        future_map = {
            executor.submit(fetch_pdf, job): job
            for job in download_jobs
        }
        for future in as_completed(future_map):
            record, key, target, error, payload = future.result()
            if error or payload is None:
                record.skip_reason = record.skip_reason or error
                progress.advance(1, extra=error)
                continue
            target.write_bytes(payload)
            record.local_pdf_path = str(target)
            record.skip_reason = ""
            manifest[key] = record.local_pdf_path
            progress.advance(1, extra=target.name, byte_delta=len(payload))

    persist_manifest(manifest_path, manifest)
    progress.close(extra="complete")


def retrieve_records(
    config: PipelineConfig,
    opener: urllib.request.OpenerDirector,
    enrich_unpaywall: bool = True,
) -> List[PaperRecord]:
    collected: List[PaperRecord] = []
    query_progress = ProgressBar("Retrieval queries", total=len(config.queries), unit="queries")
    for query in config.queries:
        if source_enabled(config, "openalex"):
            try:
                collected.extend(search_openalex(config, opener, query))
            except Exception:
                pass
        if source_enabled(config, "arxiv"):
            try:
                collected.extend(search_arxiv(config, opener, query))
            except Exception:
                pass
        query_progress.advance(1, extra=query)
    query_progress.close(extra="sources complete")

    if enrich_unpaywall and source_enabled(config, "unpaywall"):
        try:
            enrich_with_unpaywall(config, collected)
        except Exception:
            pass

    filtered: List[PaperRecord] = []
    for record in collected:
        searchable_text = " ".join([record.title, record.abstract])
        if contains_excluded_term(searchable_text, config.exclude_terms):
            record.skip_reason = record.skip_reason or "matched_exclude_term"
            continue
        if config.required_keyword_groups and not matching_required_terms(
            " ".join([record.title, record.abstract]),
            config.required_keyword_groups,
        ):
            record.skip_reason = record.skip_reason or "missing_required_keywords"
            continue
        record.relevance_score, record.matched_terms = compute_relevance_score(
            record,
            config.topic,
            config.queries,
            config.required_keyword_groups,
            config.penalty_terms,
        )
        if record.relevance_score < config.minimum_relevance_score:
            record.skip_reason = record.skip_reason or "below_minimum_relevance"
            continue
        filtered.append(record)
    return deduplicate_records(filtered)


def run_retrieval_pipeline(
    config_path: Path,
    enrich_unpaywall: bool = True,
) -> Tuple[List[PaperRecord], Path, Path]:
    config = load_config(config_path)
    opener = build_opener(DEFAULT_USER_AGENT)
    records = retrieve_records(config, opener, enrich_unpaywall=enrich_unpaywall)
    output_dir = Path(config.output_dir)
    json_path, csv_path = export_records(records, output_dir)
    return records, json_path, csv_path


def run_download_pipeline(config_path: Path, records_json_path: Optional[Path] = None) -> Tuple[List[PaperRecord], Path, Path]:
    config = load_config(config_path)
    output_dir = Path(config.output_dir)
    json_path = records_json_path or (output_dir / "papers.json")
    records = load_records(json_path)
    if source_enabled(config, "unpaywall"):
        try:
            enrich_with_unpaywall(config, records)
        except Exception:
            pass
    download_pdfs(config, records, output_dir)
    json_path, csv_path = export_records(records, output_dir)
    return records, json_path, csv_path


def summarize(records: Sequence[PaperRecord], json_path: Path, csv_path: Path, downloaded: bool) -> None:
    summary = {
        "total_records": len(records),
        "open_access_records": sum(1 for record in records if record.open_access),
        "downloaded_pdfs": sum(1 for record in records if record.local_pdf_path),
        "sources": sorted({record.source for record in records}),
        "json": str(json_path),
        "csv": str(csv_path),
        "download_mode": downloaded,
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
