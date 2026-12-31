"""Conservative, one-file-at-a-time public-source intake. No crawler or block bypass."""
import hashlib
import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request
import urllib.robotparser
from pathlib import Path

from apollo.safe_files import (
    exclusive_file_lock, read_regular_file, write_new_regular_file, write_regular_file,
)

ALLOWED_LICENSES = {"MIT", "Apache-2.0", "BSD-2-Clause", "BSD-3-Clause", "CC-BY-4.0", "CC-BY-SA-4.0"}
ALLOWED_HOSTS = {"raw.githubusercontent.com", "gitlab.com", "codeberg.org"}
ALLOWED_EXTENSIONS = {".py", ".js", ".jsx", ".ts", ".tsx", ".java", ".go", ".rs", ".c", ".h", ".cpp", ".cs", ".rb", ".php", ".swift", ".kt", ".sh", ".sql"}
MAX_BYTES = 1_000_000
USER_AGENT = "ApolloIA-DataCollector/0.1"

def normalize_project_id(value: str) -> str:
    """Canonical project identity shared by intake, promotion and training."""
    if not isinstance(value, str) or not value.strip():
        raise ValueError("Project ID must be a non-empty string.")
    return value.strip().casefold()


def document_content_fingerprints(raw_sha256: str, decoded_text: str) -> set[str]:
    """Match the trainer's exact-byte and decoded-text duplicate checks."""
    return {
        raw_sha256,
        hashlib.sha256(decoded_text.encode("utf-8")).hexdigest(),
    }



class SameHostRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        old = urllib.parse.urlsplit(req.full_url)
        new = urllib.parse.urlsplit(newurl)
        if new.scheme != "https" or (new.hostname or "").lower() != (old.hostname or "").lower():
            raise urllib.error.HTTPError(newurl, code, "Cross-host or non-HTTPS redirect refused", headers, fp)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def risk_findings(text: str) -> list[str]:
    """Heuristic secret/PII screening; never a substitute for human review."""
    patterns = {
        "private_key": r"-----BEGIN (?:RSA |EC |OPENSSH |DSA |PGP )?PRIVATE KEY-----",
        "github_token": r"\bgh[pousr]_[A-Za-z0-9]{20,}\b",
        "gitlab_token": r"\bglpat-[A-Za-z0-9_-]{20,}\b",
        "slack_token": r"\bxox[baprs]-[A-Za-z0-9-]{20,}\b",
        "npm_token": r"\bnpm_[A-Za-z0-9]{30,}\b",
        "github_fine_grained_token": r"\bgithub_pat_[A-Za-z0-9_]{20,}\b",
        "openai_api_key": r"\bsk-(?:proj-)?[A-Za-z0-9_-]{20,}\b",
        "stripe_secret_key": r"\b(?:sk|rk)_(?:live|test)_[A-Za-z0-9]{16,}\b",
        "huggingface_token": r"\bhf_[A-Za-z0-9]{20,}\b",
        "pypi_token": r"\bpypi-[A-Za-z0-9_-]{50,}\b",
        "telegram_bot_token": r"\b\d{8,10}:[A-Za-z0-9_-]{30,}\b",
        "discord_bot_token": r"\b[MN][A-Za-z0-9]{23,}\.[A-Za-z0-9_-]{6}\.[A-Za-z0-9_-]{27,}\b",
        "google_api_key": r"\bAIza[0-9A-Za-z_-]{35}\b",
        "aws_access_key": r"\bAKIA[0-9A-Z]{16}\b",
        "aws_secret_key": r"(?i)\baws_secret_access_key\s*[:=]\s*['\"]?[A-Za-z0-9/+=]{30,}",
        "jwt": r"\beyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\b",
        "bearer_token": r"(?i)\bBearer\s+[A-Za-z0-9._~+/=-]{20,}",
        "database_url_credentials": r"(?i)\b(?:postgres(?:ql)?|mysql|mongodb(?:\+srv)?):\/\/[^/\s:@]+:[^@\s/]{8,}@",
        "generic_secret": (
            r"(?im)\b(?:[A-Z][A-Z0-9_]*(?:API[_-]?KEY|ACCESS[_-]?TOKEN|CLIENT[_-]?SECRET|"
            r"SECRET[_-]?KEY|AUTH[_-]?TOKEN|SERVICE[_-]?ROLE[_-]?KEY|PRIVATE[_-]?KEY|"
            r"PASSWORD|PASSWD)[A-Z0-9_]*|api[_-]?key|access[_-]?token|client[_-]?secret|"
            r"secret[_-]?key|auth[_-]?token|password|passwd)\b['\"]?\s*[:=]\s*"
            r"['\"]?[A-Za-z0-9_./+=:@-]{12,}"
        ),
        "email_address": r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b",
        "phone_like": r"(?<!\w)(?:\+?\d[\s().-]?){9,14}(?!\w)",
    }
    return [name for name, pattern in patterns.items() if re.search(pattern, text, re.IGNORECASE)]

def validate_source(row: dict) -> tuple[str, str]:
    required = ("source_id", "project", "url", "revision", "license", "attribution")
    missing = [key for key in required if not str(row.get(key, "")).strip()]
    if missing:
        raise ValueError("Missing source metadata: " + ", ".join(missing))
    if row.get("license") not in ALLOWED_LICENSES:
        raise ValueError("License is not in the conservative allowlist; obtain legal review before intake.")
    for field in ("license_verified", "terms_reviewed", "robots_reviewed", "privacy_reviewed", "approved"):
        if row.get(field) is not True:
            raise ValueError(f"Source intake requires explicit {field}=true after human review.")
    parsed = urllib.parse.urlsplit(row["url"])
    host = (parsed.hostname or "").lower()
    if parsed.scheme != "https" or host not in ALLOWED_HOSTS or parsed.username or parsed.password:
        raise ValueError("Only reviewed HTTPS raw-file URLs on the built-in host allowlist are accepted.")
    suffix = Path(parsed.path).suffix.lower()
    if suffix not in ALLOWED_EXTENSIONS:
        raise ValueError(f"Unsupported source file extension: {suffix}")
    return host, suffix


def _open_opener():
    return urllib.request.build_opener(SameHostRedirect())


def check_robots(url: str) -> float:
    parsed = urllib.parse.urlsplit(url)
    robots_url = urllib.parse.urlunsplit((parsed.scheme, parsed.netloc, "/robots.txt", "", ""))
    request = urllib.request.Request(robots_url, headers={"User-Agent": USER_AGENT})
    try:
        with _open_opener().open(request, timeout=12) as response:
            body = response.read(256_000).decode("utf-8", errors="replace")
    except urllib.error.HTTPError as exc:
        if exc.code == 404:
            return 5.0
        raise ValueError(f"robots.txt returned HTTP {exc.code}; intake stopped.") from exc
    except Exception as exc:
        raise ValueError(f"Could not verify robots.txt; intake stopped: {type(exc).__name__}") from exc
    parser = urllib.robotparser.RobotFileParser()
    parser.set_url(robots_url)
    parser.parse(body.splitlines())
    if not parser.can_fetch(USER_AGENT, url):
        raise ValueError("robots.txt disallows this URL; no attempt to bypass it was made.")
    delay = max(5.0, float(parser.crawl_delay(USER_AGENT) or parser.crawl_delay("*") or 0))
    request_rate = parser.request_rate(USER_AGENT) or parser.request_rate("*")
    if request_rate and request_rate.requests:
        delay = max(delay, float(request_rate.seconds) / float(request_rate.requests))
    return delay


def _respect_host_rate(host: str, inbox: Path, minimum_interval: float) -> None:
    rate_file = inbox / ".host-rate.json"
    lock_file = inbox / ".host-rate.lock"
    with exclusive_file_lock(lock_file):
        try:
            raw = read_regular_file(rate_file, 1_000_000)
        except FileNotFoundError:
            history = {}
        else:
            try:
                history = json.loads(raw.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise ValueError("Host rate state is corrupt; intake stopped safely.") from exc
            if not isinstance(history, dict):
                raise ValueError("Host rate state has an invalid format; intake stopped safely.")
        last = float(history.get(host, 0))
        wait_seconds = max(0.0, float(minimum_interval) - (time.time() - last))
        if wait_seconds > 120:
            raise ValueError("Site rate limit requires a long delay; retry manually later.")
        if wait_seconds:
            time.sleep(wait_seconds)
        history[host] = time.time()
        write_regular_file(
            rate_file,
            json.dumps(history, ensure_ascii=False).encode("utf-8"),
            maximum_bytes=1_000_000,
        )


def collect_one(row: dict, inbox: str | Path) -> dict:
    host, suffix = validate_source(row)
    inbox_path = Path(inbox)
    inbox_path.mkdir(parents=True, exist_ok=True)
    _respect_host_rate(host, inbox_path, 5.0)
    minimum_interval = check_robots(row["url"])
    _respect_host_rate(host, inbox_path, minimum_interval)
    request = urllib.request.Request(row["url"], headers={"User-Agent": USER_AGENT, "Accept": "text/plain, application/octet-stream"})
    try:
        with _open_opener().open(request, timeout=20) as response:
            final = urllib.parse.urlsplit(response.geturl())
            if final.scheme != "https" or (final.hostname or "").lower() != host:
                raise ValueError("Unexpected redirect target; download refused.")
            declared = response.headers.get("Content-Length")
            if declared and int(declared) > MAX_BYTES:
                raise ValueError("Source exceeds the 1 MB per-file intake limit.")
            content = response.read(MAX_BYTES + 1)
            if len(content) > MAX_BYTES:
                raise ValueError("Source exceeds the 1 MB per-file intake limit.")
    except Exception as exc:
        if isinstance(exc, ValueError):
            raise
        raise ValueError(f"Download failed; no retry or block bypass attempted ({type(exc).__name__}).") from exc
    try:
        decoded = content.decode("utf-8", errors="strict")
    except UnicodeDecodeError as exc:
        raise ValueError("Source is not UTF-8 text; binary files are refused.") from exc
    findings = risk_findings(decoded)
    if findings:
        raise ValueError("Potential secret/personal-data markers found; source rejected: " + ", ".join(findings))
    digest = hashlib.sha256(content).hexdigest()
    slug = re.sub(r"[^a-zA-Z0-9_-]+", "-", str(row["source_id"]))[:48].strip("-") or "source"
    destination = inbox_path / f"{slug}-{digest[:12]}{suffix}.txt"
    write_new_regular_file(destination, content, maximum_bytes=MAX_BYTES)
    metadata = dict(row)
    metadata.update({
        "sha256": digest,
        "downloaded_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "original_extension": suffix,
        "inbox_file": destination.name,
        "review_status": "pending_human_review",
    })
    metadata_path = destination.with_suffix(destination.suffix + ".json")
    write_new_regular_file(
        metadata_path,
        json.dumps(metadata, ensure_ascii=False, indent=2).encode("utf-8"),
        maximum_bytes=256_000,
    )
    return metadata


def _json_object_without_duplicate_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def validate_manifest_record(row, expected_split: str, line_number: int = 1) -> dict:
    """Validate external, user-provided, or explicitly project-authored provenance."""
    if not isinstance(row, dict):
        raise ValueError(f"Manifest line {line_number}: each record must be a JSON object.")
    required = (
        "source_id", "project", "split", "license", "attribution",
        "url", "revision", "sha256", "file",
    )
    for field in required:
        if not isinstance(row.get(field), str) or not row[field].strip():
            raise ValueError(f"Manifest line {line_number}: '{field}' must be a non-empty string.")
    if row["split"] != expected_split:
        raise ValueError(
            f"Manifest line {line_number}: split must be '{expected_split}', not '{row['split']}'."
        )
    if row["license"] not in ALLOWED_LICENSES:
        raise ValueError(f"Manifest line {line_number}: License is not in the Apollo allowlist.")
    if not re.fullmatch(r"[0-9a-f]{64}", row["sha256"]):
        raise ValueError(f"Manifest line {line_number}: sha256 must contain exactly 64 lowercase hex characters.")
    filename = row["file"]
    if Path(filename).name != filename or filename in {".", ".."} or not filename.endswith(".txt"):
        raise ValueError(f"Manifest line {line_number}: file must be a plain .txt filename.")

    origin_type = row.get("origin_type")
    if origin_type == "project_authored":
        # First-party curriculum is explicitly distinguished from a human-reviewed
        # external source. We never claim human_reviewed=true for AI-authored drafts.
        if row.get("human_reviewed") is not False:
            raise ValueError(f"Manifest line {line_number}: project-authored content must disclose human_reviewed=false.")
        authored_required = (
            "source_path", "license_path", "license_sha256", "authorship",
            "approval_basis", "origin_revision",
        )
        for field in authored_required:
            if not isinstance(row.get(field), str) or not row[field].strip():
                raise ValueError(f"Manifest line {line_number}: '{field}' must be a non-empty string.")
        if row["license"] != "MIT":
            raise ValueError(f"Manifest line {line_number}: project-authored Apollo curriculum must use the verified MIT license.")
        if row.get("maintainer_scope_approved") is not True:
            raise ValueError(f"Manifest line {line_number}: maintainer_scope_approved must be true.")
        if row.get("license_verified") is not True or row.get("origin_verified") is not True:
            raise ValueError(f"Manifest line {line_number}: project source and license must be explicitly verified.")
        if row.get("privacy_scan_status") != "passed":
            raise ValueError(f"Manifest line {line_number}: privacy_scan_status must be 'passed'.")
        if not re.fullmatch(r"[0-9a-f]{40}", row["origin_revision"]):
            raise ValueError(f"Manifest line {line_number}: origin_revision must be a pinned 40-character Git commit.")
        if row["revision"] != row["origin_revision"]:
            raise ValueError(f"Manifest line {line_number}: revision and origin_revision differ.")
        if row["url"] != "apollo-project://" + row["source_path"]:
            raise ValueError(f"Manifest line {line_number}: project URL/source_path mismatch.")
        if row.get("approval_basis") != (
            "Explicit maintainer request dated 2026-12-30 to prepare and train original Apollo Studio curriculum."
        ):
            raise ValueError(f"Manifest line {line_number}: approval_basis does not match the authorized scope.")
        for value, label in ((row["license_sha256"], "license_sha256"),):
            if not re.fullmatch(r"[0-9a-f]{64}", value):
                raise ValueError(f"Manifest line {line_number}: {label} must contain exactly 64 lowercase hex characters.")
        return row

    if row.get("human_reviewed") is not True:
        raise ValueError(f"Manifest line {line_number}: external/user data requires human_reviewed=true.")
    if origin_type == "user_provided":
        for field in ("source", "authorship_reviewed", "license_reviewed", "origin_reviewed", "privacy_reviewed"):
            if field in {"authorship_reviewed", "license_reviewed", "origin_reviewed", "privacy_reviewed"}:
                if row.get(field) is not True:
                    raise ValueError(f"Manifest line {line_number}: {field} must be true for user-provided data.")
            elif not isinstance(row.get(field), str) or not row[field].strip():
                raise ValueError(f"Manifest line {line_number}: '{field}' must be a non-empty string.")
        if row["url"] != "user-provided://" + row["source_id"]:
            raise ValueError(f"Manifest line {line_number}: user-provided URL/source_id mismatch.")
    else:
        # External files retain the existing human-review, license and robots gate.
        try:
            validate_source(row)
        except (KeyError, ValueError) as exc:
            raise ValueError(f"Manifest line {line_number}: invalid source provenance: {exc}") from exc
    return row


def _verify_project_authored_license(row: dict, manifest_path: Path, line_number: int) -> None:
    """Pin first-party source bytes to the repository revision and verify the MIT license file."""
    repo_root = manifest_path.resolve().parents[3]
    source_relative = Path(row["source_path"])
    license_relative = Path(row["license_path"])
    for relative, field in ((source_relative, "source_path"), (license_relative, "license_path")):
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError(f"Manifest line {line_number}: {field} must be a repository-relative safe path.")
    allowed_sources = {
        "training/studio_curriculum/": "training/studio_curriculum/LICENSE",
        "training/studio_curriculum_v5/": "training/studio_curriculum_v5/LICENSE",
    }
    expected_license = next(
        (license_path for prefix, license_path in allowed_sources.items()
         if row["source_path"].startswith(prefix)),
        None,
    )
    if expected_license is None:
        raise ValueError(f"Manifest line {line_number}: project source must live in an approved first-party curriculum directory.")
    if row["license_path"] != expected_license:
        raise ValueError(f"Manifest line {line_number}: unexpected project license path for its curriculum version.")
    source_path = repo_root / source_relative
    license_path = repo_root / license_relative
    try:
        source_bytes = read_regular_file(source_path, MAX_BYTES)
        license_bytes = read_regular_file(license_path, 100_000)
    except OSError as exc:
        raise ValueError(f"Manifest line {line_number}: could not read pinned project source/license safely: {type(exc).__name__}.") from exc
    if hashlib.sha256(source_bytes).hexdigest() != row["sha256"]:
        raise ValueError(f"Manifest line {line_number}: project source hash differs from the training copy.")
    if hashlib.sha256(license_bytes).hexdigest() != row["license_sha256"]:
        raise ValueError(f"Manifest line {line_number}: MIT license file hash mismatch.")
    license_text = license_bytes.decode("utf-8", errors="strict")
    if "MIT License" not in license_text or "Permission is hereby granted, free of charge" not in license_text:
        raise ValueError(f"Manifest line {line_number}: license file does not contain the expected MIT grant.")
    if "THE SOFTWARE IS PROVIDED" not in license_text:
        raise ValueError(f"Manifest line {line_number}: MIT warranty disclaimer is missing.")


def read_approved_manifest(path: str | Path, expected_split: str) -> list[dict]:
    """Read strict, complete JSONL records; partial final lines and invalid shapes fail closed."""
    path = Path(path)
    try:
        raw = read_regular_file(path, 64 * 1024 * 1024)
    except FileNotFoundError:
        return []
    if not raw:
        return []
    if not raw.endswith(b"\n"):
        raise ValueError(f"Manifest {path} ends with an incomplete record (missing final newline).")
    try:
        decoded = raw.decode("utf-8", errors="strict")
    except UnicodeDecodeError as exc:
        raise ValueError(f"Manifest {path} is not valid UTF-8.") from exc
    records = []
    seen_files = set()
    for number, line in enumerate(decoded.splitlines(), 1):
        if not line.strip():
            raise ValueError(f"Manifest {path}:{number} contains an empty record.")
        try:
            row = json.loads(line, object_pairs_hook=_json_object_without_duplicate_keys)
        except (json.JSONDecodeError, ValueError) as exc:
            raise ValueError(f"Manifest {path}:{number} has invalid JSON: {exc}") from exc
        validate_manifest_record(row, expected_split, number)
        if row.get("origin_type") == "project_authored":
            _verify_project_authored_license(row, path, number)
        if row["file"] in seen_files:
            raise ValueError(f"Manifest {path}:{number} duplicates file '{row['file']}'.")
        seen_files.add(row["file"])
        records.append(row)
    return records


def read_jsonl(path: str | Path) -> list[dict]:
    path = Path(path)
    try:
        raw = read_regular_file(path, 64 * 1024 * 1024)
    except FileNotFoundError:
        return []
    try:
        decoded = raw.decode("utf-8", errors="strict")
    except UnicodeDecodeError as exc:
        raise ValueError(f"Invalid UTF-8 JSONL in {path}") from exc
    records = []
    for number, line in enumerate(decoded.splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line, object_pairs_hook=_json_object_without_duplicate_keys)
        except (json.JSONDecodeError, ValueError) as exc:
            raise ValueError(f"Invalid JSONL in {path}:{number}: {exc}") from exc
        if not isinstance(row, dict):
            raise ValueError(f"Invalid JSONL in {path}:{number}: each record must be a JSON object.")
        records.append(row)
    return records
