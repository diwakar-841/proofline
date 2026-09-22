"""Uploads every file in eval/corpus/ to a running Proofline instance via
POST /api/documents/upload, so golden_set.json's questions have a known,
fixed knowledge base to be answered against.

Usage:
    python -m eval.seed_kb --base-url http://localhost:8000 --api-key ""

Idempotent: routes_documents.py dedupes by content hash per owner (see
app/api/routes_documents.py), so re-running this against a KB that already
has the corpus loaded is a no-op (each upload just reports
"deduplicated": true) rather than creating duplicate documents.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import httpx

CORPUS_DIR = Path(__file__).parent / "corpus"


def seed(base_url: str, api_key: str, user_token: str) -> list[dict]:
    headers = {}
    if api_key:
        headers["X-API-Key"] = api_key
    if user_token:
        headers["X-User-Token"] = user_token

    results = []
    files = sorted(CORPUS_DIR.glob("*.txt"))
    if not files:
        print(f"No corpus files found under {CORPUS_DIR}", file=sys.stderr)
        sys.exit(1)

    with httpx.Client(timeout=60) as client:
        for path in files:
            with open(path, "rb") as fh:
                response = client.post(
                    f"{base_url.rstrip('/')}/api/documents/upload",
                    headers=headers,
                    files={"file": (path.name, fh, "text/plain")},
                )
            if response.status_code >= 400:
                print(f"FAILED to upload {path.name}: {response.status_code} {response.text}", file=sys.stderr)
                sys.exit(1)
            data = response.json()
            status = "deduplicated (already present)" if data.get("deduplicated") else "indexed"
            print(f"  {path.name}: {status}")
            results.append(data)
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://localhost:8000")
    parser.add_argument("--api-key", default="", help="Value for X-API-Key, if the instance has auth_enabled.")
    parser.add_argument(
        "--user-token",
        default="",
        help="Value for X-User-Token, to seed a specific logged-in account's isolated knowledge base "
        "instead of the shared/anonymous one (see app/api/auth.get_current_user_optional).",
    )
    args = parser.parse_args()

    print(f"Seeding eval corpus into {args.base_url} ...")
    seed(args.base_url, args.api_key, args.user_token)
    print("Done.")


if __name__ == "__main__":
    main()
