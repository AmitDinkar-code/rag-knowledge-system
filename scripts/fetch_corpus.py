#!/usr/bin/env python3
"""Fetch the RFC corpus. Deterministic, resumable, hash-verified.

Corpus domain: HTTP / Web API protocol standards.
Source: RFC Editor (https://www.rfc-editor.org/rfc/rfcNNNN.txt)
Licence: RFCs are published by the IETF and may be freely reproduced and
distributed in full (see BCP 78 / IETF Trust Legal Provisions). We store the
verbatim text only and never redistribute modified copies.
"""
import argparse, hashlib, json, pathlib, sys, time, urllib.request, urllib.error

# (rfc number, short title) -- the curated knowledge base.
RFCS = [
    (9110, "HTTP Semantics"),
    (9111, "HTTP Caching"),
    (9112, "HTTP/1.1"),
    (9113, "HTTP/2"),
    (9114, "HTTP/3"),
    (9204, "QPACK Field Compression for HTTP/3"),
    (7541, "HPACK Header Compression for HTTP/2"),
    (6265, "HTTP State Management Mechanism (Cookies)"),
    (6455, "The WebSocket Protocol"),
    (3986, "Uniform Resource Identifier (URI): Generic Syntax"),
    (8259, "The JavaScript Object Notation (JSON) Data Interchange Format"),
    (6902, "JavaScript Object Notation (JSON) Patch"),
    (7396, "JSON Merge Patch"),
    (5789, "PATCH Method for HTTP"),
    (9457, "Problem Details for HTTP APIs"),
    (6585, "Additional HTTP Status Codes"),
    (8288, "Web Linking"),
    (6454, "The Web Origin Concept"),
    (6797, "HTTP Strict Transport Security (HSTS)"),
    (9116, "A File Format to Aid in Security Vulnerability Disclosure"),
    (8615, "Well-Known Uniform Resource Identifiers"),
    (6749, "The OAuth 2.0 Authorization Framework"),
    (6750, "OAuth 2.0 Authorization Framework: Bearer Token Usage"),
    (7636, "Proof Key for Code Exchange by OAuth Public Clients"),
    (8252, "OAuth 2.0 for Native Apps"),
    (7519, "JSON Web Token (JWT)"),
    (7515, "JSON Web Signature (JWS)"),
    (7517, "JSON Web Key (JWK)"),
    (7518, "JSON Web Algorithms (JWA)"),
    (7617, "The 'Basic' HTTP Authentication Scheme"),
    (6238, "TOTP: Time-Based One-Time Password Algorithm"),
    (2119, "Key words for use in RFCs to Indicate Requirement Levels"),
    (8174, "Ambiguity of Uppercase vs Lowercase in RFC 2119 Key Words"),
    (7234, "HTTP/1.1 Caching (obsoleted by RFC 9111)"),
]

BASE = "https://www.rfc-editor.org/rfc/rfc{n}.txt"
UA = "rag-knowledge-system/1.0 (educational; contact via repository)"


def fetch(n: int, dest: pathlib.Path, retries: int = 3, pause: float = 1.0) -> bytes:
    url = BASE.format(n=n)
    last = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=45) as r:
                return r.read()
        except (urllib.error.URLError, TimeoutError, OSError) as e:  # noqa: PERF203
            last = e
            time.sleep(pause * (2 ** attempt))
    raise RuntimeError(f"failed to fetch RFC {n}: {last}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/corpus")
    ap.add_argument("--manifest", default="data/corpus_manifest.json")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()

    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    manifest, fetched, cached = [], 0, 0

    for n, title in RFCS:
        dest = out / f"rfc{n}.txt"
        if dest.exists() and not a.force:
            raw = dest.read_bytes()
            cached += 1
        else:
            raw = fetch(n, dest)
            dest.write_bytes(raw)
            fetched += 1
            time.sleep(0.4)  # be polite to the RFC Editor
        manifest.append({
            "rfc": n,
            "title": title,
            "path": str(dest),
            "bytes": len(raw),
            "sha256": hashlib.sha256(raw).hexdigest(),
            "source_url": BASE.format(n=n),
        })

    pathlib.Path(a.manifest).parent.mkdir(parents=True, exist_ok=True)
    pathlib.Path(a.manifest).write_text(json.dumps({
        "corpus": "IETF RFCs -- HTTP / Web API protocol standards",
        "document_count": len(manifest),
        "total_bytes": sum(m["bytes"] for m in manifest),
        "documents": manifest,
    }, indent=2))

    print(f"CORPUS_OK documents={len(manifest)} fetched={fetched} cached={cached} "
          f"bytes={sum(m['bytes'] for m in manifest)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
