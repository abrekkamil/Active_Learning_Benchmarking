"""Check every DOI in a reference list against Crossref (R1 minor comment 1).

Usage:
    python3 scripts/revision/check_dois.py refs.bib            # BibTeX
    python3 scripts/revision/check_dois.py refs.txt            # any text: DOIs found by pattern
    python3 scripts/revision/check_dois.py refs.bib --csv out.csv

For each DOI it reports:
  OK        the DOI resolves and the title in the file (if any) matches Crossref's title
  MISMATCH  the DOI resolves, but to a different title (typical copy-paste error)
  NOTFOUND  Crossref does not know the DOI (typo, or a DataCite DOI such as arXiv/Zenodo: check by hand)
Entries without a DOI are listed so they can be looked up.

Only DOIs are sent to Crossref (no other data). One request per DOI, with a pause between requests.
"""
import argparse
import csv
import difflib
import json
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

DOI_RE = re.compile(r"10\.\d{4,9}/[^\s\"'<>{},]+", re.I)
UA = "doi-check/0.1 (reference list check)"


def norm(s):
    s = re.sub(r"[{}\\$]", "", s or "")
    s = re.sub(r"[^a-z0-9 ]", " ", s.lower())
    return " ".join(s.split())


def parse_bib(text):
    out = []
    for m in re.finditer(r"@\w+\s*\{\s*([^,]+),(.*?)\n\}", text, re.S):
        key, body = m.group(1).strip(), m.group(2)
        f = {}
        for fm in re.finditer(r"(\w+)\s*=\s*(\{(?:[^{}]|\{[^{}]*\})*\}|\"[^\"]*\")", body):
            f[fm.group(1).lower()] = fm.group(2)[1:-1].strip()
        doi = f.get("doi", "")
        doi = re.sub(r"^https?://(dx\.)?doi\.org/", "", doi, flags=re.I)
        out.append({"key": key, "title": f.get("title", ""), "doi": doi})
    return out


def parse_text(text):
    out = []
    for i, line in enumerate(text.splitlines(), 1):
        for d in DOI_RE.findall(line):
            out.append({"key": f"line {i}", "title": line.strip()[:200], "doi": d.rstrip(".;)")})
    return out


def crossref(doi):
    url = "https://api.crossref.org/works/" + urllib.parse.quote(doi, safe="/")
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    try:
        with urllib.request.urlopen(req, timeout=20) as r:
            return json.load(r)["message"]
    except urllib.error.HTTPError as e:
        if e.code == 404:
            return None
        raise


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("file")
    ap.add_argument("--csv")
    ap.add_argument("--pause", type=float, default=0.5)
    a = ap.parse_args()
    text = open(a.file, encoding="utf-8", errors="replace").read()
    refs = parse_bib(text) if "@" in text and a.file.endswith(".bib") else parse_text(text)
    rows = []
    for r in refs:
        if not r["doi"]:
            rows.append({**r, "status": "NO_DOI", "crossref_title": "", "similarity": ""})
            continue
        m = crossref(r["doi"])
        time.sleep(a.pause)
        if m is None:
            rows.append({**r, "status": "NOTFOUND", "crossref_title": "", "similarity": ""})
            continue
        ct = (m.get("title") or [""])[0]
        if r["title"] and not a.file.endswith(".bib"):
            # plain text line: check whether Crossref's title appears in the line
            sim = 1.0 if norm(ct) and norm(ct) in norm(r["title"]) else difflib.SequenceMatcher(
                None, norm(ct), norm(r["title"])).ratio()
        elif r["title"]:
            sim = difflib.SequenceMatcher(None, norm(ct), norm(r["title"])).ratio()
        else:
            sim = 1.0
        status = "OK" if sim >= 0.85 else "MISMATCH"
        rows.append({**r, "status": status, "crossref_title": ct, "similarity": f"{sim:.2f}"})
    for r in rows:
        print(f"{r['status']:9s} {r['key']:25s} {r['doi']:40s} {r['crossref_title'][:70]}")
    n = {s: sum(r["status"] == s for r in rows) for s in ("OK", "MISMATCH", "NOTFOUND", "NO_DOI")}
    print("summary:", n)
    if a.csv:
        with open(a.csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["key", "status", "doi", "title", "crossref_title", "similarity"])
            w.writeheader()
            w.writerows(rows)
    return 1 if n["MISMATCH"] or n["NOTFOUND"] else 0


if __name__ == "__main__":
    sys.exit(main())
