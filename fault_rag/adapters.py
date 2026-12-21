"""Offline raw export adapters. Output is evidence for review, never a published fault."""
from __future__ import annotations

import csv
import re

from .store import canonical, digest, file_digest, files, load_json, load_lines, require, visible_input

DOCUMENTS = {".md", ".txt", ".pdf"}


def document(path):
    """Extract a document with page locators. A scanned PDF needs a reviewed transcript."""
    if path.suffix.lower() == ".pdf":
        try:
            from pypdf import PdfReader
        except ImportError as exc:
            raise ValueError("PDF input requires pypdf") from exc
        try:
            pages = [p.extract_text() or "" for p in PdfReader(path).pages]
        except Exception as exc:
            raise ValueError(f"cannot read PDF {path.name}") from exc
        require(all(p.strip() for p in pages), f"{path.name}: provide text for scanned or blank pages")
        return "\n\n".join(f"[page {i}]\n{t}" for i, t in enumerate(pages, 1))
    require(path.suffix.lower() in DOCUMENTS, f"unsupported attachment {path.name}")
    return path.read_text(encoding="utf-8-sig")


def table(path):
    if path.suffix.lower() == ".csv":
        with path.open(encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            require(reader.fieldnames and len(set(reader.fieldnames)) == len(reader.fieldnames),
                    f"{path.name}: missing or duplicate columns")
            rows = list(reader)
            require(all(None not in r for r in rows), f"{path.name}: too many columns")
            return rows
    return load_json(path) if path.suffix.lower() == ".json" else load_lines(path)


def extract(root, recipe):
    """One keyed table or a directory of documents. Resolve attachments only inside the snapshot."""
    assets = {rel: path for rel, path in files(root) if visible_input(rel)}
    adapter = recipe.get("adapter", "csv")
    suffixes = {"csv": ".csv", "csv-with-attachments/v1": ".csv", "jsonl": ".jsonl",
                "json": ".json", "documents": None}
    require(adapter in suffixes, f"unsupported adapter {adapter!r}")
    if adapter == "documents":
        for rel, path in assets.items():
            require(path.suffix.lower() in DOCUMENTS, f"unsupported document {rel}")
            text = document(path)
            require(text.strip(), f"empty document {rel}")
            yield {"key": rel, "fields": {"title": path.stem, "observation": text},
                   "spans": [{"artifact": rel, "locator": "document", "digest": file_digest(path)}],
                   "blocked": []}
        return
    matches = [r for r in assets if r.lower().endswith(suffixes[adapter])]
    rel = recipe.get("input") or (matches[0] if len(matches) == 1 else None)
    require(rel in matches, f"choose one {suffixes[adapter]} table using input in recipe.yaml")
    rows = table(assets[rel])
    require(isinstance(rows, list) and rows, "expected a nonempty record list")
    key_column = recipe.get("record_key", "id")
    mapping = recipe.get("fields", {"observation": "symptom"})
    require(isinstance(mapping, dict) and "observation" in mapping, "map an observation field")
    allowed = {"title", "observation", "mechanism", "remediation", "trigger_surface", "signature",
               "repro", "detect", "subsystem", "stack", "component", "evidence", "source"}
    require(not set(mapping) - allowed, f"unsupported fields: {sorted(set(mapping) - allowed)}")
    seen = set()
    for row in rows:
        require(isinstance(row, dict), "a table row must be an object")
        raw_key = row.get(key_column)
        require(type(raw_key) in (str, int), f"missing stable key {key_column}")
        key = str(raw_key).strip()
        require(key and key not in seen, f"empty or duplicate record key {key!r}")
        seen.add(key)
        require(all(col in row for col in mapping.values()), f"{key}: missing mapped column")
        fields = {field: str(row[col]).strip() for field, col in mapping.items()
                  if row[col] is not None and str(row[col]).strip()}
        spans = [{"artifact": rel, "locator": f"{key_column}={key}", "digest": digest(canonical(row))}]
        blocked = []
        if not fields.get("observation"):
            blocked.append("missing observation")
        if fields.get("evidence"):
            attachment = fields["evidence"]
            if attachment not in assets:
                blocked.append(f"missing attachment: {attachment}")
            else:
                text = document(assets[attachment])
                if not text.strip():
                    blocked.append(f"empty attachment: {attachment}")
                fields["attachment_text"] = text
                spans.append({"artifact": attachment, "locator": "document",
                              "digest": file_digest(assets[attachment])})
        yield {"key": key, "fields": fields, "spans": spans, "blocked": blocked}


def draft(record, eid):
    f = record["fields"]
    observation = f.get("observation", "")
    title = (f.get("title") or observation or record["key"]).splitlines()[0]
    slug = re.sub("[^a-z0-9]+", "_", title.lower()).strip("_")[:64].strip("_")
    evidence = [{"kind": "citation", "text": s["artifact"] + " " + s["locator"]}
                for s in record["spans"]]
    original = {"behavior": observation}
    for field in ("mechanism", "trigger_surface", "signature", "repro", "source"):
        if f.get(field):
            original[field] = f[field]
    if f.get("attachment_text"):
        original["notes"] = [f["attachment_text"]]
    return {
        "id": eid, "legacy_ids": [], "slug": slug or "case_" + eid.lower().replace("-", "_"),
        "aliases": [], "title": title[:80], "kind": "故障", "status": "pending_audit",
        "cause": {"objects": [{k: f.get(k, "待定") for k in ("subsystem", "stack", "component")}],
                  "behavior": f.get("mechanism", "待定")},
        "effect": {"objects": ["待定"], "detail": observation[:150] or "待定", "visibility": "待定"},
        "mitigation": {"detect": f.get("detect", "待定"), "fix": f.get("remediation", "待定")},
        "labels": {"family": "待定", "trigger": "待定", "stage": "待定",
                   "confidence": "documented", "coverage": "NEW", "discovered": "待定"},
        "remarks": "", "evidence": evidence, "relations": [], "original": original,
    }
