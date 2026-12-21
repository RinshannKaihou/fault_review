"""Validation and import of data-only releases. No adapter code runs on consumers."""
from __future__ import annotations

from collections import Counter
from pathlib import Path
import re

from normalize import validate
from . import parse
from .store import (BUILTINS, ENTRY_ID, NEG_ID, ROOT, config, file_digest, files,
                    hexkey, home, install_tree, load_json, load_lines, name,
                    read_yaml, require, tree_pin)

FORMAT = "fault-pack/v1"
SCHEMA = "fault-entry/v1"
PATTERN = re.compile(r"PAT-[A-Z][A-Z0-9]{0,15}-[0-9]{4,}")
EXTRA_FILES = {"lineage.jsonl", "relations.jsonl", "eval/cases.jsonl", "rejected.md", "blindspots.md"}


def vocab_pin():
    return file_digest(ROOT / "normalize/vocab.yaml")


def accepted_file(rel):
    if rel in EXTRA_FILES:
        return True
    path = Path(rel)
    if len(path.parts) != 2:
        return False
    folder = path.parts[0]
    if folder == "entries":
        return path.suffix == ".yaml" and ENTRY_ID.fullmatch(path.stem)
    if folder == "patterns":
        return path.suffix == ".yaml" and PATTERN.fullmatch(path.stem)
    if folder == "negatives":
        return path.suffix == ".md" and (ENTRY_ID.fullmatch(path.stem) or NEG_ID.fullmatch(path.stem))
    if folder == "graphs":
        return path.suffix == ".json" and ENTRY_ID.fullmatch(path.stem)
    return False


def target(repo, spec):
    if isinstance(spec, dict):
        require(set(spec) == {"repo", "id"}, "a qualified reference requires repo and id")
    else:
        require(isinstance(spec, str), "invalid reference")
    r, eid = parse.target_key(repo, spec)
    require(isinstance(r, str), "invalid reference owner")
    if r not in BUILTINS:
        name(r, source=True)
    require(isinstance(eid, str) and (ENTRY_ID.fullmatch(eid) or NEG_ID.fullmatch(eid)),
            f"invalid reference {r}/{eid}")
    return r, eid


def validate_entry(y, filename, vocab):
    """Wrap migration-era semantic checks in a strict, versioned release envelope."""
    eid = y.get("id")
    require(isinstance(eid, str) and ENTRY_ID.fullmatch(eid), f"bad ID in {filename}")
    require(not eid.startswith(("INF-", "TRN-", "NEG-", "PAT-")), f"{eid}: reserved prefix")
    require(y.get("status") in ("active", "merged", "retired"), f"{eid}: unreviewed status")
    require(isinstance(y.get("slug"), str) and re.fullmatch(r"[a-zA-Z0-9_]+", y["slug"]),
            f"{eid}: invalid snake_case slug")
    require(isinstance(y.get("title"), str) and y["title"].strip(), f"{eid}: missing title")
    for k in ("labels", "cause", "effect", "original", "mitigation"):
        require(isinstance(y.get(k), dict), f"{eid}: expected mapping for {k}")
    for k in ("legacy_ids", "aliases", "relations", "evidence"):
        require(isinstance(y.get(k, []), list), f"{eid}: expected list for {k}")
    require(all(isinstance(x, str) and x for x in y.get("aliases", [])), f"{eid}: invalid aliases")
    require(all(type(x) in (str, int, float) for x in y.get("legacy_ids", [])),
            f"{eid}: invalid legacy IDs")
    require(all(isinstance(x, dict) for x in y.get("relations", [])), f"{eid}: invalid relation")
    require(all(isinstance(y[field].get(k), str) for field, k in
                (("cause", "behavior"), ("effect", "detail"),
                 ("mitigation", "detect"), ("mitigation", "fix"))), f"{eid}: invalid narrative fields")
    require(any(isinstance(y["original"].get(k), str) and y["original"][k].strip()
                for k in ("mechanism", "behavior", "source", "signature", "trigger_surface")),
            f"{eid}: missing original narrative")
    if y.get("pattern"):
        require(isinstance(y["pattern"], str) and PATTERN.fullmatch(y["pattern"]),
                f"{eid}: invalid pattern")
    # Evidence providers are source-specific. Require a typed web link or a
    # textual citation, without registering a provider in the public engine.
    kinds = set()
    for ev in y.get("evidence", []):
        require(isinstance(ev, dict) and isinstance(ev.get("kind"), str)
                and re.fullmatch(r"[a-z][a-z0-9_]*", ev["kind"]), f"{eid}: invalid evidence type")
        if ev["kind"] == "citation":
            require(isinstance(ev.get("text"), str) and ev["text"].strip(), f"{eid}: empty citation")
        else:
            require(isinstance(ev.get("url"), str) and re.fullmatch(r"https?://[^\s/]+\S*", ev["url"]),
                    f"{eid}: expected an evidence URL")
            kinds.add(ev["kind"])
    report = validate.Report()
    try:
        validate.check_entry(y, filename, vocab, report, id_re=ENTRY_ID, evidence_kinds=kinds)
    except (KeyError, TypeError, AttributeError) as exc:
        raise ValueError(f"{eid}: invalid entry fields: {exc}") from exc
    require(not report.errors, " | ".join(report.errors))
    return report.warnings


def _validate_cases(path, repo, visible):
    """Use the public case schema, deferring only foreign membership to composition."""
    if not path.exists():
        return
    from eval import run_eval

    keys = {(repo, eid) for eid in visible}
    try:
        cases = load_lines(path)
        for case in cases:
            require(isinstance(case, dict) and isinstance(case.get("relevant"), list),
                    "expected a case with relevant entries")
            for ref in case["relevant"]:
                require(isinstance(ref, dict), "expected a qualified relevant entry")
                owner, eid = target(repo, ref)
                if owner != repo:
                    keys.add((owner, eid))
        run_eval.validate_cases(cases, keys)
        for case in cases:
            for key, value in case["filters"].items():
                expected = bool if key in ("include_neg", "include_pointers") else str
                require(isinstance(value, expected), f"invalid filter {key}")
    except (TypeError, ValueError) as exc:
        raise ValueError(f"eval/cases.jsonl: {exc}") from exc


def _validate_graph(path, repo, entries, warnings):
    from topology import lifecycle

    eid = path.stem
    require(eid in entries and entries[eid]["status"] == "active" and
            entries[eid]["kind"] == "故障", f"orphan graph {eid}")
    reviewed = load_json(path)
    require(isinstance(reviewed, dict) and reviewed.get("id") == eid and
            isinstance(reviewed.get("graph"), dict) and reviewed["graph"].get("id") == eid
            and isinstance(reviewed.get("model"), str) and reviewed["model"].strip()
            and isinstance(reviewed.get("sha256"), str) and
            re.fullmatch("[a-f0-9]{64}", reviewed["sha256"]), f"invalid graph metadata {eid}")
    entry = path.parent.parent / "entries" / (eid + ".yaml")
    if reviewed["sha256"] != hexkey(file_digest(entry)):
        # An obsolete graph is never rendered or bound to the new evidence.
        warnings.append(f"{eid}: stale graph, using the basic view")
        return
    try:
        lifecycle.bind(reviewed["graph"], entries[eid], lifecycle.ontology(), (repo, entry.name))
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"{eid}: invalid graph: {exc}") from exc


def validate_payload(root, repo):
    """Validate only source-local identities. External resolution happens at build."""
    vocab = validate.load_vocab()
    entries, patterns, negatives, warnings, legacy = {}, set(), {}, [], Counter()
    for rel, path in files(root):
        if rel == "catalog.json":
            continue
        require(accepted_file(rel), f"unexpected pack file: {rel}")
        if rel.startswith("entries/"):
            y = read_yaml(path)
            warnings.extend(validate_entry(y, path.name, vocab))
            entries[y["id"]] = y
            legacy.update(str(x) for x in y["legacy_ids"])
        elif rel.startswith("patterns/"):
            pat = read_yaml(path)
            require(pat.get("id") == path.stem, f"pattern filename mismatch: {rel}")
            patterns.add(path.stem)
        elif rel.startswith("negatives/"):
            require(path.read_text(encoding="utf-8").strip(), f"empty negative: {rel}")
            require(path.stem not in negatives, f"duplicate negative {path.stem}")
            negatives[path.stem] = path
        elif rel in ("rejected.md", "blindspots.md"):
            chunks = parse.parse_negative_doc(str(path), repo, path.stem.rstrip("s"))
            for chunk in chunks:
                require(chunk["id"] not in negatives, "duplicate negative")
                negatives[chunk["id"]] = path
    for eid in negatives:
        require(not eid.startswith("PAT-") and parse.target_key(repo, eid)[0] == repo,
                f"reserved negative ID {eid}")
    require(not (entries.keys() & negatives.keys()), "ID reused across negative and entry")
    require(not any(n > 1 for n in legacy.values()), "duplicate local legacy ID")
    visible = {eid: root / "entries" / (eid + ".yaml") for eid, y in entries.items()
               if y["status"] == "active"}
    visible.update(negatives)
    redirects = {}
    for eid, y in entries.items():
        if y.get("pattern"):
            require(y["pattern"] in patterns, f"{eid}: unknown pattern")
        if y["status"] == "merged":
            r, dest = target(repo, y["merged_into"])
            require(r == repo and dest in entries, f"{eid}: invalid local merge target")
            redirects[eid] = dest
        for rel in y["relations"]:
            require(rel.get("kind") in ("cross", "var"), f"{eid}: invalid relation kind")
            if "target" not in rel:
                require(rel.get("target_raw"), f"{eid}: missing relation target")
                continue
            r, dest = target(repo, rel["target"])
            if r == repo:
                require(dest in entries or dest in negatives, f"{eid}: missing target {dest}")
                if y["status"] == "active" and dest in entries:
                    require(entries[dest]["status"] != "retired", f"{eid}: inactive target {dest}")
    for eid in redirects:
        seen = set()
        while eid in redirects:
            require(eid not in seen, f"merge cycle at {eid}")
            seen.add(eid)
            eid = redirects[eid]
        require(entries[eid]["status"] == "active", f"merge ends at inactive target {eid}")
    for path in (root / "graphs").glob("*.json"):
        _validate_graph(path, repo, entries, warnings)
    _validate_cases(root / "eval/cases.jsonl", repo, visible)
    lineage = load_lines(root / "lineage.jsonl")
    seen = set()
    for record in lineage:
        require(isinstance(record, dict) and set(record) == {"id", "key", "slot", "revision", "spans"},
                "invalid lineage record")
        eid = record["id"]
        require(eid not in seen and (eid in entries or eid in negatives),
                "duplicate or unknown lineage ID")
        seen.add(eid)
        hexkey(record["revision"])
        require(isinstance(record["spans"], list) and record["spans"], "lineage needs evidence")
        for span in record["spans"]:
            require(isinstance(span, dict) and set(span) == {"artifact", "locator", "digest"}
                    and span["locator"] and span["artifact"], "invalid evidence span")
            hexkey(span["digest"])
    assertions = load_lines(root / "relations.jsonl")
    for rel in assertions:
        require(isinstance(rel, dict) and rel.get("kind") in ("cross", "var") and
                isinstance(rel.get("evidence"), str) and rel["evidence"].strip(),
                "reviewed edges require evidence and a relation kind")
        for side in ("source", "target"):
            require(isinstance(rel.get(side), dict), "edges require qualified endpoints")
            owner, eid = target(repo, rel[side])
            pin = rel.get(side + "_digest")
            require(isinstance(pin, str), f"missing {side}_digest")
            hexkey(pin)
            if owner == repo:
                require(eid in visible, f"unknown or inactive local {side} {eid}")
                require(file_digest(visible[eid]) == pin, f"stale {side}_digest for {eid}")
    require(entries or negatives or assertions, "empty pack")
    return {"entries": len(entries), "negative": len(negatives), "assertions": len(assertions),
            "warnings": warnings}


def read_pack(root, expected=None):
    require(root.is_dir() and not root.is_symlink(), f"missing pack {root}")
    path = root / "catalog.json"
    require(not path.is_symlink(), "linked manifest")
    manifest = load_json(path)
    require(isinstance(manifest, dict) and manifest.get("format") == FORMAT and
            manifest.get("entry_schema") == SCHEMA,
            "incompatible pack or entry schema")
    require(manifest.get("visibility") == "internal", "only private packs may be imported")
    repo = name(manifest.get("repo"), source=True)
    require(expected is None or repo == expected, "pack name differs from lock")
    require(manifest.get("vocabulary") == vocab_pin(), f"{repo}: incompatible vocabulary")
    for key in ("snapshot", "recipe", "review"):
        hexkey(manifest.get(key))
    owner = name(manifest.get("owner"))
    owners = config().get("owners")
    if owners is not None:
        require(isinstance(owners, dict) and owners.get(repo) == owner,
                f"untrusted source owner for {repo}")
    required = manifest.get("requires")
    require(isinstance(required, list), "requires must be a source list")
    for r in required:
        require(isinstance(r, str) and r != repo, "invalid source dependency")
        if r not in BUILTINS:
            name(r, source=True)
    validate_payload(root, repo)
    return manifest


def pack_root(repo, pin):
    return home() / "store" / "packs" / name(repo, source=True) / hexkey(pin)


def inspect_pack(path, expected=None, expected_pin=None):
    """Read and validate a candidate before any copy into the store."""
    pin = tree_pin(path)
    require(expected_pin is None or pin == expected_pin, f"{expected}: pack digest mismatch")
    return pin, read_pack(path, expected)


def import_pack(path):
    """Install a checked local copy for a source release."""
    pin, manifest = inspect_pack(path)
    repo = manifest["repo"]
    dest = pack_root(repo, pin)
    install_tree(path, dest.parent, pin=pin)
    return repo, pin
