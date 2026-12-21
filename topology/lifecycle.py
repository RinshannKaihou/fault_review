"""Compile evidence-backed, case-scoped graphs into a portable HTML explorer."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import os
import sys
from tempfile import NamedTemporaryFile

import yaml

ROOT = Path(__file__).resolve().parents[1]
if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))
from topology import lifecycle_basic, lifecycle_pending

HERE = ROOT / "docs" / "lifecycle-graph"
PROMOTED = HERE / "approved"
CANDIDATES = ROOT / "data" / "lifecycle" / "candidates"
CAT = ROOT / "catalogs"
LOCK = HERE / "sources.lock.json"
INDEX = HERE / "index.html"
LOADER = getattr(yaml, "CSafeLoader", yaml.SafeLoader)
FIELDS = {"cause.behavior", "effect.detail", "original.mechanism", "original.behavior",
          "original.trigger_surface", "original.signature", "original.repro",
          "mitigation.detect", "mitigation.fix"}


def packed(obj):
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"))


def sha(b):
    return hashlib.sha256(b).hexdigest()


def require(ok, text):
    if not ok:
        raise ValueError(text)


def entry_path(key):
    require(re.fullmatch(r"(?:INF|TRN)-[0-9]{4,}", key), f"invalid ID {key}")
    repo = "inference" if key.startswith("INF-") else "training"
    return CAT / repo / "entries" / (key + ".yaml")


def read_source(key):
    path = entry_path(key)
    raw = path.read_bytes()
    y = yaml.load(raw, Loader=LOADER)
    require(y["id"] == key and y["status"] == "active" and y["kind"] == "故障",
            f"{key} must be a matching active fault")
    return y, sha(raw)


def load_rows():
    rows = {}
    for file in sorted((HERE / "extractions").glob("*.jsonl")):
        for line, text in enumerate(file.read_text(encoding="utf8").splitlines(), 1):
            g = json.loads(text)
            key = g["id"]
            require(key not in rows, f"{file.name}:{line}: repeated {key}")
            rows[key] = g

    return rows


def bind(g, y, ontology, location=None):
    """Resolve every edge back to its own YAML. Never infer a chain from effect.objects."""
    key = g["id"]
    require(key == y["id"], "source mismatch")
    require(isinstance(g.get("nodes"),list) and isinstance(g.get("edges"),list),
            "expected lists of nodes and edges")
    require(2 <= len(g["nodes"]) <= 32, "expected 2–32 nodes")
    require(all(isinstance(row,list) and len(row)==2 for row in g["nodes"]), "invalid node")
    require(all(isinstance(row,list) for row in g["edges"]), "invalid edge")
    modules = {mid: lane["id"] for lane in ontology["groups"] for mid in lane["modules"]}
    require(set(g) == {"id","nodes","edges","limit"}, "unknown or missing fields")
    require(isinstance(g["limit"], str) and g["limit"].strip(), "missing limit")
    nodes, texts, edges, pairs = [], {}, [], set()
    for i, (mid, title) in enumerate(g["nodes"]):
        require(mid in modules, f"unknown module {mid}")
        require(isinstance(title,str) and 0 < len(title.strip()) <= 40, f"bad node {i}")
        require(not any(n["label"] == title for n in nodes), "duplicate node")
        nodes.append({"id": f"{key}:{i}", "module":mid, "group":modules[mid], "label":title})
    require(len(nodes) >= 2, "need at least one supported pair")
    neighbors = [set() for _ in nodes]
    actions, origins = set(), set()
    for i, row in enumerate(g["edges"]):
        require(len(row) in (5,7), f"wrong edge shape {i}")
        a,b,verb,*refs = row
        require(type(a) is int and type(b) is int and 0 <= a < b < len(nodes), f"invalid order on edge {i}")
        require(verb in ontology["relations"] and (a,b) not in pairs, f"bad relation {row[:3]}")
        pairs.add((a,b))
        neighbors[a].add(b)
        neighbors[b].add(a)
        origins.add(a)
        if ontology["relations"][verb] == "action":
            actions.add(b)
        evidence = []
        for path, quote in zip(refs[::2], refs[1::2]):
            require(path in FIELDS, f"unknown evidence path {path}")
            section,field = path.split(".")
            source = (y.get(section) or {}).get(field)
            require(isinstance(source,str) and source.strip() not in ("待定","N/A")
                    and isinstance(quote,str) and 6 <= len(quote.strip()) <= 220
                    and quote in source, f"unmatched evidence {i} {path} {quote!r}")
            start = source.index(quote)
            texts[path] = source
            evidence.append({"field":path, "quote":quote, "start":start, "end":start+len(quote)})
        edges.append({"from":a,"to":b,"type":verb,"refs":evidence})
    require(not (origins & actions), "a check or remedy cannot propagate")
    seen, stack = {0}, [0]
    while stack:
        for j in neighbors[stack.pop()] - seen:
            stack.append(j)
            seen.add(j)
    require(len(seen) == len(nodes), "disconnected subgraph")
    return {**metadata(y, location),"nodes":nodes,"edges":edges,"texts":texts,"limit":g["limit"]}


def metadata(y, location=None):
    key=y["id"]
    if location is None:
        src=entry_path(key)
        location = (src.parents[1].name, src.relative_to(ROOT).as_posix())
    repo, filename = location
    cause, effect = y.get("cause") or {}, y.get("effect") or {}
    return {"id":key,"name":y["slug"],"repo":repo,"title":y["title"],
            "file":filename,"confidence":y["labels"]["confidence"],
            "stage":y["labels"].get("stage"),"cause":cause.get("objects") or [],
            "effects":effect.get("objects") or [],"vis":effect.get("visibility") or "待定",
            "phenomenon":effect.get("detail") or "","mechanism":cause.get("behavior") or "",
            "sources":[r["url"] for r in y.get("evidence") or []
                       if re.match(r"^https?://", r.get("url") or "")]}


def ontology():
    return json.loads((HERE/"ontology.json").read_text(encoding="utf8"))


def prompt_item(key):
    y, digest = read_source(key)
    source = {k:y[k] for k in ("id","title","cause","effect","original","mitigation","labels") if k in y}
    return {"id":key,"sha256":digest,"instruction":(HERE/"EXTRACT.md").read_text(encoding="utf8"),
            "source":source}



def snapshot():
    """Inventory only active faults in the canonical, vendored catalog."""
    for repo in ("inference", "training"):
        paths = sorted((CAT / repo / "entries").glob("*.yaml"))
        require(paths, f"missing {repo} catalog")
        for path in paths:
            raw = path.read_bytes()
            y = yaml.load(raw, Loader=LOADER)
            if y["kind"] != "故障" or y["status"] != "active":
                continue
            require(path == entry_path(y["id"]), f"identity mismatch: {path}")
            yield y, sha(raw)


def approved():
    """The original reviewed seed is immutable. Newly reviewed rows supersede it by ID."""
    seed = load_rows()
    pins = json.loads(LOCK.read_text(encoding="utf8"))
    require(seed.keys() == pins.keys(), "seed graphs and source lock disagree")
    rows = {key: {"id": key, "graph": g, "sha256": pins[key], "model": "Codex"}
            for key, g in seed.items()}
    for file in sorted(PROMOTED.glob("*.json")):
        row = json.loads(file.read_text(encoding="utf8"))
        key = row["id"]
        require(key == file.stem == row["graph"]["id"] and row["model"], f"invalid {file}")
        require(re.fullmatch("[a-f0-9]{64}", row["sha256"]), f"invalid digest in {file}")
        rows[key] = row
    return rows


def pending_ids():
    rows = approved()
    return [y["id"] for y, digest in snapshot()
            if rows.get(y["id"], {}).get("sha256") != digest]


def atomic_write(path, body):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False, mode="w", encoding="utf8") as stream:
        tmp = Path(stream.name)
        stream.write(body)
    try:
        tmp.chmod(0o644)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def accept(keys):
    """Explicit review step; a valid response alone never enters the published graph."""
    rows, model, staged = approved(), ontology(), {}
    for key in keys:
        y, digest = read_source(key)
        candidate = json.loads((CANDIDATES / f"{key}.json").read_text(encoding="utf8"))
        require(candidate["id"] == key and candidate["sha256"] == digest, f"stale candidate: {key}")
        require(rows.get(key, {}).get("sha256") != digest, f"{key} already current")
        require(isinstance(candidate["model"], str) and candidate["model"].strip(), "no model")
        bind(candidate["graph"], y, model)
        staged[key] = {k: candidate[k] for k in ("id", "sha256", "model", "graph")}
    for key, row in staged.items():
        atomic_write(PROMOTED / f"{key}.json", json.dumps(row, ensure_ascii=False, indent=2)+"\n")
    return sorted(staged)


def record(y, digest, row, model, location=None):
    # All records share the same catalog projection. Only a matching, reviewed
    # graph may contribute directed relations. Revisions fall back immediately.
    basic = lifecycle_basic.project(y)
    stale = bool(row and row["sha256"] != digest)
    if row and not stale:
        rec = bind(row["graph"], y, model, location)
        # Promotion must not make unquoted mechanisms and remedies disappear
        # from a user's search or prevent comparing them with the graph.
        rec["texts"] = {**lifecycle_pending.fields(y), **rec["texts"]}
        rec.update(state="ready", model=row["model"])
    else:
        rec = metadata(y, location)
        rec.update(state="basic" if basic["complete"] else "partial", nodes=[], edges=[], model=None,
                   texts=lifecycle_pending.fields(y), flags=lifecycle_pending.flags(y), limit="")
    rec.update(sha256=digest, basic=basic, stale=stale)
    return rec


def assemble():
    model, rows = ontology(), approved()
    records, counts, pins = [], {"inference": 0, "training": 0}, {}
    for y, digest in snapshot():
        key = y["id"]
        require(key not in pins, f"duplicate active ID {key}")
        try:
            rec = record(y, digest, rows.get(key), model)
        except (KeyError, ValueError, TypeError) as exc:
            raise ValueError(f"{key}: {exc}") from exc
        counts[rec["repo"]] += 1
        records.append(rec)
        pins[key] = digest
    sources = [s for s in (CAT / "SOURCES.txt").read_text(encoding="utf8").splitlines()
               if s.strip() and not s.startswith("#")]
    return {"ontology":model, "records":records, "catalog":counts, "sources":sources}, pins


def statistics(payload):
    rows = payload["records"]
    detailed = sum(r["state"] == "ready" for r in rows)
    basic = sum(r["state"] == "basic" for r in rows)
    return {
        "cases": len(rows),
        "graphs": detailed + basic,
        "detailed": detailed,
        "basic": basic,
        "partial": sum(r["state"] == "partial" for r in rows),
        "stale": sum(r["stale"] for r in rows),
        "nodes": sum(len(g["nodes"]) for g in rows),
        "edges": sum(len(g["edges"]) for g in rows),
        "evidence": sum(len(e["refs"]) for g in rows for e in g["edges"]),
        "catalog": payload["catalog"],
    }


def render(payload, *, site=False):
    def read(name):
        return (HERE / "src" / name).read_text(encoding="utf8")
    data = {**payload, "site": True} if site else payload
    return (read("page.html").replace("/* STYLE */", read("style.css"))
            .replace("/* APP */", read("app.js"))
            .replace("/* GRAPH_DATA */", packed(data).replace("<", "\\u003c").replace("&", "\\u0026")))


def build_private_site(out, docs, entries, base, releases):
    """Project the locked rows and bind reviewed graphs only to their owning source."""
    from fault_rag.store import home, load_json, write_bytes
    public, model = approved(), ontology()
    records, counts = [], {}
    for doc, e in zip(docs, entries, strict=True):
        if e.get("kind") != "故障" or e.get("status") != "active" or e["neg"]:
            continue
        repo, eid = e["repo"], e["id"]
        raw = (home() / "store" / e["file"]).read_bytes()
        y = yaml.load(raw, Loader=LOADER)
        require(y["id"] == eid, "profile source mismatch")
        if repo in releases:
            path = releases[repo][0] / "graphs" / (eid + ".json")
            graph = load_json(path) if path.exists() else None
            if graph:
                require(graph["id"] == graph["graph"]["id"] == eid, "graph identity mismatch")
        else:
            graph = public.get(eid)
        rec = record(y, sha(raw), graph, model, (repo, e["file"]))
        key = f"{repo}/{eid}"
        rec.update(id=key, local_id=eid)
        for node in rec["nodes"]:
            node["id"] = repo + "/" + node["id"]
        for field in ("cause", "effects"):
            if not isinstance(rec[field], list):
                rec[field] = []
        doc.update(lifecycle=True, lifecycle_state=rec["state"], lifecycle_key=key)
        records.append(rec)
        counts[repo] = counts.get(repo, 0) + 1
    sources = [s for s in (base / "SOURCES.txt").read_text(encoding="utf8").splitlines()
               if s.strip() and not s.startswith("#")]
    sources.extend(f"{r} {p.name}" for r, (p, _) in sorted(releases.items()))
    payload = {"ontology": model, "records": records, "catalog": counts, "sources": sources}
    write_bytes(Path(out) / "lifecycle.html", render(payload, site=True).encode("utf-8"))
    return statistics(payload)


def build_site(out, docs):
    payload, _ = assemble()
    states = {(r["repo"], r["id"]): r["state"] for r in payload["records"]}
    expected = set(states)
    matched = set()
    for doc in docs:
        pair = doc["repo"], doc["id"]
        if pair in expected and not doc["neg"]:
            require(pair not in matched, f"duplicate site ID {pair}")
            doc["lifecycle"] = True
            doc["lifecycle_state"] = states[pair]
            matched.add(pair)
    require(matched == expected, f"catalog missing from Web index: {sorted(expected-matched)[:5]}")
    atomic_write(Path(out) / "lifecycle.html", render(payload, site=True))
    return statistics(payload)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="reproduce HTML byte for byte")
    mode.add_argument("--status", action="store_true", help="audit graphs and report coverage")
    mode.add_argument("--accept", nargs="+", metavar="ID", help="promote reviewed candidates")
    mode.add_argument("--prepare", nargs="+", metavar="ID", help="emit one agent request per line")
    parser.add_argument("--require-complete", action="store_true", help="fail on an incomplete case without a detailed graph")
    parser.add_argument("--require-detailed", action="store_true", help="require reviewed relations for every case")
    parser.add_argument("--out", type=Path, default=INDEX)
    args = parser.parse_args()
    if args.prepare:
        for key in args.prepare:
            print(packed(prompt_item(key)))
        return
    if args.accept:
        print(packed({"accepted": accept(args.accept)}))
        return
    payload, _ = assemble()
    stats = statistics(payload)
    if not args.status:
        html = render(payload)
        stats["bytes"] = len(html.encode())
        if args.check:
            require(args.out.read_bytes() == html.encode(), "HTML differs from source. Rebuild.")
        else:
            require(args.out.resolve().is_relative_to(HERE) and args.out.suffix == ".html",
                    "--out must be an HTML file within docs/lifecycle-graph")
            atomic_write(args.out, html)
    print(packed(stats))
    if args.require_complete:
        require(stats["cases"] == stats["graphs"], "some active faults have incomplete source fields")
    if args.require_detailed:
        require(stats["cases"] == stats["detailed"], "some active faults still need extraction or review")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError) as exc:
        sys.exit(str(exc))
