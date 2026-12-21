"""Source-owner workflows. Preparation never opens a search index or a profile."""
from __future__ import annotations

from pathlib import Path
import re
import shutil
import tempfile

from . import adapters, packs
from .store import (ENTRY_ID, NEG_ID, canonical, digest, exclusive, file_digest, files, home,
                    install_tree, load_lines, name, private_dir, read_yaml, require,
                    resolve_arg, tree_pin, write_json, write_lines, write_yaml)


def workspace(value):
    root = home() / "sources"
    if "/" not in str(value):
        return root / name(value, source=True)
    dest = resolve_arg(value).resolve()
    require(dest.parent == root and name(dest.name, source=True),
            "workspace must be a name or FAULT_RAG_HOME/sources/<name>")
    return dest


def _recipe(data):
    repo = name(data.get("source"), source=True)
    data.setdefault("owner", repo)
    name(data["owner"])
    data.setdefault("prefix", "CASE")
    require(isinstance(data["prefix"], str) and re.fullmatch(r"[A-Z][A-Z0-9]{0,15}", data["prefix"]) and
            data["prefix"] not in ("INF", "TRN", "NEG", "PAT"), "invalid or reserved ID prefix")
    require(isinstance(data.get("requires", []), list), "requires must be a list")
    return data


def _initialize(root, recipe):
    for subdir in ("snapshots", "drafts", "approved"):
        private_dir(root / subdir)
    write_yaml(root / "recipe.yaml", recipe)
    for ledger in ("registry", "decisions", "releases"):
        write_lines(root / f"{ledger}.jsonl", [])


def init(repo, adapter, prefix, owner):
    root = workspace(repo)
    recipe = _recipe({"source": repo, "owner": owner or repo, "adapter": adapter,
                      "prefix": prefix})
    if adapter != "documents":
        recipe.update(record_key="id", fields={"observation": "symptom"})
    private_dir(root.parent)
    with exclusive(root.parent / ".init.lock"):
        require(not root.exists(), f"workspace exists: {repo}")
        _initialize(root, recipe)
    return {"source": repo, "path": str(root), "recipe": str(root / "recipe.yaml")}


def _registered(root):
    rows = load_lines(root / "registry.jsonl")
    require(all(isinstance(r.get("id"), str) and
                (ENTRY_ID.fullmatch(r["id"]) or NEG_ID.fullmatch(r["id"])) for r in rows),
            "invalid registry ID")
    require(len({r["id"] for r in rows}) == len(rows), "duplicate registry ID")
    require(len({(r["key"], r["slot"]) for r in rows}) == len(rows), "duplicate issue slot")
    return rows


def _allocate(rows, prefix):
    taken = [int(r["id"].split("-")[1]) for r in rows
             if ENTRY_ID.fullmatch(r["id"]) and r["id"].startswith(prefix + "-")]
    return f"{prefix}-{max(taken, default=0) + 1:04d}"


def _copy(path, dest):
    private_dir(dest.parent)
    shutil.copyfile(path, dest)


def _decision(row, action, reason, approved=None):
    return {"id": row["id"], "revision": row["revision"], "action": action, "reason": reason,
            "approved_digest": file_digest(approved) if approved else None}


def adopt(repo, directory, owner=None):
    """Import one already curated catalog. Never rewrite the input or reassign IDs."""
    src = resolve_arg(directory)
    root = workspace(repo)
    require(not root.resolve().is_relative_to(src.resolve()), "cannot nest workspace inside input")
    private_dir(root.parent)
    with exclusive(root.parent / ".init.lock"), tempfile.TemporaryDirectory(dir=root.parent) as tmp:
        require(not root.exists(), f"workspace exists: {repo}")
        stage = Path(tmp) / "adoption"
        rows, decisions = [], []
        recipe = _recipe({"source": repo, "adapter": "adopt", "owner": owner or repo})
        _initialize(stage, recipe)
        for rel, path in files(src):
            if path.name.startswith("."):
                continue
            if rel.startswith("drafts/"):
                _copy(path, stage / rel)
                if path.suffix != ".yaml":
                    continue
            elif rel.startswith("negatives/") and packs.accepted_file(rel):
                dest = stage / "approved" / rel
                _copy(path, dest)
                pin = file_digest(dest)
                row = {"id": path.stem, "key": path.stem, "slot": "main", "revision": pin,
                       "spans": [{"artifact": rel, "locator": path.stem, "digest": pin}],
                       "blocked": []}
                rows.append(row)
                decisions.append(_decision(row, "negative", "existing reviewed negative", dest))
                continue
            elif packs.accepted_file(rel):
                if rel == "lineage.jsonl":
                    continue  # provenance is regenerated from this workspace's own approvals
                if not rel.startswith("entries/"):
                    _copy(path, stage / "approved" / rel)
                    continue
            else:
                require(not rel.startswith(("entries/", "negatives/", "patterns/", "graphs/")),
                        f"unexpected curated file {rel}")
                continue
            y = read_yaml(path)
            eid = y.get("id")
            require(isinstance(eid, str) and ENTRY_ID.fullmatch(eid), f"invalid {rel}")
            pending = rel.startswith("drafts/") or y.get("status") == "pending_audit"
            row = {"id": eid, "key": eid, "slot": "main", "revision": file_digest(path),
                   "spans": [{"artifact": rel, "locator": eid, "digest": file_digest(path)}],
                   "blocked": []}
            rows.append(row)
            if pending:
                if not rel.startswith("drafts/"):
                    _copy(path, stage / "drafts" / path.name)
                row["draft"] = rel.removeprefix("drafts/") if rel.startswith("drafts/") else path.name
            else:
                dest = stage / "approved" / rel
                _copy(path, dest)
                decisions.append(_decision(row, "adopt", "existing reviewed catalog", dest))
        write_lines(stage / "registry.jsonl", rows)
        write_lines(stage / "decisions.jsonl", decisions)
        summary = _check(stage, repo)
        stage.rename(root)
    return {"source": repo, "path": str(root), **summary}


def _freeze_snapshot(root, src):
    """A file argument includes that one file only, even in a shared export directory."""
    snapshots = root / "snapshots"
    if src.is_file():
        require(not src.is_symlink(), "linked snapshot file")
        with tempfile.TemporaryDirectory(dir=root) as tmp:
            _copy(src, Path(tmp) / src.name)
            return install_tree(Path(tmp), snapshots)
    return install_tree(src, snapshots, include=lambda r: not r.startswith("."))


def prepare(recipe_path, snapshot):
    recipe = _recipe(read_yaml(resolve_arg(recipe_path)))
    repo = recipe["source"]
    root = workspace(repo)
    src = resolve_arg(snapshot)
    require(not root.resolve().is_relative_to(src.resolve()), "cannot nest workspace inside snapshot")
    private_dir(root.parent)
    with exclusive(root.parent / ".init.lock"):
        if not root.exists():
            _initialize(root, recipe)
    with exclusive(root / ".author.lock"):
        current = _recipe(read_yaml(root / "recipe.yaml"))
        require(current["source"] == repo and current["adapter"] != "adopt",
                "use a separate source for raw input")
        require(current["prefix"] == recipe["prefix"], "cannot change an existing ID prefix")
        snap, frozen = _freeze_snapshot(root, src)
        records = sorted(adapters.extract(frozen, recipe), key=lambda r: r["key"])
        require(records, "empty export")
        rows = _registered(root)
        require(all(r["id"].startswith(recipe["prefix"] + "-") for r in rows),
                "cannot change an existing ID prefix")
        new, changed, blocked = [], [], []
        for record in records:
            key = record["key"]
            revision = digest(canonical({"record": record, "recipe": recipe}))
            slots = [r for r in rows if r["key"] == key]
            if not slots:
                row = {"id": _allocate(rows, recipe["prefix"]), "key": key, "slot": "main"}
                rows.append(row)
                slots = [row]
            for row in slots:
                if row.get("revision") == revision:
                    continue
                eid = row["id"]
                (changed if "revision" in row else new).append(eid)
                if record["blocked"]:
                    blocked.append(eid)
                # Keep earlier drafts, including any manual edits, on a new revision.
                draft = f"{eid}-{revision[7:23]}.yaml"
                if not (root / "drafts" / draft).exists():
                    write_yaml(root / "drafts" / draft, adapters.draft(record, eid))
                row.update(revision=revision, spans=record["spans"], snapshot=snap,
                           draft=draft, blocked=record["blocked"])
        write_yaml(root / "recipe.yaml", recipe)
        write_lines(root / "registry.jsonl", rows)
        present = {r["key"] for r in records}
        missing = [r["id"] for r in rows if r["key"] not in present]
    return {"source": repo, "snapshot": snap, "new": new, "changed": changed,
            "blocked": blocked, "absent_kept": missing, "drafts": str(root / "drafts")}


def _draft_path(root, row):
    fname = row.get("draft")
    require(isinstance(fname, str) and fname, f"{row['id']}: no draft")
    folder = root / "drafts"
    path = folder / fname
    require(not path.is_symlink() and path.resolve().is_relative_to(folder), "invalid draft path")
    return path


def review(source, eid, action, reason="", dest=None, slot=None, edited=None):
    root = workspace(source)
    require(root.is_dir(), "missing source workspace")
    with exclusive(root / ".author.lock"):
        rows = _registered(root)
        row = next((r for r in rows if r["id"] == eid), None)
        require(row, f"unknown source entry {eid}")
        approved = root / "approved"
        path = approved / "entries" / (eid + ".yaml")
        negative = approved / "negatives" / (eid + ".md")
        events = load_lines(root / "decisions.jsonl")
        if action == "split":
            require(not negative.exists(), "cannot split a negative")
            require(slot and all((row["key"], slot) != (r["key"], r["slot"]) for r in rows),
                    "provide a new --slot")
            prefix = eid.split("-")[0]
            new_id = _allocate(rows, prefix)
            y = read_yaml(_draft_path(root, row) if row.get("draft") else path)
            y.update(id=new_id, status="pending_audit")
            candidate = dict(row, id=new_id, slot=slot, draft=new_id + ".yaml")
            write_yaml(_draft_path(root, candidate), y)
            write_lines(root / "registry.jsonl", rows + [candidate])
            return {"id": new_id, "draft": str(_draft_path(root, candidate))}
        require(action in ("approve", "negative", "exclude", "retire", "merge"), "invalid action")
        require(not edited or action == "approve", "--file applies to approval only")
        if action != "approve":
            require(reason.strip(), "provide a review --reason")
        require(not negative.exists() or action == "negative", "ID already used as a negative")
        output = None
        if action in ("negative", "exclude"):
            require(not path.exists(), "retire the existing entry explicitly")
            if action == "negative":
                require(not row.get("blocked"), f"unresolved evidence: {row.get('blocked')}")
                y = read_yaml(_draft_path(root, row))
                from .store import write_bytes
                text = f"## {y['title']}\n\n{y['original'].get('behavior', '')}\n\n{reason}\n"
                write_bytes(negative, text.encode())
                output = negative
        else:
            if action == "approve":
                require(not row.get("blocked"), f"unresolved evidence: {row.get('blocked')}")
                y = read_yaml(resolve_arg(edited) if edited else _draft_path(root, row))
                y.update(status="active")
                y.pop("merged_into", None)
            else:
                y = read_yaml(path if path.exists() else _draft_path(root, row))
                y.update(status="merged" if action == "merge" else "retired", remarks=reason)
                if action == "merge":
                    require(dest != eid and any(r["id"] == dest for r in rows), "invalid --into ID")
                    y["merged_into"] = dest
                else:
                    y.pop("merged_into", None)
            packs.validate_entry(y, path.name, packs.validate.load_vocab())
            write_yaml(path, y)
            output = path
        event = _decision(row, action, reason, output)
        if not events or events[-1] != event:
            write_lines(root / "decisions.jsonl", events + [event])
        return {"id": eid, "action": action, "file": str(output) if output else None}


def _check(root, repo):
    approved = root / "approved"
    rows = _registered(root)
    latest = {e["id"]: e for e in load_lines(root / "decisions.jsonl")}
    pending, expected = [], set()
    for row in rows:
        eid = row["id"]
        event = latest.get(eid)
        if not event or event["revision"] != row["revision"]:
            pending.append(eid)
            require(not event or not event.get("approved_digest"),
                    f"{eid}: revised evidence needs review before replacement")
            continue
        if event["action"] == "exclude":
            continue
        rel = f"negatives/{eid}.md" if event["action"] == "negative" else f"entries/{eid}.yaml"
        require(file_digest(approved / rel) == event["approved_digest"],
                f"{eid}: unreviewed edits to approved file")
        expected.add(rel)
    actual = {rel for rel, _ in files(approved) if rel.startswith(("entries/", "negatives/"))}
    require(actual == expected, f"mismatch between approvals and files: {sorted(actual ^ expected)}")
    result = packs.validate_payload(approved, repo)
    return {**result, "pending": pending}


def status(source):
    """Expose pending revisions and their editable draft paths before the first release."""
    root = workspace(source)
    require(root.is_dir(), "missing source workspace")
    with exclusive(root / ".author.lock"):
        rows = _registered(root)
        latest = {e["id"]: e for e in load_lines(root / "decisions.jsonl")}
        queue = [{"id": row["id"], "key": row["key"], "slot": row["slot"],
                  "blocked": row.get("blocked", []), "draft": str(_draft_path(root, row))}
                 for row in rows if latest.get(row["id"], {}).get("revision") != row["revision"]]
        return {"source": root.name, "records": len(rows), "pending": queue}


def check(source, decisions=None):
    root = workspace(source)
    require(root.is_dir(), "missing source workspace")
    if decisions:
        require(resolve_arg(decisions).resolve() == root / "decisions.jsonl",
                "use the workspace's own decisions.jsonl")
    with exclusive(root / ".author.lock"):
        return _check(root, root.name)


def release(source):
    root = workspace(source)
    require(root.is_dir(), "missing source workspace")
    with exclusive(root / ".author.lock"), tempfile.TemporaryDirectory(dir=root) as tmp:
        recipe = _recipe(read_yaml(root / "recipe.yaml"))
        repo = recipe["source"]
        require(repo == root.name, "source name changed")
        before = tree_pin(root / "approved")
        summary = _check(root, repo)
        stage = Path(tmp)
        for rel, path in files(root / "approved"):
            require(packs.accepted_file(rel) and rel != "lineage.jsonl", f"unexpected approved file {rel}")
            _copy(path, stage / rel)
        require(tree_pin(stage) == before, "approved files changed during release")
        rows = _registered(root)
        decisions = load_lines(root / "decisions.jsonl")
        approved = {r["id"]: r for r in decisions}
        released = [r for r in rows if r["id"] not in summary["pending"] and
                    approved[r["id"]]["action"] != "exclude"]
        write_lines(stage / "lineage.jsonl",
                    [{k: row[k] for k in ("id", "key", "slot", "spans", "revision")}
                     for row in released])
        metadata = {"format": packs.FORMAT, "entry_schema": packs.SCHEMA, "repo": repo,
                    "owner": recipe["owner"], "visibility": "internal", "vocabulary": packs.vocab_pin(),
                    "requires": sorted(set(recipe.get("requires", []))),
                    "recipe": digest(canonical(recipe)),
                    "snapshot": digest(canonical([r.get("snapshot", r["revision"]) for r in released])),
                    "review": digest(canonical([before, released, [approved[r["id"]] for r in released]]))}
        write_json(stage / "catalog.json", metadata)
        _, pin = packs.import_pack(stage)
        ledger = root / "releases.jsonl"
        events = load_lines(ledger)
        if not any(r["pin"] == pin for r in events):
            write_lines(ledger, events + [{"pin": pin, "review": metadata["review"]}])
        return {"repo": repo, "pin": pin, "path": str(packs.pack_root(repo, pin)), **summary}
