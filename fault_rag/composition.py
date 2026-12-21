"""Construct one authorized corpus before computing links or retrieval statistics."""
from __future__ import annotations

from pathlib import Path

from . import packs, parse
from .store import BUILTINS, file_digest, home, load_lines, require


def _resolve(key, inactive):
    seen = set()
    while key in inactive and inactive[key].get("merged_into"):
        require(key not in seen, f"merge cycle at {key}")
        seen.add(key)
        key = parse.target_key(key[0], inactive[key]["merged_into"])
    return key


def project(base, releases):
    """Return stable rows and diagnostics. Only explicitly selected directories are read."""
    store = home() / "store"
    tombstones = []
    entries = parse.public_rows(base, tombstones)
    extra = []
    for repo, (path, _) in sorted(releases.items()):
        extra.extend(parse.catalog_rows(path, repo, tombstones))
    entries.extend(sorted(extra, key=lambda e: (e["repo"], e["id"])))
    by_key = {(e["repo"], e["id"]): e for e in entries}
    inactive = {(r["repo"], r["id"]): r for r in tombstones}
    require(len(inactive) == len(tombstones) and not (inactive.keys() & by_key.keys()),
            "duplicate inactive identity")
    require(len(by_key) == len(entries), "duplicate qualified entry")
    issues = []
    for row in extra:
        repo = row["repo"]
        required = releases[repo][1]["requires"]
        visible = []
        for rel in row.get("relations", []):
            if "target" not in rel:
                continue
            key = _resolve(packs.target(repo, rel["target"]), inactive)
            if key in by_key:
                visible.append({**rel, "target": {"repo": key[0], "id": key[1]}})
            else:
                require(key[0] not in (repo, *required),
                        f"{repo}/{row['id']}: unresolved required reference {key}")
                issues.append({"kind": "dormant", "repo": repo, "id": row["id"]})
        row["relations"] = visible

    # A separately reviewed assertion may add a reverse edge in this generation only.
    for repo, (path, manifest) in sorted(releases.items()):
        for number, edge in enumerate(load_lines(path / "relations.jsonl"), 1):
            src, dst = (packs.target(repo, edge[k]) for k in ("source", "target"))
            if src not in by_key or dst not in by_key:
                require(all(key in by_key or key[0] not in (repo, *manifest["requires"])
                            for key in (src, dst)), f"{repo} assertion {number}: missing required endpoint")
                issues.append({"kind": "dormant", "repo": repo, "line": number})
                continue
            for side, key in (("source", src), ("target", dst)):
                require(file_digest(Path(by_key[key]["file"])) == edge[side + "_digest"],
                        f"{repo} assertion {number} is stale. Review the changed evidence")
            by_key[src].setdefault("relations", []).append({
                "kind": edge["kind"], "target": edge["target"],
                "assertion": {"repo": repo, "line": number, "evidence": edge["evidence"]}})
    for e in entries:
        require(e["repo"] in BUILTINS or e["neg"] or e.get("status") == "active",
                "non-active entry reached projection")
        # Machine-dependent absolute paths are restored only when a local reader opens the index.
        e["file"] = Path(e["file"]).relative_to(store).as_posix()
    return parse.finalize(entries), sorted(tombstones, key=lambda r: (r["repo"], r["id"])), issues
