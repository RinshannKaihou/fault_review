"""Parse the vendored catalog snapshots (+ negative docs) into entries.jsonl.

Since the 2026-10-13 cut-over the fault entries come from the upstream structured catalogs
(catalogs/<repo>/entries/*.yaml, synced by scripts/sync_catalogs.sh): one YAML per fault with a
semantic-free id (INF-0044 / TRN-0001). The old Markdown ids that the YAML still records in
legacy_ids were retired from this tool on 2026-10-26: they are no input, output, filter, or
retrieval text. They are read once, in build_links, to resolve the old-id mentions in text
written before the cut-over. Negative docs are unchanged: training rejected.md / blindspots.md
and appendix C/D of the frozen inference Markdown master.

The Markdown entry parser below (parse_master) is kept for the frozen masters and for tools that
still read Markdown (e.g. normalize/convert.py); parse_all no longer uses it for fault entries.


Reads the snapshots under ``catalogs/`` in this repo:
  - catalogs/inference/FAULT_MASTER_REFERENCE.zh.md  (inference master)
  - catalogs/training/FAULT_MASTER_REFERENCE.zh.md   (training master)
  - catalogs/training/rejected.md
  - catalogs/training/blindspots.md

The snapshots are read-only vendored copies; the live sources of truth are
the two catalog repos (/workspace/inference_error_review,
/workspace/training_error_review). `scripts/sync_catalogs.sh` refreshes the
snapshots and rebuilds the index.

Entry header grammar (validated against the catalogs' own stated counts):
  inference:  ### 1.1 `snake_name`        ### K1.1 `snake_name`
  training:   ### HW.01 `snake_name`

Anything under a `###` header that does not match the entry grammar
(appendix subsections, KV § intros) is treated as section prose, and only
appendix C/D subsections are indexed, as negative/blindspot chunks.
"""

import hashlib
import json
import os
import re
import sys
from pathlib import Path

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
CATALOGS = os.path.join(ROOT, "catalogs")
LOCAL_CATALOGS = os.path.join(ROOT, "local_catalogs")
BUILTIN_REPOS = frozenset({"inference", "training"})

INFERENCE_MASTER = os.path.join(CATALOGS, "inference", "FAULT_MASTER_REFERENCE.zh.md")
INFERENCE_REJECTED = os.path.join(CATALOGS, "inference", "rejected.md")
INFERENCE_BLINDSPOTS = os.path.join(CATALOGS, "inference", "blindspots.md")
INFERENCE_PATTERNS = os.path.join(CATALOGS, "inference", "patterns")
TRAINING_MASTER = os.path.join(CATALOGS, "training", "FAULT_MASTER_REFERENCE.zh.md")
TRAINING_REJECTED = os.path.join(CATALOGS, "training", "rejected.md")
TRAINING_BLINDSPOTS = os.path.join(CATALOGS, "training", "blindspots.md")
TRAINING_PATTERNS = os.path.join(CATALOGS, "training", "patterns")
INFERENCE_ENTRIES = os.path.join(CATALOGS, "inference", "entries")
TRAINING_ENTRIES = os.path.join(CATALOGS, "training", "entries")
NARRATIVE_KEYS = ("mechanism", "behavior", "source", "trigger_surface", "signature", "repro", "discovery", "locus", "priority")
SKIP_STATUSES = ("merged", "retired")

# Entry headers: `### 1.1 `name``  /  `### K1.1 `name``  /  `### HW.01 `name``
# Tolerates trailing notes（（arxiv）/ ⚑§9）, uppercase in names, and dual-name
# headers like `### 11.5 `name_a` / `name_b`` (second name kept as alias).
ENTRY_RE = re.compile(
    r"^### ([A-Z][A-Z0-9-]*\.\d+|\d+\.\d+) `([A-Za-z0-9_]+)`(?:\s*/\s*`([A-Za-z0-9_]+)`)?"
)
# `## 第 1 类 · 硬件 / 静默数据损坏（SDC）`  /  `## KV §1 value-corruption（值损坏）`  /  `## HW`
SECTION_RE = re.compile(r"^## (.+?)\s*$")
# - **机制**：...   (fullwidth colon; tolerate ascii colon)
FIELD_RE = re.compile(r"^- \*\*(.+?)\*\*[：:]\s*(.*)$")

# Field name normalization across the two schemas
FIELD_MAP = {
    "机制": "mechanism",
    "来源": "source",
    "行为效应": "behavior",
    "触发面": "trigger_surface",
    "隐藏态签名": "signature",
    "复现方式": "repro",
    "发现来源": "discovery",
    "观测信号": "observed_signal",
    "Locus": "locus",
    "优先级": "priority",
}

CONFIDENCES = ("verified", "documented", "speculative")
POINTER_MARKERS = ("不是新故障", "cited for completeness; not a new entry")


def _category_from_id(entry_id, repo):
    """Derive the stable category from the entry ID grammar.

    Section headings are retained as provenance, but cannot define categories:
    inference masters contain nested ``## §...`` headings inside a numbered
    category, and treating those as category boundaries loses ``catN``.
    """
    if repo == "inference":
        m = re.fullmatch(r"(\d+)\.\d+", entry_id)
        if m:
            return f"cat{m.group(1)}"
        m = re.fullmatch(r"K(\d+)\.\d+", entry_id)
        if m:
            return f"KV{m.group(1)}"
    elif repo == "training":
        m = re.fullmatch(r"([A-Z][A-Z0-9-]*)\.\d+", entry_id)
        if m:
            return m.group(1)
    raise ValueError(f"unsupported entry id: repo={repo!r} id={entry_id!r}")


def _parse_meta(meta_line, repo):
    """Parse the backtick metadata line following an entry header.

    training:  stage: `pretrain/shared` · Cov: `NEW` · 置信度 `documented`
    inference: `infra_off` · Cov: `var:1.212` · 触发 `yes` · 置信度 `verified`
    """
    meta = {"stage": None, "axis": None, "coverage": None, "pattern": None, "trigger": None, "confidence": None}
    tokens = re.findall(r"`([^`]+)`", meta_line)
    if repo == "training":
        m = re.search(r"stage\s*[：:]\s*`([^`]+)`", meta_line)
        if m:
            meta["stage"] = m.group(1)
    else:
        # first backtick token is the detector-axis label (may carry a ⚠ note outside)
        m = re.match(r"^\s*`([^`]+)`", meta_line)
        if m:
            meta["axis"] = m.group(1)
    m = re.search(r"Cov\s*[：:]\s*`([^`]+)`", meta_line)
    if m:
        meta["coverage"] = m.group(1)
    m = re.search(r"触发\s*`([^`]+)`", meta_line)
    if m:
        meta["trigger"] = m.group(1)
    for c in CONFIDENCES:
        if f"`{c}`" in meta_line:
            meta["confidence"] = c
            break
    if not tokens and meta_line.strip():
        meta["unparsed"] = meta_line.strip()
    return meta


def _classify_catalog_entry(e):
    """Classify a catalog header without conflating pointers and negatives."""
    raw_lower = e.get("raw", "").lower()
    is_explicit_pointer = (
        (e.get("coverage") or "").lower() == "existing"
        and (e.get("trigger") or "").lower() == "n/a"
        and not e.get("confidence")
        and any(marker in raw_lower for marker in POINTER_MARKERS)
    )
    return "pointer" if is_explicit_pointer else "fault"


def parse_master(path, repo):
    """Yield entry dicts from one master catalog file."""
    with open(path, encoding="utf-8") as f:
        lines = f.readlines()

    entries = []
    section = ""
    section_line = 0
    cur = None          # current entry dict being accumulated
    cur_field = None    # current normalized field name for continuation lines
    fence = None

    def flush():
        nonlocal cur, cur_field
        if cur is not None:
            cur["raw"] = "".join(cur["_raw_lines"]).rstrip("\n")
            del cur["_raw_lines"]
            cur["entry_type"] = _classify_catalog_entry(cur)
            entries.append(cur)
            cur = None
            cur_field = None

    def chapter_boundary(i):
        # i is the index immediately after '---'; only a confirmed chapter flushes.
        if i >= len(lines) or lines[i].strip():
            return False
        j = i + 1
        while j < len(lines) and not lines[j].strip():
            j += 1
        heading = re.fullmatch(r"# ([A-Z][A-Z0-9-]*)(?: · .+)?\s*", lines[j]) if j < len(lines) else None
        if not heading:
            return False
        chapter = heading.group(1)
        j += 1
        while j < len(lines) and not lines[j].strip():
            j += 1
        if j == len(lines) or lines[j].strip() != f"## {chapter}":
            return False
        j += 1
        while j < len(lines) and not lines[j].strip():
            j += 1
        entry = ENTRY_RE.match(lines[j]) if j < len(lines) else None
        return bool(entry and entry.group(1).startswith(f"{chapter}."))

    for i, line in enumerate(lines, start=1):
        fence_match = re.match(r"^ {0,3}(`{3,}|~{3,})(.*)$", line)
        if fence_match:
            marker, rest = fence_match.groups()
            if fence is None:
                fence = marker
            elif marker[0] == fence[0] and len(marker) >= len(fence) and not rest.strip():
                fence = None
        if (
            repo == "training" and cur is not None and fence is None
            and line.startswith("---") and line.strip() == "---"
            and chapter_boundary(i)
        ):
            flush()
            continue
        sec = SECTION_RE.match(line)
        ent = ENTRY_RE.match(line)

        if sec and not ent:
            flush()
            section = sec.group(1)
            section_line = i
            continue

        if ent:
            flush()
            cur = {
                "id": ent.group(1),
                "name": ent.group(2),
                "aliases": [ent.group(3)] if ent.group(3) else [],
                "repo": repo,
                "category": _category_from_id(ent.group(1), repo),
                "section": section,
                "section_line": section_line,
                "file": path,
                "line": i,
                "neg": False,
                "fields": {},
                "_raw_lines": [line],
            }
            cur_field = None
            continue

        if cur is not None:
            cur["_raw_lines"].append(line)
            fm = FIELD_RE.match(line)
            if fm:
                zh, val = fm.group(1).strip(), fm.group(2).strip()
                key = FIELD_MAP.get(zh, zh)
                cur["fields"][key] = val
                cur_field = key
            elif line.strip().startswith("- **") and cur_field:
                # a new bold field we did not map; FIELD_RE should have caught it
                pass
            elif cur_field and line.strip() and not line.startswith("###"):
                # continuation of a multi-line field value
                cur["fields"][cur_field] += "\n" + line.rstrip("\n")
            # metadata line: the first non-empty line after the header that is
            # not a field and carries backticks / stage:
            if (
                "stage:" in line or "置信度" in line or "· Cov" in line
            ) and "stage" not in cur:
                cur.update(_parse_meta(line, repo))
    flush()

    # entries missing the metadata line still need the keys
    for e in entries:
        for k in ("stage", "axis", "coverage", "pattern", "trigger", "confidence"):
            e.setdefault(k, None)
        e["line_end"] = e["line"] + e["raw"].count("\n")
    return entries


def parse_negative_doc(path, repo, kind):
    """Chunk a negative-result doc on its `##`/`###` subsections.

    kind: 'rejected' | 'blindspot' | 'appendix'
    Returns one chunk per subsection; a doc with no subsections becomes one chunk.
    """
    with open(path, encoding="utf-8") as f:
        lines = f.readlines()

    base = os.path.basename(path).replace(".md", "").upper().replace("_", "-")
    if repo == "inference":
        id_prefix = f"NEG-INF-{base}"
    elif repo == "training":
        id_prefix = f"NEG-{base}"
    else:
        repo_tag = re.sub(r"[^A-Za-z0-9]+", "-", repo).strip("-").upper() or "EXTRA"
        id_prefix = f"NEG-{repo_tag}-{base}"
    chunks = []
    cur_title, cur_start, cur_lines = None, 1, []

    def flush(end_line):
        nonlocal cur_title, cur_lines
        text = "".join(cur_lines).strip()
        if cur_title is not None and text:
            chunks.append({
                "id": f"{id_prefix}-{len(chunks) + 1}",
                "name": f"{kind}:{cur_title.strip()}"[:120],
                "repo": repo,
                "category": f"neg_{kind}",
                "section": cur_title.strip(),
                "section_line": cur_start,
                "file": path,
                "line": cur_start,
                "line_end": end_line,
                "neg": True,
                "entry_type": "negative",
                "stage": None, "coverage": None, "pattern": None, "confidence": None,
                "fields": {"content": text},
                "raw": text,
            })
        cur_lines = []

    for i, line in enumerate(lines, start=1):
        if re.match(r"^#{2,3} ", line):
            flush(i - 1)
            cur_title = line.lstrip("#").strip()
            cur_start = i
            cur_lines = [line]
        elif cur_title is None:
            # doc head (title + intro) — start an implicit first chunk
            cur_title = f"{base} head"
            cur_start = 1
            cur_lines = [line]
        else:
            cur_lines.append(line)
    flush(len(lines))
    return chunks


def parse_appendix(path, repo, letters=("C", "D")):
    """Chunk inference-master appendix C/D subsections as negative/blindspot docs."""
    with open(path, encoding="utf-8") as f:
        lines = f.readlines()

    chunks = []
    in_appendix = False
    cur_title, cur_start, cur_lines = None, 0, []

    def flush(end_line):
        nonlocal cur_lines
        text = "".join(cur_lines).strip()
        if cur_title is not None and text:
            m = re.match(r"([CD])\.(\d+)", cur_title)
            cid = f"NEG-INF-{m.group(1)}{m.group(2)}" if m else f"NEG-INF-X{len(chunks)}"
            chunks.append({
                "id": cid,
                "name": f"appendix:{cur_title.strip()}"[:120],
                "repo": repo,
                "category": "neg_appendix",
                "section": cur_title.strip(),
                "section_line": cur_start,
                "file": path,
                "line": cur_start,
                "line_end": end_line,
                "neg": True,
                "entry_type": "negative",
                "stage": None, "coverage": None, "pattern": None, "confidence": None,
                "fields": {"content": text},
                "raw": text,
            })
        cur_lines = []

    for i, line in enumerate(lines, start=1):
        if line.startswith("# 附录"):
            in_appendix = True
        if not in_appendix:
            continue
        sec = re.match(r"^### ([CD])\.\d+ ", line)
        if sec:
            flush(i - 1)
            cur_title = line.lstrip("#").strip()
            cur_start = i
            cur_lines = [line]
        elif cur_title is not None:
            if line.startswith("### ") or line.startswith("## "):
                flush(i - 1)
                cur_title = None
            else:
                cur_lines.append(line)
    if cur_title is not None:
        flush(len(lines))
    return chunks


def _join(values, sep="；"):
    return sep.join(str(v) for v in values if v not in (None, "", "N/A")) if isinstance(values, list) else (values or "")


def load_pattern_meta(path):
    """Read optional catalog/patterns/PAT-*.yaml metadata ({id: {title, shared_mechanism}})."""
    import yaml

    if not path or not os.path.isdir(path):
        return {}
    out = {}
    for name in sorted(os.listdir(path)):
        if not name.endswith(".yaml"):
            continue
        with open(os.path.join(path, name), encoding="utf-8") as fh:
            d = yaml.safe_load(fh) or {}
        if d.get("id") and d.get("status") not in SKIP_STATUSES:
            out[d["id"]] = {
                "title": d.get("title") if d.get("title") not in (None, "", "待定") else None,
                "shared_mechanism": d.get("shared_mechanism") if d.get("shared_mechanism") not in (None, "", "待定") else None,
            }
    return out


def _has_catalog_content(path):
    return (
        os.path.isdir(os.path.join(path, "entries"))
        or os.path.exists(os.path.join(path, "rejected.md"))
        or os.path.exists(os.path.join(path, "blindspots.md"))
    )


def inventory_mounts():
    """List every legacy candidate for adoption, including conflicts and missing mounts."""
    found = []
    raw_env = os.environ.get("FAULT_RAG_EXTRA_CATALOGS", "").strip()
    if raw_env:
        for spec in raw_env.split(os.pathsep):
            spec = spec.strip()
            if not spec:
                continue
            if "=" in spec:
                repo, raw_path = spec.split("=", 1)
                repo = repo.strip()
                raw_path = raw_path.strip()
            else:
                raw_path = spec
                repo = os.path.basename(os.path.normpath(os.path.expanduser(raw_path)))
            if not repo or not raw_path:
                continue
            path = os.path.expanduser(raw_path)
            if not os.path.isabs(path):
                path = os.path.join(ROOT, path)
            path = os.path.normpath(path)
            found.append((repo, path))

    if os.path.isdir(LOCAL_CATALOGS):
        for name in sorted(os.listdir(LOCAL_CATALOGS)):
            if name.startswith((".", "_")):
                continue
            cand = os.path.join(LOCAL_CATALOGS, name)
            if os.path.isdir(cand) and _has_catalog_content(cand):
                found.append((name, cand))

    return [{"repo": repo, "path": path, "missing": not _has_catalog_content(path),
             "conflict": repo in BUILTIN_REPOS or sum(r == repo for r, _ in found) > 1}
            for repo, path in found]


def discover_extra_catalogs():
    """Compatibility reader for explicit migration checks. Never used by a public build."""
    if os.environ.get("FAULT_RAG_NO_EXTRA", "").lower() in ("1", "true", "yes"):
        return []
    found = []
    for item in inventory_mounts():
        repo, path = item["repo"], item["path"]
        if repo in BUILTIN_REPOS:
            raise ValueError(f"extra catalog repo {repo!r} conflicts with builtin catalog")
        if item["conflict"]:
            raise ValueError(f"conflicting legacy mounts for {repo}")
        if item["missing"]:
            print(f"fault-rag: extra catalog does not exist: {repo}={path}", file=sys.stderr)
        else:
            found.append((repo, path))
    return found


def _yaml(text):
    import yaml
    return yaml.load(text, Loader=getattr(yaml, "CSafeLoader", yaml.SafeLoader))


def _inactive(repo, y):
    return {"repo": repo, **{k: y.get(k) for k in
            ("id", "status", "merged_into", "title", "remarks")}}


def load_inactive_entries(include_extra=False):
    """Legacy public diagnostics. Profiles keep their own immutable inactive records."""
    dirs = [(repo, os.path.join(CATALOGS, repo)) for repo in sorted(BUILTIN_REPOS)]
    if include_extra:
        dirs.extend(discover_extra_catalogs())
    out = {}
    for repo, root in dirs:
        for path in sorted((Path(root) / "entries").glob("*.yaml")):
            y = _yaml(path.read_bytes())
            if y.get("status") in SKIP_STATUSES:
                if y["id"] in out:
                    raise ValueError("ambiguous inactive ID in legacy imports")
                out[y["id"]] = _inactive(repo, y)
    return out


def parse_yaml_entries(path, repo, patterns=None, inactive=None):
    """One entry per catalog/entries/<ID>.yaml, in the schema the index and search already use."""
    import yaml

    patterns = patterns or {}
    entries = []
    for name in sorted(os.listdir(path)):
        if not name.endswith(".yaml"):
            continue
        fp = os.path.join(path, name)
        with open(fp, encoding="utf-8") as fh:
            text = fh.read()
        y = _yaml(text)
        if y.get("status") in SKIP_STATUSES:
            if inactive is not None:
                inactive.append(_inactive(repo, y))
            continue
        cause, effect = y.get("cause") or {}, y.get("effect") or {}
        objs = cause.get("objects") if isinstance(cause.get("objects"), list) else []
        labels, orig = y.get("labels") or {}, y.get("original") or {}
        fields = {k: str(orig[k]) for k in NARRATIVE_KEYS if orig.get(k)}
        if orig.get("notes"):
            fields["notes"] = _join(orig["notes"], "\n")
        if orig.get("meta"):
            fields["meta"] = orig["meta"]
        fields.update({
            "title": y.get("title", ""),
            "cause_behavior": cause.get("behavior", ""),
            "effect_detail": effect.get("detail", ""),
            "component": _join([o.get("component") for o in objs]),
            "subsystem": _join([o.get("subsystem") for o in objs]),
            "stack": _join([o.get("stack") for o in objs]),
            "effect_objects": _join(effect.get("objects"), "、"),
            "visibility": effect.get("visibility", ""),
            "mitigation_detect": (y.get("mitigation") or {}).get("detect", ""),
            "mitigation_fix": (y.get("mitigation") or {}).get("fix", ""),
        })
        stage = labels.get("stage")
        pat_id = y.get("pattern")
        pat_info = patterns.get(pat_id) or {}
        entries.append({
            "id": y["id"],
            "name": y["slug"],
            "title": y.get("title", ""),
            "aliases": list(y.get("aliases") or []),
            # build_links only; parse_all drops it before anything is indexed or shown
            "_legacy_ids": [str(x) for x in y.get("legacy_ids") or []],
            "repo": repo,
            "category": (objs[0].get("subsystem") if objs else None) or "待定",
            "file": fp,
            "line": 1,
            "line_end": text.count("\n") + 1,
            "neg": False,
            "entry_type": "pointer" if y.get("kind") == "指针" else "fault",
            "kind": y.get("kind"),
            "status": y.get("status"),
            "stage": "/".join(stage) if isinstance(stage, list) else None,
            "coverage": labels.get("coverage"),
            # 模式层（PAT-xxxx）只做投影与过滤，不进嵌入文本也不进 BM25：结构化字段加进
            # 检索文本会让近似主题条目反超（独立集 Recall@5 0.952 -> 0.937 的旧教训）。
            "pattern": pat_id,
            "pattern_title": pat_info.get("title"),
            "confidence": None if labels.get("confidence") in (None, "N/A", "待定") else labels.get("confidence"),
            "relations": list(y.get("relations") or []),
            "fields": fields,
            "raw": text,
        })
    return entries


def target_key(repo, target):
    """Bare references stay local, except for the two historical public namespaces."""
    if isinstance(target, dict):
        return target["repo"], target["id"]
    if "/" in target:
        r, eid = target.split("/", 1)
        return r, eid
    if target.startswith(("INF-", "NEG-INF-")):
        return "inference", target
    if target.startswith(("TRN-", "NEG-REJECTED-", "NEG-BLINDSPOTS-")):
        return "training", target
    return repo, target


def build_links(entries):
    """Wire cross-references between entries.

    Sources: explicit `relations` (var / cross, by current id — wired symmetrically so pattern
    parents also reach their var children) and exact mentions of current ids in the narrative text.
    Text written before the 2026-10-13 cut-over (migrated entries, negative docs) cites entries by
    old Markdown id (「与 6.192（…）」); those mentions are resolved within the same repo and guarded
    against decimal/version false positives (e.g. 1.4%, x=-4.5, Nemotron-3.5).
    """
    by_id, by_legacy_repo, by_key = {}, {}, {}
    for e in entries:
        key = e["repo"], e["id"]
        if key in by_key:
            raise ValueError(f"duplicate entry: {key}")
        by_key[key] = e
        by_id.setdefault(e["id"], []).append(e)
        for old in e.get("_legacy_ids", []):
            by_legacy_repo.setdefault(e["repo"], {}).setdefault(old, []).append(e)

    def id_pattern(ids, legacy=False):
        # long ids first so `RL-RO.01` wins over a bare `1.1` style prefix clash
        ids = sorted(ids, key=len, reverse=True)
        if not ids:
            return None
        body = "|".join(re.escape(i) for i in ids)
        if legacy:
            # Exclude version strings (`Nemotron-3.5`, `v1.4`), negatives/assignments (`-4.5`, `=1.2`),
            # and percentages/units (`1.4%`, `3.2s`) while keeping prose citations (`与 6.192（`).
            return re.compile(r"(?<![A-Za-z0-9_.\-=~<>])(" + body + r")(?![\w.%])")
        return re.compile(r"(?<![\w.])(" + body + r")(?![\w.])")

    current_pat = id_pattern(by_id, legacy=False)
    legacy_pats = {repo: id_pattern(tbl, legacy=True) for repo, tbl in by_legacy_repo.items()}
    prio = {"var": 3, "cross": 2, "mentions": 1}
    link_maps = {id(e): {} for e in entries}

    def add_edge(src, kind, dst):
        if src is dst:
            return
        key = (dst["repo"], dst["id"])
        m = link_maps[id(src)]
        if prio[kind] > prio.get(m.get(key), 0):
            m[key] = kind

    for e in entries:
        for rel in e.get("relations", []):
            kind = "var" if rel.get("kind") == "var" else "cross"
            target = rel.get("target")
            t = by_key.get(target_key(e["repo"], target)) if target else None
            if t is not None:
                add_edge(e, kind, t)
                add_edge(t, kind, e)
        text = e["raw"] if e["neg"] else "\n".join(str(v) for v in e["fields"].values())
        scans = [(current_pat, by_id)]
        if e["neg"] or e.get("_legacy_ids"):
            lpat = legacy_pats.get(e["repo"])
            ltbl = by_legacy_repo.get(e["repo"], {})
            if lpat:
                scans.append((lpat, ltbl))
        for pat, table in scans:
            for m in pat.finditer(text) if pat else ():
                hit = m.group(1)
                if pat is not current_pat and re.fullmatch(r"\d+\.\d+", hit):
                    # Guard against hyphenated model versions like `Qwen-2.5` or `GLM-4.5`
                    start = m.start(1)
                    if start >= 2 and text[start - 1] == "-" and text[start - 2].isalnum():
                        continue
                if pat is current_pat:
                    key = target_key(e["repo"], hit)
                    if e["repo"] not in BUILTIN_REPOS:
                        qualifier = re.search(r"(?<![\w.:/\\-])([a-z][a-z0-9_-]{0,62})/$",
                                              text[:m.start(1)])
                        if qualifier:
                            key = (qualifier.group(1), hit)
                        elif text[m.start(1)-1:m.start(1)] == "/" and key[0] == e["repo"]:
                            # Paths can cite public IDs, but a path segment is not a private owner.
                            continue
                    t = by_key.get(key)
                    if t is not None:
                        add_edge(e, "mentions", t)
                else:
                    for t in table.get(hit, []):
                        add_edge(e, "mentions", t)

    for e in entries:
        links = link_maps[id(e)]
        e["links"] = sorted(
            ({"kind": k, "repo": r, "id": i} for (r, i), k in links.items()),
            key=lambda d: (d["kind"], d["repo"], d["id"]),
        )
    return entries


def content_hash(e):
    h = hashlib.sha1()
    h.update(e["raw"].encode("utf-8"))
    return h.hexdigest()[:16]


def embedding_hash(text):
    """Fingerprint exactly the derived text consumed by the embedder."""
    h = hashlib.sha1()
    h.update(text.encode("utf-8"))
    return h.hexdigest()[:16]


def embed_text(e):
    """Composed text fed to the embedding model.

    Narrative only, as before the YAML switch: the structured title/cause/effect
    fields are summaries of this same narrative, and prepending them pulled the
    vectors toward mechanism wording and away from the symptom phrasing users
    query with (independent set Recall@10 0.984 -> 0.968). Only the title goes
    to BM25 (see index.bm25_text). The category token is the cause subsystem
    (算子/内核): until 2026-10-26 migrated entries carried their old Markdown
    category here instead (cat1 / KV9 / HW). Switching to the subsystem raised
    independent-set MRR@10 0.880 -> 0.911 and no gated case left the top 10;
    indy-065, already outside it (weak_gold), fell further (hybrid 33 -> 93).
    """
    f = e["fields"]
    if e["neg"]:
        parts = [e["name"], f.get("content", "")]
    else:
        parts = [
            e["name"].replace("_", " "),
            f"category {e['category']}",
            f.get("mechanism", ""),
            f.get("behavior", ""),
            f.get("signature", ""),
            f.get("trigger_surface", ""),
        ]
    return "\n".join(p for p in parts if p)[:4000]


def catalog_rows(root, repo, inactive=None):
    rows = []
    root = Path(root)
    if (root / "entries").is_dir():
        rows += parse_yaml_entries(str(root / "entries"), repo,
                                   load_pattern_meta(root / "patterns"), inactive)
    for file, kind in (("rejected.md", "rejected"), ("blindspots.md", "blindspot")):
        if (root / file).is_file():
            rows += parse_negative_doc(str(root / file), repo, kind)
    for path in sorted((root / "negatives").glob("*.md")):
        text = path.read_text(encoding="utf-8")
        title = text.strip().splitlines()[0].lstrip("# ").strip()
        rows.append({"repo": repo, "id": path.stem, "name": f"rejected:{title}"[:120],
                     "category": "neg_rejected", "neg": True, "entry_type": "negative",
                     "fields": {"content": text}, "raw": text, "file": str(path),
                     "line": 1, "line_end": len(text.splitlines()), "confidence": None,
                     "stage": None, "coverage": None, "pattern": None})
    return rows


def public_rows(root, inactive=None):
    """Preserve the historical public order, including the negative documents."""
    root = Path(root)
    inf, trn = root / "inference", root / "training"
    rows = parse_yaml_entries(str(inf / "entries"), "inference",
                              load_pattern_meta(inf / "patterns"), inactive)
    rows += parse_yaml_entries(str(trn / "entries"), "training",
                               load_pattern_meta(trn / "patterns"), inactive)
    for repo, directory in (("training", trn), ("inference", inf)):
        for file, kind in (("rejected.md", "rejected"), ("blindspots.md", "blindspot")):
            if repo == "training" or (directory / file).exists():
                rows += parse_negative_doc(str(directory / file), repo, kind)
    rows += parse_appendix(str(inf / "FAULT_MASTER_REFERENCE.zh.md"), "inference")
    return rows


def parse_all(include_extra=False):
    entries = public_rows(CATALOGS)
    if include_extra:
        for repo, cat_dir in sorted(discover_extra_catalogs()):
            entries += catalog_rows(cat_dir, repo)
    return finalize(entries)


def finalize(entries):
    entries = build_links(entries)
    for e in entries:
        e.pop("_legacy_ids", None)
        e["hash"] = content_hash(e)
        e["embed_text"] = embed_text(e)
        e["embed_hash"] = embedding_hash(e["embed_text"])
    return entries


if __name__ == "__main__":
    import sys

    es = parse_all()
    by_repo = {}
    for e in es:
        by_repo.setdefault(e["repo"], []).append(e)
    for repo, lst in sorted(by_repo.items()):
        neg = sum(1 for e in lst if e["neg"])
        print(f"{repo}: {len(lst)} entries ({neg} negative-doc chunks)")
    n_links = sum(len(e["links"]) for e in es)
    print(f"total: {len(es)} entries, {n_links} cross-reference links")
    if "--json" in sys.argv:
        json.dump(es, sys.stdout, ensure_ascii=False, indent=1)
