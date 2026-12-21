#!/usr/bin/env python3
"""Build the static (GitHub Pages) fault-rag site into web/dist.

Reads the vendored catalog snapshot through fault_rag.parse — read-only, the same entries
`fault-rag reindex` indexes — and writes:

  lifecycle.html                 full catalog explorer and source-bound case graphs
  data/meta.json                 snapshot, counts, filter vocabularies, semantic-tier config
  data/docs.json                 one slim row per entry: what results, filters, lookup, related need
  data/bm25.json                 bigram BM25 postings (tokenize() below; mirrored in src/search.js)
  data/entry/<repo>/<id>.json    full entry for the detail view, fetched on demand
  data/vectors.f32               multilingual-e5-small corpus vectors (embed_corpus.mjs), optional

and copies src/ plus the vendored transformers.js runtime (from web/node_modules).

Why bigram BM25 instead of the CLI's jieba tokenizer: it needs no segmenter in the browser and,
measured 2026-10-23 on the 2117+364 snapshot, scores held-out colloquial queries higher
(R@5 0.80 vs 0.68) at equal indy R@5 (0.905). See web/README.md.

Usage:
  python3 web/build_site.py                  # keyword tier + semantic vectors (needs node + model)
  python3 web/build_site.py --no-vectors     # keyword tier only
"""

import argparse
import datetime
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

from fault_rag import parse as parse_mod                     # noqa: E402
from fault_rag.index import BM25, bm25_text, expand_latin_tokens, mark_name_collisions   # noqa: E402
from fault_rag.search import _entry_type, _full, _summary    # noqa: E402
from topology import lifecycle        # noqa: E402

TOKENIZER = "bigram-v2"
_LATIN_RE = re.compile(r"[a-z0-9][a-z0-9_.\-/#]*")
_CJK_RUN_RE = re.compile(r"[一-鿿]+")

# web/node_modules files the browser's semantic tier loads (see src/app.js).
VENDOR = {
    "transformers.min.js": "@huggingface/transformers/dist/transformers.min.js",
    "ort-wasm-simd-threaded.mjs": "onnxruntime-web/dist/ort-wasm-simd-threaded.mjs",
    "ort-wasm-simd-threaded.wasm": "onnxruntime-web/dist/ort-wasm-simd-threaded.wasm",
}

# Explicitly enumerate copied assets so a local export in src/ cannot enter Pages.
ASSETS = (
    "app.js", "index.html", "lifecycle.css", "lifecycle.js", "model.json", "search.js",
    "semantic.js", "style.css", "fonts/OFL.txt", "fonts/barlow-semi-condensed-600.woff2",
    "licenses/Apache-2.0.txt", "licenses/README.txt", "licenses/huggingface-jinja-MIT.txt",
    "licenses/onnxruntime-MIT.txt", "licenses/onnxruntime-ThirdPartyNotices.txt",
)


def tokenize(text):
    """Compound-aware Latin/code tokens plus overlapping CJK bigrams (a lone CJK char stands for itself).
    Must stay byte-identical to tokenize() in src/search.js; web/eval/check_web.py checks it."""
    text = text.lower()
    toks = expand_latin_tokens(_LATIN_RE.findall(text))
    for run in _CJK_RUN_RE.findall(text):
        if len(run) == 1:
            toks.append(run)
        else:
            toks.extend(run[i:i + 2] for i in range(len(run) - 1))
    return toks


def rel(path):
    if not os.path.isabs(path):
        return path
    return os.path.relpath(path, ROOT).replace(os.sep, "/")


def entry_yaml(e):
    """The entry's own YAML (fault and pointer entries), minus the pipeline audit trail that the
    source file keeps and the old Markdown id / category / chapter retired 2026-10-26; None for
    negative chunks, which come from Markdown."""
    import yaml

    if not e["file"].endswith(".yaml"):
        return None
    y = yaml.load(e["raw"], Loader=getattr(yaml, "CSafeLoader", yaml.SafeLoader)) or {}
    y.pop("migration", None)
    y.pop("legacy_ids", None)
    for key in ("category", "section"):
        (y.get("original") or {}).pop(key, None)
    return y


def doc_row(e, y):
    """What search results, filters, browsing, lookup and related read; mirrors fault_rag.search
    output plus the first-seen date the browse view sorts by."""
    discovered = str(((y or {}).get("labels") or {}).get("discovered") or "")
    return {
        "id": e["id"],
        "name": e["name"],
        "title": e.get("title"),
        "summary": _summary(e),
        "aliases": e.get("aliases", []),
        "repo": e["repo"],
        "category": e["category"],
        "confidence": e.get("confidence"),
        "status": e.get("status"),
        "pattern": e.get("pattern"),
        "pattern_title": e.get("pattern_title"),
        "neg": e["neg"],
        "entry_type": _entry_type(e),
        "name_ambiguous": e.get("name_ambiguous", False),
        "same_name_ids": e.get("same_name_ids", []),
        "file": rel(e["file"]),
        "line": e["line"],
        "line_end": e.get("line_end"),
        "links": e["links"],
        "discovered": discovered if re.fullmatch(r"\d{4}-\d{2}-\d{2}", discovered) else None,
    }


def entry_detail(e, y):
    d = _full(e)
    d["file"] = rel(e["file"])
    d["summary"] = _summary(e)
    d["yaml"] = y
    return d


def bm25_payload(entries):
    bm = BM25().fit([tokenize(bm25_text(e)) for e in entries])
    postings = {}
    for i, counts in enumerate(bm.tf):
        # A term describing the subject is stronger evidence than the same
        # term in a comparison. One extra vote at most, before BM25 saturation;
        # preserve vocabulary, document frequencies and length normalization.
        fields = entries[i]["fields"]
        subject = set(tokenize("\n".join(fields.get(k) or "" for k in ("title", "cause_behavior"))))
        for term, n in counts.items():
            postings.setdefault(term, []).extend((i, n + int(term in subject)))
    return {"tokenizer": TOKENIZER, "k1": bm.k1, "b": bm.b, "n": bm.n_docs,
            "avgdl": bm.avgdl, "dl": bm.dl, "postings": postings}


def read_sources(base=None):
    out = []
    with open(os.path.join(base or os.path.join(ROOT, "catalogs"), "SOURCES.txt"), encoding="utf-8") as f:
        for line in f:
            if line.startswith("#") or not line.strip():
                continue
            name, commit, date, *rest = line.split()
            entries = next((r.split("=", 1)[1] for r in rest if r.startswith("entries=")), None)
            out.append({"repo": name, "commit": commit, "date": date,
                        "entries": int(entries) if entries else None})
    return out


def git(*args):
    try:
        return subprocess.check_output(["git", "-C", ROOT, *args], text=True,
                                       stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def repo_url():
    if os.environ.get("GITHUB_REPOSITORY"):
        return f"https://github.com/{os.environ['GITHUB_REPOSITORY']}"
    url = git("remote", "get-url", "origin") or ""
    m = re.search(r"github\.com[:/](.+?)(?:\.git)?$", url)
    return f"https://github.com/{m.group(1)}" if m else None


def counted(values):
    counts = {}
    for v in values:
        if v:
            counts[v] = counts.get(v, 0) + 1
    return sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))


def write_json(path, obj, pretty=False):
    def yaml_date(value):
        if isinstance(value, datetime.date):
            return value.isoformat()
        raise TypeError(f"cannot serialize {type(value).__name__}")

    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, default=yaml_date, allow_nan=False,
                  **({"indent": 1} if pretty else {"separators": (",", ":")}))


def check_public_output(out, meta, docs, entries):
    """Validate the files that will actually ship against a fresh public projection."""
    from fault_rag.store import files, load_json, require

    root = Path(out)
    require(not meta.get("private") and len(docs) == len(entries), "unexpected site corpus")
    expected = set(ASSETS) | {".nojekyll", "lifecycle.html", "data/meta.json",
                              "data/docs.json", "data/bm25.json"}
    mark_name_collisions(entries)
    for doc, e in zip(docs, entries, strict=True):
        require(e["repo"] in parse_mod.BUILTIN_REPOS and
                all(link["repo"] in parse_mod.BUILTIN_REPOS for link in e["links"]),
                "unexpected source in public projection")
        y = entry_yaml(e)
        row = {k: v for k, v in doc.items() if k not in ("lifecycle", "lifecycle_state")}
        require(row == doc_row(e, y), "unexpected public search row")
        detail = f"data/entry/{e['repo']}/{e['id']}.json"
        expected.add(detail)
        require(load_json(root / detail) == entry_detail(e, y), "unexpected public detail")
    if meta.get("semantic"):
        expected.add("data/vectors.f32")
        expected.update("vendor/" + filename for filename in VENDOR)
        spec = meta["semantic"]
        require(spec["n"] == len(entries) and (root / "data/vectors.f32").stat().st_size ==
                4 * spec["dim"] * len(entries), "public vectors have unexpected dimensions")
    require({rel for rel, _ in files(root)} == expected, "unexpected or missing site files")
    require(load_json(root / "data/bm25.json") == bm25_payload(entries),
            "unexpected terms in public keyword index")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", default=os.path.join(HERE, "dist"))
    ap.add_argument("--no-vectors", action="store_true",
                    help="skip the semantic tier (no node / model needed)")
    args = ap.parse_args(argv)
    entries = parse_mod.parse_all(include_extra=False)
    if any(e["repo"] not in parse_mod.BUILTIN_REPOS or
           any(l["repo"] not in parse_mod.BUILTIN_REPOS for l in e["links"])
           for e in entries):
        raise SystemExit("refusing to publish non-public rows or links")
    _build(entries, os.path.abspath(args.out), args.no_vectors)


def build_private(out, entries, base, releases):
    """A private site is packaged only under an unpublished generation."""
    from fault_rag.store import home, require
    require(out.resolve().is_relative_to(home() / "generations") and not out.exists(),
            "private site requires a fresh generation output")
    _build(entries, str(out), True, base=base, releases=releases)


def _build(entries, out, no_vectors, *, base=None, releases=None):
    private = releases is not None
    with open(os.path.join(HERE, "src", "model.json"), encoding="utf-8") as f:
        model = json.load(f)

    mark_name_collisions(entries)

    if os.path.isdir(out):
        previous_build = (os.path.exists(os.path.join(out, "data", "meta.json"))
                          or os.path.exists(os.path.join(out, "data", "docs.json")))
        if os.listdir(out) and not previous_build:
            raise SystemExit(f"refusing to replace {out}: not empty and not a previous site build")
        shutil.rmtree(out)
    for relpath in ASSETS:
        dest = Path(out) / relpath
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(Path(HERE) / "src" / relpath, dest)
    open(os.path.join(out, ".nojekyll"), "w").close()
    data = os.path.join(out, "data")

    ys = [entry_yaml(e) for e in entries]
    docs_rows = [doc_row(e, y) for e, y in zip(entries, ys)]
    if private:
        for e, y in zip(entries, ys):
            if y is not None:
                y["relations"] = e.get("relations", [])
        lifecycle_meta = lifecycle.build_private_site(out, docs_rows, entries, base, releases)
    else:
        lifecycle_meta = lifecycle.build_site(out, docs_rows)
    write_json(os.path.join(data, "docs.json"), docs_rows)
    write_json(os.path.join(data, "bm25.json"), bm25_payload(entries))
    for e, y in zip(entries, ys):
        write_json(os.path.join(data, "entry", e["repo"], e["id"] + ".json"), entry_detail(e, y))

    semantic = None
    if not no_vectors:
        nm = os.path.join(HERE, "node_modules")
        missing = [src for src in VENDOR.values() if not os.path.exists(os.path.join(nm, src))]
        if missing:
            raise SystemExit(f"missing {missing}: run `npm ci` in web/ (or pass --no-vectors)")
        os.makedirs(os.path.join(out, "vendor"))
        for name, src in VENDOR.items():
            shutil.copy(os.path.join(nm, src), os.path.join(out, "vendor", name))
        work = os.path.join(HERE, ".build")
        os.makedirs(work, exist_ok=True)
        passages = os.path.join(work, "passages.json")
        write_json(passages, [e["embed_text"] for e in entries])
        vec_path = os.path.join(data, "vectors.f32")
        subprocess.run(["node", os.path.join(HERE, "embed_corpus.mjs"), passages, vec_path],
                       check=True)
        dim = os.path.getsize(vec_path) // 4 // len(entries)
        semantic = {**model, "dim": dim, "n": len(entries), "vectors": "data/vectors.f32"}

    commit = os.environ.get("GITHUB_SHA") or git("rev-parse", "HEAD")
    meta = {
        "built_at": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "site_commit": None if private else commit,
        "repo_url": None if private else repo_url(),
        "private": private,
        "sources": read_sources(base),
        "counts": {
            "total": len(entries),
            "by_repo": dict(counted(e["repo"] for e in entries)),
            "by_entry_type": dict(counted(_entry_type(e) for e in entries)),
            "pending_audit": sum(e.get("status") == "pending_audit" for e in entries),
        },
        "filters": {
            "category": {r: counted(e["category"] for e in entries if e["repo"] == r and not e["neg"])
                         for r in list(dict.fromkeys(["inference", "training", *(e["repo"] for e in entries)]))},
            "confidence": [c for c, _ in counted(e.get("confidence") for e in entries)],
        },
        "tokenizer": TOKENIZER,
        "semantic": semantic,
        "lifecycle": lifecycle_meta,
    }
    write_json(os.path.join(data, "meta.json"), meta, pretty=True)
    size = sum(os.path.getsize(os.path.join(d, f)) for d, _, fs in os.walk(out) for f in fs)
    if private:
        return
    print(f"site built: {out} ({len(entries)} entries, {size / 2**20:.1f} MB, "
          f"semantic={'on' if semantic else 'off'})")


if __name__ == "__main__":
    main()
