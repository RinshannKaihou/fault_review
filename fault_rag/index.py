"""Index build/load: entries.jsonl + embeddings.npy + bm25.pkl + meta.json.

Incremental: embeddings are reused whenever the exact derived embedding text is
unchanged (matched by its hash, so a renumbering such as the 2026-10 move to
INF-/TRN- ids does not force re-embedding) and only recomputed when it changes. `reindex` re-parses the catalogs
(read-only) and reuses all unchanged vectors; `reindex --full` re-embeds
everything.
"""

import contextlib
from contextvars import ContextVar
from io import BytesIO
import json
import os
from pathlib import Path
import pickle
import re
import sys
import tempfile
import time

import numpy as np

from . import embed as embed_mod
from . import parse as parse_mod

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DATA = os.path.join(ROOT, "data")
ENTRIES_JSONL = os.path.join(DATA, "entries.jsonl")
EMB_NPY = os.path.join(DATA, "embeddings.npy")
BM25_PKL = os.path.join(DATA, "bm25.pkl")
META_JSON = os.path.join(DATA, "meta.json")


# ---------------------------------------------------------------------------
# tokenization (shared by BM25 index and query side)
# ---------------------------------------------------------------------------

_LATIN_RE = re.compile(r"[a-z0-9][a-z0-9_.\-/#]*")
_SUB_RE = re.compile(r"[a-z0-9]+")
_SPLIT_ALNUM_RE = re.compile(r"[a-z]+|[0-9]+")
_CJK_RE = re.compile(r"[一-鿿]")
_URL_STRIP_RE = re.compile(r"https?://\S+")
EN_STOPWORDS = frozenset({
    "the", "a", "an", "of", "to", "in", "on", "for", "with", "by", "from", "as", "at",
    "into", "over", "while", "every", "that", "this", "is", "are", "be", "or", "and", "when", "after", "makes",
})


def expand_latin_tokens(raw_tokens):
    """Emit trimmed whole token plus compound/alnum sub-tokens, skipping English function words.
    Shared design with web/build_site.py & web/src/search.js so `Qwen2-VL`, `batch_size`,
    `bf16/fp16`, and `importance_sampling_ratio` match both whole and component queries."""
    toks = []
    for raw in raw_tokens:
        t = raw.rstrip(".")
        if not t or t in EN_STOPWORDS:
            continue
        toks.append(t)
        subs = _SUB_RE.findall(t)
        if len(subs) > 1:
            for s in subs:
                if len(s) >= 2 and s not in EN_STOPWORDS:
                    toks.append(s)
                    for p in _SPLIT_ALNUM_RE.findall(s):
                        if len(p) >= 2 and p != s and p not in EN_STOPWORDS:
                            toks.append(p)
        else:
            for p in _SPLIT_ALNUM_RE.findall(t):
                if len(p) >= 2 and p != t and p not in EN_STOPWORDS:
                    toks.append(p)
    return toks


def tokenize(text):
    """jieba for CJK + compound-aware regex for code/latin tokens, lowercased.

    Also emits CJK bigrams so zh terms jieba splits badly still match.
    """
    text = text.lower()
    toks = expand_latin_tokens(_LATIN_RE.findall(text))
    cjk_runs = re.findall(r"[一-鿿]+", text)
    import jieba

    for run in cjk_runs:
        toks.extend(w for w in jieba.lcut(run) if w.strip())
        toks.extend(run[i : i + 2] for i in range(len(run) - 1))
    return [t for t in toks if t.strip()]


def bm25_text(e):
    """Full-text for lexical indexing (broader than the embedding text)."""
    f = e["fields"]
    parts = [
        e["id"],
        e["name"],
        e["name"].replace("_", " "),
        e["category"],
    ]
    # Not the other structured fields (cause_behavior / effect_detail / component /
    # effect_objects): their repeated technical terms let near-topic entries outrank
    # the right one (independent set Recall@5 0.952 -> 0.937). Revisit notes stay in.
    # Strip raw http(s) URLs from `source` so thousands of unique URL path strings do not
    # bloat the BM25 vocabulary while preserving prose citations in `source`.
    for key in ("title", "mechanism", "behavior", "signature", "trigger_surface",
                "repro", "source", "notes", "content"):
        val = f.get(key)
        if val:
            if key == "source":
                val = _URL_STRIP_RE.sub(" ", val)
            parts.append(val)
    return "\n".join(parts)


# ---------------------------------------------------------------------------
# Okapi BM25 (inline, no dependency)
# ---------------------------------------------------------------------------


class BM25:
    def __init__(self, k1=1.5, b=0.75):
        self.k1, self.b = k1, b

    def fit(self, docs_tokens):
        self.n_docs = len(docs_tokens)
        self.dl = [len(d) for d in docs_tokens]
        self.avgdl = sum(self.dl) / max(1, self.n_docs)
        self.df = {}
        self.tf = []
        for toks in docs_tokens:
            counts = {}
            for t in toks:
                counts[t] = counts.get(t, 0) + 1
            self.tf.append(counts)
            for t in counts:
                self.df[t] = self.df.get(t, 0) + 1
        return self

    def scores(self, query_tokens):
        import math

        n = max(1, self.n_docs)
        out = np.zeros(self.n_docs, dtype=np.float64)
        for qt in sorted(set(query_tokens)):
            df = self.df.get(qt, 0)
            if df == 0:
                continue
            idf = math.log(1 + (n - df + 0.5) / (df + 0.5))
            for i, counts in enumerate(self.tf):
                f = counts.get(qt, 0)
                if f:
                    denom = f + self.k1 * (1 - self.b + self.b * self.dl[i] / self.avgdl)
                    out[i] += idf * f * (self.k1 + 1) / denom
        return out


# ---------------------------------------------------------------------------
# build / load
# ---------------------------------------------------------------------------


def _key(e):
    return f"{e['repo']}:{e['id']}"


def _aligned_matrix_present(entries):
    """True iff embeddings.npy exists and its rows still line up with the entry
    sequence about to be written: one row per entry and the same embed_hash per
    row. Uses the same fallback derivation as the incremental loader for
    pre-embed_hash files."""
    if not (os.path.exists(EMB_NPY) and os.path.exists(ENTRIES_JSONL)):
        return False
    if np.load(EMB_NPY, mmap_mode="r").shape[0] != len(entries):
        return False
    with open(ENTRIES_JSONL, encoding="utf-8") as f:
        old_rows = [json.loads(line) for line in f]
    if len(old_rows) != len(entries):
        return False

    def _hash(e):
        h = e.get("embed_hash")
        return h if h is not None else parse_mod.embedding_hash(e["embed_text"])

    return _public_rows(old_rows) and all(_hash(o) == n["embed_hash"]
                                         for o, n in zip(old_rows, entries))


def _vector_receipt(entries, model):
    from .store import canonical, digest, file_digest
    return {"inputs": digest(canonical([e["embed_text"] for e in entries])),
            "matrix": file_digest(Path(EMB_NPY)), "model": model}


def _public_seed():
    """A legacy or partial public build can still be queried, but cannot seed a profile."""
    from .store import canonical, digest, load_json
    from .model_pins import canonical_models
    try:
        receipt = load_json(Path(META_JSON))["vector_seed"]
        with open(ENTRIES_JSONL, encoding="utf-8") as f:
            rows = [json.loads(line) for line in f]
        if not _public_rows(rows):
            return None
        texts = [e["embed_text"] for e in rows]
        if (not isinstance(receipt["model"], dict) or not receipt["model"] or
                digest(canonical(texts)) != receipt["inputs"]):
            return None
        # Read once. Public sync may atomically replace the file during a private build.
        data = Path(EMB_NPY).read_bytes()
        if digest(data) != receipt["matrix"]:
            return None
        mat = np.load(BytesIO(data), allow_pickle=False)
        if mat.ndim != 2 or len(mat) != len(rows) or not np.isfinite(mat).all():
            return None
        return {**receipt, "model": canonical_models(receipt["model"])}, dict(zip(texts, mat))
    except (OSError, KeyError, ValueError, TypeError, EOFError):
        # This is only an optimization. A broken optional seed cannot block a locked build.
        return None


def _public_rows(entries):
    return all(e["repo"] in parse_mod.BUILTIN_REPOS and
               all(link["repo"] in parse_mod.BUILTIN_REPOS for link in e.get("links", []))
               for e in entries)


def _atomic_write(path, writer_fn, *, binary=False):
    fd, tmp = tempfile.mkstemp(prefix=".tmp_", dir=os.path.dirname(path))
    try:
        with os.fdopen(fd, "wb" if binary else "w", encoding=None if binary else "utf-8") as f:
            writer_fn(f)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


def _write_public(entries, bm25, meta):
    def write_rows(f):
        for row in entries:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    _atomic_write(ENTRIES_JSONL, write_rows)
    _atomic_write(BM25_PKL, lambda f: pickle.dump(bm25, f), binary=True)
    _atomic_write(META_JSON, lambda f: json.dump(meta, f, ensure_ascii=False, indent=1))


def build(full=False, progress=True, lexical=False):
    """Build the index. lexical=True writes only entries.jsonl + bm25.pkl (no
    embeddings.npy, no model needed) — enough for mode=bm25 / lookup / related /
    stats on a model-free install; a later plain `reindex` adds the vectors.

    A lexical build replaces entries.jsonl, which breaks the row alignment an
    existing embeddings.npy depends on: row i belongs to whatever entry sat at
    row i of the OLD file, and the incremental loader would then label stale
    vectors with the new entries' hashes (silent wrong dense results that even
    look fully cached). The matrix is therefore dropped unless the new entries
    carry the exact same embed_hash sequence as the old file."""
    os.makedirs(DATA, exist_ok=True)
    t0 = time.time()
    # A public rebuild never consults local mounts, default profiles or their caches.
    entries = parse_mod.parse_all(include_extra=False)
    repos = ("inference", "training")

    if lexical:
        kept_vectors = _aligned_matrix_present(entries)
        previous = _public_seed() if kept_vectors else None
        if os.path.exists(EMB_NPY) and not kept_vectors:
            os.remove(EMB_NPY)
        bm25 = BM25().fit([tokenize(bm25_text(e)) for e in entries])
        meta = {
            "built_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "n_entries": len(entries),
            "n_reembedded": 0,
            "model": None,
            "embed_backend": "none (lexical-only build)",
            "dim": (int(np.load(EMB_NPY, mmap_mode="r").shape[1])
                    if kept_vectors else None),
            "embeddings_kept": kept_vectors,
            "sources": {
                "inference_entries": parse_mod.INFERENCE_ENTRIES,
                "training_entries": parse_mod.TRAINING_ENTRIES,
                "inference_appendix_negatives": parse_mod.INFERENCE_MASTER,
                "training_rejected": parse_mod.TRAINING_REJECTED,
                "training_blindspots": parse_mod.TRAINING_BLINDSPOTS,
            },
            "by_repo": {r: sum(e["repo"] == r for e in entries)
                        for r in repos},
            "pending_audit": sum(e.get("status") == "pending_audit" for e in entries),
        }
        if previous:
            meta["vector_seed"] = previous[0]
        _write_public(entries, bm25, meta)
        if progress:
            msg = f"index built (lexical only): {len(entries)} entries, "
            if kept_vectors:
                msg += "embeddings.npy still aligned and kept"
            else:
                msg += "no embeddings (run a plain `reindex` with models present)"
            print(msg + f", {time.time() - t0:.1f}s", file=sys.stderr)
        return meta

    # load previous vectors for incremental reuse
    old, by_hash = {}, {}
    previous = None
    if not full and os.path.exists(EMB_NPY) and os.path.exists(ENTRIES_JSONL):
        with open(ENTRIES_JSONL, encoding="utf-8") as f:
            old_entries = [json.loads(line) for line in f]
        if not _public_rows(old_entries):
            old_entries = []
        old_mat = np.load(EMB_NPY) if old_entries else []
        previous = _public_seed() if old_entries else None
        if len(old_entries) != len(old_mat):
            old_entries = []
        for i, oe in enumerate(old_entries):
            if i < len(old_mat):
                # Pre-embed_hash indexes already persist embed_text. Derive the
                # old fingerprint from that text so schema migration only
                # re-embeds entries whose actual model input changed.
                old_embed_hash = oe.get("embed_hash")
                if old_embed_hash is None and "embed_text" in oe:
                    old_embed_hash = parse_mod.embedding_hash(oe["embed_text"])
                old[_key(oe)] = (old_embed_hash, old_mat[i])
                by_hash[old_embed_hash] = old_mat[i]

    texts = [e["embed_text"] for e in entries]
    dim = None
    if old:
        dim = next(iter(old.values()))[1].shape[0]

    need = [i for i, e in enumerate(entries) if e["embed_hash"] not in by_hash]
    seed_model = previous[0]["model"] if previous else None
    if need and (len(need) == len(entries) or seed_model):
        from .profiles import model_files
        installed = model_files(dense_only=True)
        if len(need) == len(entries) or installed == seed_model:
            seed_model = installed
        else:
            seed_model = None
    mat = np.zeros((len(entries), dim or embed_mod.DIM), dtype=np.float32)
    for i, e in enumerate(entries):
        if e["embed_hash"] in by_hash:
            mat[i] = by_hash[e["embed_hash"]]

    if need:
        if progress:
            print(f"embedding {len(need)} new/changed entries "
                  f"({len(entries) - len(need)} reused)...", file=sys.stderr, flush=True)
        new_vecs = embed_mod.embed(
            [texts[i] for i in need], show_progress=progress
        )
        if dim is None:
            mat = np.zeros((len(entries), new_vecs.shape[1]), dtype=np.float32)
            for i, e in enumerate(entries):
                if e["embed_hash"] in by_hash:
                    mat[i] = by_hash[e["embed_hash"]]
        for row, i in zip(new_vecs, need):
            mat[i] = row
    elif dim is None:
        # nothing to embed and no cache: still need the model for dim
        v = embed_mod.embed_one("dim probe")
        mat = np.zeros((len(entries), v.shape[0]), dtype=np.float32)

    bm25 = BM25().fit([tokenize(bm25_text(e)) for e in entries])

    _atomic_write(EMB_NPY, lambda f: np.save(f, mat, allow_pickle=False), binary=True)
    meta = {
        "built_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "n_entries": len(entries),
        "n_reembedded": len(need),
        "model": "BAAI/bge-m3",
        # diagnostic only: both backends produce identical vectors (onnx_backend.py),
        # so a cached matrix is never invalidated by a backend switch
        "embed_backend": embed_mod.backend(),
        "dim": int(mat.shape[1]),
        "sources": {
            "inference_entries": parse_mod.INFERENCE_ENTRIES,
            "training_entries": parse_mod.TRAINING_ENTRIES,
            "inference_appendix_negatives": parse_mod.INFERENCE_MASTER,
            "training_rejected": parse_mod.TRAINING_REJECTED,
            "training_blindspots": parse_mod.TRAINING_BLINDSPOTS,
        },
        "by_repo": {r: sum(e["repo"] == r for e in entries) for r in repos},
        "pending_audit": sum(e.get("status") == "pending_audit" for e in entries),
    }
    if seed_model:
        meta["vector_seed"] = _vector_receipt(entries, seed_model)
    _write_public(entries, bm25, meta)
    if progress:
        print(f"index built: {len(entries)} entries, dim={mat.shape[1]}, "
              f"{len(need)} re-embedded, {time.time() - t0:.1f}s", file=sys.stderr)
    return meta


def mark_name_collisions(entries):
    """Flag same-catalog name clashes in place (name_ambiguous / same_name_ids) and return
    {(repo, name): sorted ids}. Cross-catalog clashes are deliberately not flagged.
    Shared with web/build_site.py so the static site marks exactly what the CLI marks."""
    rows = {}
    for e in entries:
        rows.setdefault((e["repo"], e["name"]), []).append(e["id"])
    collisions = {key: sorted(ids) for key, ids in rows.items() if len(ids) > 1}
    for e in entries:
        ids = collisions.get((e["repo"], e["name"]), [])
        e["name_ambiguous"] = bool(ids)
        e["same_name_ids"] = ids
    return collisions


class Index:
    """Lazy-loaded in-memory index used by search/lookup/related.

    The dense matrix loads on first access so lexical-only work (mode=bm25, lookup,
    related, stats) never needs embeddings.npy — or the embedding stack that built it."""

    def __init__(self, directory=None, store=None):
        self.inactive = None
        self.vector_path = EMB_NPY if directory is None else directory / "embeddings.npy"
        with open(ENTRIES_JSONL if directory is None else directory / "entries.jsonl",
                  encoding="utf-8") as f:
            self.entries = [json.loads(line) for line in f]
        if directory is None:
            if not _public_rows(self.entries):
                raise SystemExit("fault-rag: legacy index contains mounted catalogs. "
                                 "Adopt them into a profile and run a public reindex.")
        else:
            with (directory / "inactive.json").open(encoding="utf-8") as f:
                self.inactive = json.load(f)
            for e in self.entries:
                e["file"] = str(store / e["file"])
        self._mat = None
        with open(BM25_PKL if directory is None else directory / "bm25.pkl", "rb") as f:
            self.bm25 = pickle.load(f)
        if self.bm25.n_docs != len(self.entries):
            raise ValueError("BM25 and entry counts differ. Rebuild the index.")
        self.tokens = [None] * len(self.entries)  # filled on demand if needed
        self.by_id = {}
        self.by_name = {}
        for i, e in enumerate(self.entries):
            self.by_id.setdefault(e["id"], []).append(i)
            for alias in dict.fromkeys([e["name"], *e.get("aliases", [])]):
                self.by_name.setdefault(alias, []).append(i)
        self.name_collisions = mark_name_collisions(self.entries)

    @property
    def mat(self):
        if self._mat is None:
            if getattr(self, "model_pin", None):
                from .store import descriptor, file_digest, require
                from . import model_pins

                spec = descriptor("engines", self.model_pin)
                require(not spec["lexical"], "lexical profile. Use --mode bm25 or refresh --neural")
                model_pins.verify(spec["models"])
                require(self.vector_digest and file_digest(self.vector_path) == self.vector_digest,
                        "damaged profile vectors")
            if not os.path.exists(self.vector_path):
                raise SystemExit(
                    "fault-rag: dense search needs embeddings.npy — run "
                    "`fault-rag reindex` (BM25-only mode works without it)"
                )
            self._mat = np.load(self.vector_path)
            if self._mat.shape[0] != len(self.entries):
                raise ValueError("vector and entry counts differ")
        return self._mat


_INDEX = None
_BOUND = ContextVar("fault_rag_index", default=None)


@contextlib.contextmanager
def using_index(idx):
    """Bind one immutable generation for a query or evaluation, including lazy vectors."""
    token = _BOUND.set(idx)
    try:
        yield idx
    finally:
        _BOUND.reset(token)


def get_index():
    if _BOUND.get() is not None:
        return _BOUND.get()
    global _INDEX
    if _INDEX is None:
        if not os.path.exists(ENTRIES_JSONL):
            raise SystemExit(
                "index not built yet — run `fault-rag reindex` first"
            )
        _INDEX = Index()
    return _INDEX


def reset():
    global _INDEX
    _INDEX = None


def _profile_vectors(entries, cache, model, progress):
    """Reuse exact model inputs within one access policy. Never seed from a mixed legacy index."""
    from .store import canonical, digest, hexkey, private_dir, write_bytes

    dense = {k: v for k, v in model.items() if k.startswith(("bge-m3/", "bge-m3-onnx/"))}
    folder = private_dir(cache / hexkey(digest(canonical(dense or model))))
    texts = list(dict.fromkeys(e["embed_text"] for e in entries))
    vectors = {}
    public = _public_seed() if dense else None
    if public and public[0]["model"] == dense:
        vectors.update((t, public[1][t]) for t in texts if t in public[1])
    missing = []

    def path(text):
        return folder / (hexkey(digest(text.encode())) + ".npy")

    for text in texts:
        if text in vectors:
            continue
        saved = path(text)
        if saved.is_symlink():
            raise ValueError("linked private vector cache file")
        if saved.is_file():
            try:
                v = np.load(saved, allow_pickle=False)
                if (isinstance(v, np.ndarray) and v.shape == (embed_mod.DIM,)
                        and v.dtype == np.float32 and np.isclose(np.linalg.norm(v), 1, atol=1e-4)):
                    vectors[text] = v
                    continue
            except (ValueError, OSError, EOFError):
                pass
        missing.append(text)

    if progress:
        print(f"embedding {len(missing)} new inputs, {len(vectors)} reused", file=sys.stderr)
    for start in range(0, len(missing), 64):
        batch = missing[start:start + 64]
        result = embed_mod.embed(batch)
        if len(result) != len(batch):
            raise ValueError("incomplete vector batch")
        for text, v in zip(batch, result):
            buf = BytesIO()
            np.save(buf, v, allow_pickle=False)
            write_bytes(path(text), buf.getvalue())
            vectors[text] = v
        if progress and start % 256 == 0:
            print(f"embedded {start + len(batch)}/{len(missing)}", file=sys.stderr)
    return np.stack([vectors[e["embed_text"]] for e in entries]), len(missing)


def build_profile(directory, entries, inactive, engine, cache, progress=True):
    """Write into an unpublished generation, with no mutable global path overrides."""
    from collections import Counter
    from .store import private_dir, write_json, write_lines, file_digest

    private_dir(directory)
    write_lines(directory / "entries.jsonl", entries)
    write_json(directory / "inactive.json", inactive)
    bm25 = BM25().fit([tokenize(bm25_text(e)) for e in entries])
    with (directory / "bm25.pkl").open("wb") as f:
        pickle.dump(bm25, f)
    meta = {"n_entries": len(entries), "by_repo": dict(Counter(e["repo"] for e in entries)),
            "corpus": file_digest(directory / "entries.jsonl"), "dim": None}
    computed = 0
    if not engine["lexical"]:
        mat, computed = _profile_vectors(entries, cache, engine["models"], progress)
        if mat.shape[0] != len(entries) or not np.isfinite(mat).all():
            raise ValueError("invalid dense matrix")
        np.save(directory / "embeddings.npy", mat, allow_pickle=False)
        meta.update(dim=int(mat.shape[1]), model="BAAI/bge-m3", embed_backend=embed_mod.backend())
    write_json(directory / "meta.json", meta)
    return {**meta, "n_reembedded": computed}
