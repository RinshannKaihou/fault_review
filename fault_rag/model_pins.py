"""Portable fp32 model identities and machine-local verification receipts."""
from __future__ import annotations

from pathlib import Path

from . import embed, onnx_backend, rerank
from .store import (canonical, digest, file_digest, hexkey, home, load_json, require,
                    write_json)

MANIFEST = Path(__file__).with_suffix(".json")
FAMILIES = ("bge-m3", "bge-reranker-v2-m3")


def canonical_models(hashes):
    """Use the torch file map as the common ID of each known fp32 pair.

    This also recognizes older public receipts which listed both formats. A
    different tokenizer, additional file or changed weight stays a distinct pin.
    """
    approved = load_json(MANIFEST)
    result = dict(hashes)
    for family in FAMILIES:
        prefix = family + "-onnx/"
        alt = {k[len(prefix):]: v for k, v in hashes.items() if k.startswith(prefix)}
        if alt and alt == approved["onnx-community/" + family + "-ONNX"]["files"]:
            native = {family + "/" + k: v for k, v in approved["BAAI/" + family]["files"].items()}
            existing = {k: v for k, v in hashes.items() if k.startswith(family + "/")}
            if existing and existing != native:
                continue
            for key in alt:
                del result[prefix + key]
            result.update(native)
    return result


def _assets(runtime, dense_only):
    onnx = runtime == "onnx"
    dirs = ((onnx_backend.DENSE_DIR, onnx_backend.RERANK_DIR) if onnx else
            (embed.MODEL_DIR, rerank.MODEL_DIR))
    weights = ("onnx/model.onnx",) if onnx else ("model.safetensors", "pytorch_model.bin")
    files = (*weights, "tokenizer.json", "tokenizer_config.json", "config.json",
             "special_tokens_map.json", "onnx/model.onnx_data" if onnx else "sentencepiece.bpe.model")
    paths = {}
    for family, directory in zip(FAMILIES, dirs):
        folder = Path(directory)
        require(any((folder / f).is_file() for f in weights),
                f"missing {folder.name} weights. Use profile init --lexical or install the models")
        prefix = family + ("-onnx/" if onnx else "/")
        for rel in files:
            if (folder / rel).is_file():
                paths[prefix + rel] = folder / rel
        if dense_only:
            break
    return paths


def _stat(path):
    s = path.stat()
    return [s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns]


def _scan(runtime, dense_only=False, previous=None):
    paths = _assets(runtime, dense_only)
    receipt = {}
    for key, path in paths.items():
        stamp = _stat(path)
        old = (previous or {}).get(key)
        if isinstance(old, dict) and old.get("stat") == stamp and isinstance(old.get("hash"), str):
            receipt[key] = old
        else:
            receipt[key] = {"stat": stamp, "hash": file_digest(path)}
    require({k: _stat(p) for k, p in _assets(runtime, dense_only).items()} ==
            {k: v["stat"] for k, v in receipt.items()}, "model files changed during verification")
    return canonical_models({k: v["hash"] for k, v in receipt.items()}), receipt


def model_files(*, dense_only=False):
    """Compute a fresh identity using only the selected runtime."""
    return _scan(embed.backend(), dense_only)[0]


def verify(expected, *, full=False, remember=True):
    """Always hash at build and activation. On queries reuse unchanged local files."""
    runtime = embed.backend()
    expected = canonical_models(expected)
    key = hexkey(digest(canonical(expected)))
    path = home() / "cache" / "model-verification" / (key + "-" + runtime + ".json")
    previous = None
    if not full and path.is_file() and not path.is_symlink():
        try:
            cached = load_json(path)
            if isinstance(cached, dict):
                previous = cached
        except (ValueError, OSError):
            pass
    actual, receipt = _scan(runtime, previous=previous)
    require(actual == expected, "installed models differ from this profile")
    if remember and previous != receipt:
        try:
            write_json(path, receipt)
        except PermissionError:
            # Read-only installations can still verify the original assets.
            pass
