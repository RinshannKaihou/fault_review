"""Flat, path-independent profile locks and explicit changes to their inputs."""
from __future__ import annotations

from pathlib import Path

from . import packs, parse
from .store import (BUILTINS, ROOT, canonical, config, descriptor, digest, exclusive,
                    file_digest, hexkey, home, install_tree, load_json, name,
                    outside_checkout, put_descriptor, require, resolve_arg, tree_pin,
                    write_json)


def key(lock):
    return hexkey(digest(canonical(lock)))


def lock_path(value):
    if "/" not in str(value) and not str(value).endswith(".json"):
        return home() / "profiles" / name(value) / "profile.lock.json"
    path = outside_checkout(resolve_arg(value))
    require(path.suffix == ".json" and not path.is_symlink(), "expected a profile JSON path")
    return path


def validate_lock(lock):
    require(isinstance(lock, dict) and set(lock) == {"format", "base", "engine", "policy", "packs"}
            and type(lock["format"]) is int and lock["format"] == 1, "invalid profile lock")
    for k in ("base", "engine", "policy"):
        hexkey(lock[k])
    require(isinstance(lock["packs"], dict), "expected a pack map")
    for repo, pin in lock["packs"].items():
        name(repo, source=True)
        hexkey(pin)
    return lock


def read_lock(path):
    return validate_lock(load_json(path))


def extend(lock, pins):
    """Commutative/idempotent union. A version change is a separate operation."""
    validate_lock(lock)
    versions = {repo: {pin} for repo, pin in lock["packs"].items()}
    for repo, pin in pins:
        hexkey(pin)
        versions.setdefault(name(repo, source=True), set()).add(pin)
    conflicts = sorted(repo for repo, choices in versions.items() if len(choices) > 1)
    require(not conflicts, f"conflicting releases for {conflicts}. Use profile update")
    return {**lock, "packs": {r: next(iter(versions[r])) for r in sorted(versions)}}


def public_input(rel):
    parts = Path(rel).parts
    if rel == "SOURCES.txt":
        return True
    if parts[0] not in BUILTINS:
        return False
    if len(parts) == 2:
        return parts[1] in ("id_registry.tsv", "rejected.md", "blindspots.md",
                            "FAULT_MASTER_REFERENCE.zh.md")
    return len(parts) == 3 and parts[1] in ("entries", "patterns") and parts[2].endswith(".yaml")


def freeze_base():
    pin, _ = install_tree(Path(parse.CATALOGS), home() / "store/bases",
                          include=public_input, nested="catalogs")
    return pin


def base_root(lock):
    return home() / "store/bases" / hexkey(lock["base"]) / "catalogs"


def model_files(*, dense_only=False):
    """Pin installed fp32 assets independently of the selected equivalent runtime."""
    from . import embed, rerank, onnx_backend
    selected = embed.backend()
    runtimes = {"torch": (embed.MODEL_DIR, rerank.MODEL_DIR),
                "onnx": (onnx_backend.DENSE_DIR, onnx_backend.RERANK_DIR)}
    result = {}
    for runtime, dirs in runtimes.items():
        weights = ("onnx/model.onnx",) if runtime == "onnx" else ("model.safetensors", "pytorch_model.bin")
        for directory in (dirs[:1] if dense_only else dirs):
            model = Path(directory)
            if not any((model / f).is_file() for f in weights):
                require(runtime != selected,
                        f"missing {model.name} weights. Use profile init --lexical or install the models")
                continue
            for rel in (*weights, "tokenizer.json", "tokenizer_config.json", "config.json",
                        "sentencepiece.bpe.model", "special_tokens_map.json", "onnx/model.onnx_data"):
                path = model / rel
                if path.is_file():
                    result[f"{model.name}/{rel}"] = file_digest(path)
    return result


def engine_spec(lexical, web):
    """Bind projections and ranking to code and assets, independent of local paths."""
    paths = list((ROOT / "fault_rag").glob("*.py"))
    paths += [ROOT / "normalize/validate.py", ROOT / "normalize/vocab.yaml", ROOT / "eval/run_eval.py"]
    if not lexical:
        paths += [ROOT / "eval" / n for n in ("cases.jsonl", "indy_cases.jsonl", "baseline.json",
                                               "baseline_indy.json", "fix_list.json")]
    if web:
        paths += [ROOT / "web/build_site.py", ROOT / "topology/lifecycle.py",
                  ROOT / "topology/lifecycle_basic.py", ROOT / "topology/lifecycle_pending.py",
                  ROOT / "docs/lifecycle-graph/ontology.json"]
        for directory in ("web/src", "docs/lifecycle-graph/src"):
            paths.extend(p for p in (ROOT / directory).rglob("*")
                         if p.is_file() and not p.name.startswith("."))
        paths.append(ROOT / "docs/lifecycle-graph/sources.lock.json")
        paths.extend((ROOT / "docs/lifecycle-graph/approved").glob("*.json"))
        paths.extend((ROOT / "docs/lifecycle-graph/extractions").glob("*.jsonl"))
    return {"format": 1, "code": digest(canonical({
        p.relative_to(ROOT).as_posix(): file_digest(p) for p in paths})),
        "models": {} if lexical else model_files(), "lexical": lexical, "web": web}


def policy_for(lock, *, check_owners=True):
    policy = descriptor("policies", lock["policy"])
    local = config()
    require(isinstance(policy, dict) and set(policy) == {"visibility", "audience", "allow"} and
            policy.get("visibility") == "internal", "profile must have a private policy")
    require(policy.get("audience") == local.get("audience", "local"),
            "profile belongs to another audience")
    for allowed in (policy.get("allow"), local.get("allow")):
        if allowed is not None:
            require(isinstance(allowed, list) and all(isinstance(r, str) for r in allowed)
                    and set(lock["packs"]) <= set(allowed),
                    "profile contains a source outside the allowed set")
    if check_owners and "owners" in local:
        require(isinstance(local["owners"], dict), "owners must be a table")
        for repo, pin in lock["packs"].items():
            meta = load_json(packs.pack_root(repo, pin) / "catalog.json")
            require(local["owners"].get(repo) == meta["owner"], f"untrusted source owner for {repo}")
    return policy


def save(lock, path, prior=None):
    validate_lock(lock)
    policy_for(lock)
    with exclusive(path.parent / ".profiles.lock"):
        if path.exists():
            old = read_lock(path)
            require(old == lock or old == prior,
                    "output lock exists with different pins or changed during edit")
        elif prior is not None:
            raise ValueError("input lock disappeared during edit")
        write_json(path, lock)
    return {"path": str(path), "generation": key(lock), "lock": lock}


def init(output, lexical=False, web=False, allow=None):
    policy = {"visibility": "internal", "audience": name(config().get("audience", "local")),
              "allow": sorted({name(r, source=True) for r in allow}) if allow is not None else None}
    lock = {"format": 1, "base": freeze_base(), "packs": {},
            "policy": put_descriptor("policies", policy),
            "engine": put_descriptor("engines", engine_spec(lexical, web))}
    return save(lock, lock_path(output))


def change(action, source, output=None, paths=(), repo=None, expected=None, lexical=None, web=None):
    src = lock_path(source)
    dest = lock_path(output) if output else src
    old = read_lock(src)
    # Removing revoked packs must remain possible. Validate the resulting
    # lock against every current grant before saving it.
    if action != "remove":
        policy_for(old)
    new = {**old, "packs": dict(old["packs"])}
    if action == "add":
        new = extend(old, [packs.import_pack(resolve_arg(p)) for p in paths])
    elif action == "update":
        repo, pin = packs.import_pack(resolve_arg(paths[0]))
        require(repo in old["packs"] and old["packs"][repo] == expected,
                "expected old pack digest does not match")
        before = load_json(packs.pack_root(repo, expected) / "catalog.json")
        after = load_json(packs.pack_root(repo, pin) / "catalog.json")
        require(before["owner"] == after["owner"], "pack owner changed")
        new["packs"][repo] = pin
    elif action == "remove":
        for item in ([repo] if isinstance(repo, str) else repo):
            require(item in new["packs"], f"unknown pack {item}")
            del new["packs"][item]
    elif action == "refresh":
        spec = descriptor("engines", old["engine"])
        new["base"] = freeze_base()
        new["engine"] = put_descriptor("engines", engine_spec(
            spec["lexical"] if lexical is None else lexical,
            spec["web"] if web is None else web))
    else:
        raise ValueError(f"unknown profile change {action}")
    return save(new, dest, prior=old if src == dest else None)


def inputs(lock):
    """Resolve once from pins. No lookup of the working catalogs or legacy mounts."""
    validate_lock(lock)
    policy_for(lock)
    engine = descriptor("engines", lock["engine"])
    require(isinstance(engine, dict) and type(engine.get("lexical")) is bool and
            type(engine.get("web")) is bool, "invalid engine descriptor")
    require(engine_spec(engine["lexical"], engine["web"]) == engine,
            "engine or models changed. Refresh the lock and rebuild")
    base = base_root(lock)
    require(tree_pin(base) == lock["base"], "pinned base digest mismatch")
    releases = {}
    for repo, pin in sorted(lock["packs"].items()):
        root = packs.pack_root(repo, pin)
        require(tree_pin(root) == pin, f"{repo}: pack digest mismatch")
        manifest = packs.read_pack(root, repo)
        missing = set(manifest["requires"]) - set(lock["packs"]) - BUILTINS
        require(not missing, f"{repo}: missing required packs {sorted(missing)}")
        releases[repo] = (root, manifest)
    return engine, base, releases
