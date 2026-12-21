"""Flat, path-independent profile locks and explicit changes to their inputs."""
from __future__ import annotations

from pathlib import Path

from . import model_pins, packs, parse
from .model_pins import model_files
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
    return path.resolve()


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


def engine_spec(lexical, web, *, models=None):
    """Bind projections and ranking to code and assets, independent of local paths."""
    paths = list((ROOT / "fault_rag").glob("*.py"))
    # Pack checks bind detailed graphs even when this profile has no site.
    paths += [ROOT / "normalize/validate.py", ROOT / "normalize/vocab.yaml", ROOT / "eval/run_eval.py",
              ROOT / "topology/lifecycle.py", ROOT / "docs/lifecycle-graph/ontology.json"]
    if not lexical:
        paths.append(model_pins.MANIFEST)
        if models is None:
            models = model_files()
        paths += [ROOT / "eval" / n for n in ("cases.jsonl", "indy_cases.jsonl", "baseline.json",
                                               "baseline_indy.json", "fix_list.json")]
    if web:
        paths += [ROOT / "web/build_site.py", ROOT / "topology/lifecycle_basic.py",
                  ROOT / "topology/lifecycle_pending.py"]
        for directory in ("web/src", "docs/lifecycle-graph/src"):
            paths.extend(p for p in (ROOT / directory).rglob("*")
                         if p.is_file() and not p.name.startswith("."))
        paths.append(ROOT / "docs/lifecycle-graph/sources.lock.json")
        paths.extend((ROOT / "docs/lifecycle-graph/approved").glob("*.json"))
        paths.extend((ROOT / "docs/lifecycle-graph/extractions").glob("*.jsonl"))
    return {"format": 1, "code": digest(canonical({
        p.relative_to(ROOT).as_posix(): file_digest(p) for p in paths})),
        "models": {} if lexical else models, "lexical": lexical, "web": web}


def policy_for(lock, *, policy=None, candidates=None):
    if policy is None:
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
    if "owners" in local:
        require(isinstance(local["owners"], dict), "owners must be a table")
        for repo, pin in lock["packs"].items():
            if candidates and repo in candidates:
                _, meta = candidates[repo]
            else:
                meta = load_json(packs.pack_root(repo, pin) / "catalog.json")
            require(local["owners"].get(repo) == meta["owner"], f"untrusted source owner for {repo}")
    return policy


def save(lock, path, prior=None, *, candidates=None, bundle=None):
    """Check grants and the output lock before installing any incoming data."""
    validate_lock(lock)
    policy = bundle["policy"] if bundle else None
    policy_for(lock, policy=policy, candidates=candidates)
    with exclusive(path.parent / ".profiles.lock"):
        if path.exists():
            old = read_lock(path)
            require(old == lock or old == prior,
                    "output lock exists with different pins or changed during edit")
        elif prior is not None:
            raise ValueError("input lock disappeared during edit")
        if bundle:
            install_tree(bundle["base"], home() / "store/bases", pin=lock["base"], nested="catalogs")
            put_descriptor("engines", bundle["engine"])
            put_descriptor("policies", policy)
        for repo, (src, _) in (candidates or {}).items():
            pin = lock["packs"][repo]
            install_tree(src, packs.pack_root(repo, pin).parent, pin=pin)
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
    candidates = {}
    if action in ("add", "update"):
        require(paths and (action == "add" or len(paths) == 1), "invalid pack count")
        pins = []
        for value in paths:
            path = resolve_arg(value)
            pin, manifest = packs.inspect_pack(path)
            repo = manifest["repo"]
            candidates[repo] = (path, manifest)
            pins.append((repo, pin))
        if action == "add":
            new = extend(old, pins)
        else:
            (repo, pin), = pins
            require(repo in old["packs"] and old["packs"][repo] == expected,
                    "expected old pack digest does not match")
            before = load_json(packs.pack_root(repo, expected) / "catalog.json")
            require(before["owner"] == candidates[repo][1]["owner"], "pack owner changed")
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
    return save(new, dest, prior=old if src == dest else None, candidates=candidates)


def validate_engine(engine, *, reuse_models=False, remember=False):
    require(isinstance(engine, dict) and type(engine.get("lexical")) is bool and
            type(engine.get("web")) is bool and isinstance(engine.get("models"), dict),
            "invalid engine descriptor")
    require(engine_spec(engine["lexical"], engine["web"], models=engine["models"]) == engine,
            "engine or models changed. Refresh the lock and rebuild")
    if not engine["lexical"]:
        model_pins.verify(engine["models"], full=not reuse_models, remember=remember)


def checked_sources(lock, base, incoming=None):
    """Check an installed snapshot or the entire incoming bundle in place."""
    require(tree_pin(base) == lock["base"], "pinned base digest mismatch")
    releases = {}
    for repo, pin in sorted(lock["packs"].items()):
        root = incoming / repo if incoming is not None else packs.pack_root(repo, pin)
        _, manifest = packs.inspect_pack(root, repo, pin)
        missing = set(manifest["requires"]) - set(lock["packs"]) - BUILTINS
        require(not missing, f"{repo}: missing required packs {sorted(missing)}")
        releases[repo] = (root, manifest)
    return releases


def inputs(lock, *, reuse_models=False):
    """Resolve once from pins. No lookup of the working catalogs or legacy mounts."""
    validate_lock(lock)
    policy_for(lock)
    engine = descriptor("engines", lock["engine"])
    validate_engine(engine, reuse_models=reuse_models, remember=True)
    base = base_root(lock)
    return engine, base, checked_sources(lock, base)
