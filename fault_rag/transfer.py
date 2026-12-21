"""Move a selected, locked combination between private homes as data-only directories."""
from pathlib import Path
import os
import shutil
import tempfile

from . import profiles
from .store import (canonical, descriptor, digest, files, home, load_json, name,
                    outside_checkout, private_dir, require, resolve_arg,
                    tree_pin, write_json)


def export_profile(value, output):
    """Export only the desired lock and its pinned inputs. Exclude all executable caches."""
    lock = profiles.read_lock(profiles.lock_path(value))
    _, base, releases = profiles.inputs(lock)
    dest = outside_checkout(resolve_arg(output))
    require(not dest.exists() and not dest.is_symlink(), "choose an unused transfer directory")
    require(not dest.resolve().is_relative_to(home() / "store"), "cannot export inside the store")
    private_dir(dest.parent)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        root = private_dir(Path(tmp) / "bundle")
        write_json(root / "profile.lock.json", lock)
        for kind in ("engine", "policy"):
            plural = "engines" if kind == "engine" else "policies"
            write_json(root / f"{kind}.json", descriptor(plural, lock[kind]))
        shutil.copytree(base, root / "catalogs")
        require(tree_pin(root / "catalogs") == lock["base"], "snapshot changed during export")
        for repo, (src, _) in releases.items():
            target = root / "packs" / repo
            shutil.copytree(src, target)
            require(tree_pin(target) == lock["packs"][repo], f"{repo} changed during export")
        os.rename(root, dest)
    return {"path": str(dest), "generation": profiles.key(lock), "packs": sorted(releases)}


def import_profile(source, profile, expected=None):
    """Validate and copy a bundle without accepting a foreign index or activation pointer."""
    name(profile)
    root = resolve_arg(source)
    for rel, _ in files(root):
        parts = Path(rel).parts
        require(rel in {"engine.json", "policy.json", "profile.lock.json"} or
                (len(parts) > 1 and parts[0] == "catalogs" and profiles.public_input(rel.removeprefix("catalogs/"))) or
                (len(parts) > 2 and parts[0] == "packs"), "unexpected transfer file")
    lock = profiles.read_lock(root / "profile.lock.json")
    require(expected is None or profiles.key(lock) == expected, "unexpected transfer generation")
    bundle = {"base": root / "catalogs"}
    for kind in ("engine", "policy"):
        obj = load_json(root / f"{kind}.json")
        require(digest(canonical(obj)) == lock[kind], f"wrong {kind} digest")
        bundle[kind] = obj
    supplied = {p.name for p in (root / "packs").iterdir()} if (root / "packs").exists() else set()
    require(supplied == set(lock["packs"]), "transfer pack list differs from lock")
    candidates = profiles.checked_sources(lock, bundle["base"], root / "packs")
    profiles.validate_engine(bundle["engine"])
    return profiles.save(lock, profiles.lock_path(profile), candidates=candidates, bundle=bundle)
