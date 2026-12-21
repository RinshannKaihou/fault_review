"""Stage, check and atomically activate immutable indexes for named profiles."""
from __future__ import annotations

from pathlib import Path
import os
import sys
import tempfile

from . import composition, index, profiles
from .store import (ROOT, exclusive, file_digest, hexkey, home,
                    inventory, load_json, load_lines, name, private_dir, require,
                    write_bytes, write_json)


def _current(profile):
    path = home() / "state" / name(profile) / "CURRENT"
    if not path.exists():
        return None
    require(not path.is_symlink(), "linked activation pointer")
    return hexkey("sha256:" + path.read_text(encoding="ascii").strip())


def _checked_generation(key, *, complete=False):
    root = home() / "generations" / hexkey("sha256:" + key)
    require(root.is_dir() and not root.is_symlink(), f"generation {key} not built")
    lock = profiles.read_lock(root / "profile.lock.json")
    require(profiles.key(lock) == key, "generation lock mismatch")
    profiles.policy_for(lock)
    manifest = load_json(root / "verified.json")
    require(manifest["generation"] == key, "generation marker mismatch")
    if complete:
        expected = inventory(root)
        expected.pop("verified.json")
        require(expected == manifest["files"], f"damaged generation {key}")
        profiles.inputs(lock)
    else:
        for rel in ("index/entries.jsonl", "index/inactive.json", "index/bm25.pkl", "index/meta.json"):
            path = root / rel
            require(not path.is_symlink() and file_digest(path) == manifest["files"][rel],
                    f"damaged index {rel}")
    return root, lock, manifest


def active(profile):
    key = _current(profile)
    require(key, f"profile {profile} has no active generation")
    root, lock, manifest = _checked_generation(key)
    idx = index.Index(root / "index", home() / "store")
    idx.vector_digest = manifest["files"].get("index/embeddings.npy")
    idx.model_pin = lock["engine"]
    return idx


def show(profile):
    desired = profiles.lock_path(profile)
    result = {"name": profile, "active": _current(profile)}
    if desired.exists():
        lock = profiles.read_lock(desired)
        profiles.policy_for(lock)
        result.update(path=str(desired), lock=lock, desired=profiles.key(lock))
    if result["active"]:
        root, lock, _ = _checked_generation(result["active"])
        result.update(active_lock=lock, index=str(root / "index"),
                      web=str(root / "web") if (root / "web").exists() else None)
    require(len(result) > 2, f"unknown profile {profile}")
    return result


def _run_checks(root, releases, engine, progress):
    from eval import run_eval as ev
    idx = index.Index(root / "index", home() / "store")
    keys = {(e["repo"], e["id"]) for e in idx.entries}
    require(len(keys) == len(idx.entries) and keys, "empty or duplicate index")
    for e in idx.entries:
        require(Path(e["file"]).is_file(), f"missing citation file {e['id']}")
        require(all((l["repo"], l["id"]) in keys for l in e["links"]),
                f"unresolved link in {e['id']}")
    if not engine["lexical"]:
        from . import rerank
        require(rerank.available(), "a full profile requires the pinned reranker")
        require(len(idx.mat) == len(keys), "vector alignment failure")
    results = {}

    def record(label, report, failures):
        if failures:
            key = profiles.key(profiles.read_lock(root / "profile.lock.json"))
            path = home() / "reports" / "failed" / (key + ".json")
            write_json(path, {"generation": key, "suite": label,
                              "failures": failures, "report": report})
            raise ValueError(f"{label} gate failed: {failures}. Report: {path}")
        results[label] = report

    with index.using_index(idx):
        for repo, (release, _) in releases.items():
            cases = load_lines(release / "eval/cases.jsonl")
            if not cases:
                continue
            ev.validate_cases(cases, keys)
            for scope in ("scoped", "mixed"):
                probes = []
                for case in cases:
                    filters = {k: v for k, v in case["filters"].items() if k != "repo"}
                    if scope == "scoped":
                        if any(r["repo"] != repo for r in case["relevant"]):
                            continue
                        filters["repo"] = repo
                    probes.append({**case, "filters": filters,
                                   "mode": "bm25" if engine["lexical"] else case["mode"]})
                if probes:
                    report = ev.evaluate_cases(probes)
                    failures = [r["case_id"] for r in report["cases"] if not r["metrics"]["recall_at_10"]]
                    record(f"{repo}/{scope}", report, [f"{case} outside top 10" for case in failures])
        # The checked-in cases are hybrid-only. Never compare a lexical build with neural baselines.
        if not engine["lexical"]:
            for suite, cases, baseline in (("bench", "cases.jsonl", "baseline.json"),
                                           ("indy", "indy_cases.jsonl", "baseline_indy.json")):
                data = ROOT / "eval"
                rows = ev.validate_cases(ev.load_cases(data / cases), keys)
                if progress:
                    print(f"evaluating {suite} ({len(rows)} queries)", file=sys.stderr, flush=True)
                report = ev.evaluate_cases(rows)
                previous = load_json(data / baseline)
                exemptions = ev.load_fix_list(data / "fix_list.json") if suite == "indy" else {}
                failures = ev.check_report(report, previous, fix_list=set(exemptions),
                                           per_case=suite == "indy")
                if suite == "indy":
                    report["churn"] = ev.rank_churn(report, previous)
                record(suite, report, failures)
    return results


def _materialize(root, lock, engine, base, releases, progress):
    write_json(root / "profile.lock.json", lock)
    rows, inactive, issues = composition.project(base, releases)
    meta = index.build_profile(root / "index", rows, inactive, engine,
                               home() / "cache" / hexkey(lock["policy"]), progress)
    reports = private_dir(root / "reports")
    write_json(reports / "links.json", issues)
    checks = _run_checks(root, releases, engine, progress)
    write_json(reports / "checks.json", checks)
    if engine["web"]:
        from web.build_site import build_private
        build_private(root / "web", rows, base, releases)
    # Validate again to catch a changed file or revoked grant during a long build.
    profiles.inputs(lock, reuse_models=True)
    write_json(root / "verified.json", {"generation": profiles.key(lock), "files": inventory(root)})
    return {**meta, "dormant": len(issues), "checks": list(checks)}


def build(value, check=False, progress=True):
    path = profiles.lock_path(value)
    lock = profiles.read_lock(path)
    key = profiles.key(lock)
    folder = private_dir(home() / "generations")
    root = folder / key
    profile = path.parent.name if path.parent.parent == home() / "profiles" else None
    parent = _current(profile) if profile else None
    with exclusive(folder / f".{key}.lock"):
        reused = root.exists()
        if reused:
            _checked_generation(key, complete=True)
            if check:
                engine, _, releases = profiles.inputs(lock, reuse_models=True)
                _run_checks(root, releases, engine, progress)
            meta = load_json(root / "index/meta.json")
            meta.update(n_reembedded=0)
        else:
            engine, base, releases = profiles.inputs(lock)
            with tempfile.TemporaryDirectory(dir=folder) as tmp:
                stage = Path(tmp) / "stage"
                meta = _materialize(stage, lock, engine, base, releases, progress)
                os.rename(stage, root)
    if profile:
        write_json(home() / "state" / profile / "candidates" / (key + ".json"), {"parent": parent})
    return {"generation": key, "path": str(root), "reused": reused, **meta}


def activate(profile, value=None, *, rollback=None, expected=None):
    state = home() / "state" / name(profile)
    before = _current(profile)
    if expected is not None:
        require(before == expected, "current generation differs from expected")
    if rollback is None:
        path = profiles.lock_path(value or profile)
        key = profiles.key(profiles.read_lock(path))
        candidate = state / "candidates" / (key + ".json")
        if candidate.exists() and before != key:
            require(load_json(candidate)["parent"] == before, "profile changed since build, rebuild first")
    else:
        key = hexkey("sha256:" + rollback)
        require((state / "history" / key).is_file(), "generation was never active for this profile")
    root, lock, _ = _checked_generation(key, complete=True)
    with exclusive(state / ".activate.lock"):
        require(_current(profile) == before, "concurrent activation")
        if rollback is None:
            require(profiles.read_lock(path) == lock, "desired profile changed during activation")
        write_bytes(state / "history" / key, b"")
        write_bytes(state / "CURRENT", (key + "\n").encode())
    return {"profile": profile, "generation": key, "previous": before, "path": str(root)}
