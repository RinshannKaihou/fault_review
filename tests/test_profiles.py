"""Integration tests using a two-row public fixture and independent local releases."""
import contextlib
import io
import itertools
import json
import os
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from fault_rag import (adapters, cli, generations, index, packs, parse, profiles, search,
                       sources, store, transfer)


def example(eid, message, **values):
    row = adapters.draft({"key": eid, "fields": {"observation": message},
                          "spans": [{"artifact": "cases.csv", "locator": eid}]}, eid)
    row.update(status="active")
    row.update(values)
    return row


class Profiles(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name).resolve()
        self.base = self.tmp / "catalogs"
        self.env = {"FAULT_RAG_HOME": str(self.tmp / "private"), "FAULT_RAG_PROFILE": "",
                    "FAULT_RAG_EXTRA_CATALOGS": f"forbidden={self.tmp / 'absent'}"}
        for mock in (patch.dict(os.environ, self.env), patch.object(parse, "CATALOGS", str(self.base))):
            mock.start()
            self.addCleanup(mock.stop)
        for repo, eid in (("inference", "INF-0001"), ("training", "TRN-0001")):
            store.write_yaml(self.base / repo / "entries" / (eid + ".yaml"), example(eid, repo))
        for file in ("training/rejected.md", "training/blindspots.md",
                     "inference/FAULT_MASTER_REFERENCE.zh.md", "SOURCES.txt"):
            (self.base / file).write_text("")
        store.write_bytes(self.base / "other/entries/oops.yaml", b"never included")
        self.x = profiles.init("base", lexical=True)
        self.assertFalse((profiles.base_root(self.x["lock"]) / "other").exists())

    def pack(self, repo, *, relations=None, requires=None, message="unique_marker", pattern=False,
             cases=None):
        root = self.tmp / "adopt" / repo
        y = example("OPS-0001", message, relations=relations or [], aliases=["marker_alias"])
        if pattern:
            y["pattern"] = "PAT-OPS-0001"
            store.write_yaml(root / "patterns/PAT-OPS-0001.yaml",
                             {"id": y["pattern"], "title": "test family"})
        store.write_yaml(root / "entries/OPS-0001.yaml", y)
        store.write_yaml(root / "drafts/OPS-0002.yaml",
                         example("OPS-0002", "unreleased_secret", status="pending_audit"))
        if cases:
            store.write_lines(root / "eval/cases.jsonl", cases)
        sources.adopt(repo, root)
        if requires:
            path = sources.workspace(repo) / "recipe.yaml"
            store.write_yaml(path, dict(store.read_yaml(path), requires=requires))
        return sources.release(repo)

    def build(self, name, releases, activate=True):
        profiles.change("add", "base", name, paths=[p["path"] for p in releases])
        result = generations.build(name, progress=False)
        if activate:
            generations.activate(name)
        return result

    def test_commutativity_associativity_idempotence_and_independent_builds(self):
        a = self.pack("alpha", relations=[{"kind": "cross", "target": "lab/OPS-0001"}])
        b = self.pack("lab", relations=[{"kind": "var", "target": "INF-0001"}])
        c = self.pack("ops")
        initial = None
        for i, order in enumerate(itertools.permutations((a, b, c))):
            name = f"team{i}"
            profiles.change("add", "base", name, paths=[order[0]["path"]])
            for release in (*order[1:], order[0]):
                profiles.change("add", name, paths=[release["path"]])
            res = generations.build(name, check=True, progress=False)
            generations.activate(name)
            with index.using_index(generations.active(name)):
                ranks = search.search("unique_marker", mode="bm25")
                self.assertEqual([r["repo"] for r in ranks], ["alpha", "lab", "ops"])
                self.assertEqual(len(search.lookup("OPS-0001")), 3)
                self.assertEqual(len(search.lookup("marker_alias")), 3)
                self.assertEqual(search.lookup("OPS-0002"), [])
                with self.assertRaisesRegex(ValueError, "ambiguous"):
                    search.related("OPS-0001")
                self.assertEqual([r["repo"] for r in search.related("alpha/OPS-0001", 2)],
                                 ["lab", "inference"])
                snapshot = (profiles.lock_path(name).read_bytes(), res["generation"], res["corpus"],
                            search.stats(), ranks, search.lookup("lab/OPS-0001"))
                if not initial:
                    initial = snapshot
                self.assertEqual(snapshot, initial)
        self.assertTrue(self.build("batch", [c, b, a])["reused"])
        with patch.dict(os.environ, {"FAULT_RAG_HOME": str(self.tmp / "other") }):
            profiles.init("base", lexical=True)
            other = self.build("fresh", [b, c, a])
            self.assertFalse(other["reused"])
            self.assertEqual(other["generation"], initial[1])
            self.assertEqual(other["corpus"], initial[2])
            self.assertNotIn(str(self.tmp).encode(),
                             (Path(other["path"]) / "index/entries.jsonl").read_bytes())

    def test_removal_activation_rollback_and_pinned_base(self):
        a = self.pack("alpha", relations=[{"kind": "cross", "target": "lab/OPS-0001"}])
        b = self.pack("lab")
        old = self.build("team", [a])
        old_key = old["generation"]
        self.assertEqual(old["dormant"], 1)
        profiles.change("add", "team", paths=[b["path"]])
        new = generations.build("team", progress=False)
        before = generations.active("team")
        self.assertEqual(len(before.entries), 3)
        self.assertEqual(before.entries[-1]["relations"], [])
        with self.assertRaisesRegex(ValueError, "expected"):
            generations.activate("team", expected="0" * 64)
        generations.activate("team", expected=old_key)
        self.assertEqual(len(generations.active("team").entries), 4)
        self.assertEqual(len(before.entries), 3)
        with self.assertRaisesRegex(ValueError, "never active"):
            generations.activate("team", rollback=self.x["generation"])
        generations.activate("team", rollback=old_key)
        self.assertEqual(generations.show("team")["desired"], new["generation"])
        self.assertEqual(profiles.change("remove", "team", repo="lab")["generation"], old_key)
        (self.base / "SOURCES.txt").write_text("# later revision")
        self.assertTrue(generations.build("team", progress=False)["reused"])
        updated = profiles.change("refresh", "team")
        self.assertNotEqual(updated["generation"], old_key)
        with self.assertRaisesRegex(ValueError, "not built"):
            generations.activate("team")
        self.assertEqual(generations.show("team")["active"], old_key)
        with self.assertRaisesRegex(ValueError, "no active"):
            generations.active("unknown")

    def test_bundle_extends_the_same_lock_in_an_independent_home(self):
        a, b = self.pack("alpha"), self.pack("lab")
        result = self.build("team", [a])
        expected = self.build("both", [a, b])
        bundle = self.tmp / "transfer"
        receipt = transfer.export_profile("team", bundle)
        self.assertEqual(receipt["generation"], result["generation"])
        self.assertEqual({p.name for p in bundle.iterdir()},
                         {"profile.lock.json", "catalogs", "packs", "engine.json", "policy.json"})
        self.assertEqual({p.name for p in (bundle / "packs").iterdir()}, {"alpha"})
        self.assertFalse(any("unreleased_secret" in p.read_text() for _, p in store.files(bundle)))
        with patch.dict(os.environ, {"FAULT_RAG_HOME": str(self.tmp / "receiver")}):
            with self.assertRaisesRegex(ValueError, "unexpected transfer generation"):
                transfer.import_profile(bundle, "received", "0" * 64)
            transfer.import_profile(bundle, "received", receipt["generation"])
            self.assertIsNone(generations.show("received")["active"])
            profiles.change("add", "received", paths=[b["path"]])
            built = generations.build("received", progress=False)
            self.assertEqual(built["corpus"], expected["corpus"])
            self.assertEqual(built["generation"], expected["generation"])
            (bundle / "cache.pkl").write_bytes(b"must reject")
            with self.assertRaisesRegex(ValueError, "unexpected transfer file"):
                transfer.import_profile(bundle, "unsafe")
            self.assertFalse(profiles.lock_path("unsafe").exists())

    def test_revocation_and_concurrent_activation(self):
        a, b, c = self.pack("alpha"), self.pack("lab"), self.pack("ops")
        self.build("team", [a])
        profiles.change("add", "team", paths=[b["path"]])
        built = generations.build("team", progress=False)
        other = self.build("other", [a, c], activate=False)
        generations.activate("team", "other")
        with self.assertRaisesRegex(ValueError, "changed since build"):
            generations.activate("team")
        self.assertEqual(generations.show("team")["active"], other["generation"])
        self.assertEqual(generations.show("team")["desired"], built["generation"])
        generations.build("team", progress=False)
        generations.activate("team")
        config = store.home() / "config.toml"
        config.write_text('allow=["alpha"]\n')
        with self.assertRaisesRegex(ValueError, "outside the allowed"):
            generations.active("team")
        reduced = profiles.change("remove", "team", "reduced", repo=["lab"])
        self.assertEqual(set(reduced["lock"]["packs"]), {"alpha"})
        config.write_text('[owners]\nalpha="alpha"\nlab="different"\n')
        with self.assertRaisesRegex(ValueError, "owner"):
            generations.active("team")
        config.write_text('audience="other"\n')
        with self.assertRaisesRegex(ValueError, "audience"):
            generations.active("team")

    def test_refused_add_or_update_does_not_install_any_candidate(self):
        a, b = self.pack("alpha"), self.pack("lab")
        y = self.tmp / "new.yaml"
        store.write_yaml(y, example("OPS-0001", "updated"))
        sources.review("alpha", "OPS-0001", "approve", edited=y)
        revised = sources.release("alpha")
        other = self.tmp / "changed_owner"
        shutil.copytree(revised["path"], other)
        manifest = other / "catalog.json"
        store.write_json(manifest, dict(store.load_json(manifest), owner="different"))
        with patch.dict(os.environ, {"FAULT_RAG_HOME": str(self.tmp / "consumer")}):
            profiles.init("team", lexical=True, allow=["alpha"])
            profiles.init("occupied", lexical=True)
            profiles.change("add", "occupied", paths=[a["path"]])
            before = store.inventory(store.home() / "store")
            attempts = [
                ("allowed", ("add", "team"), {"paths": [revised["path"], b["path"]]}),
                ("conflict", ("add", "team"), {"paths": [a["path"], revised["path"]]}),
                ("output lock", ("add", "team", "occupied"), {"paths": [revised["path"]]}),
                ("expected", ("update", "occupied"), {"paths": [revised["path"]], "expected": b["pin"]}),
                ("owner", ("update", "occupied"), {"paths": [other], "expected": a["pin"]}),
            ]
            for reason, args, kwargs in attempts:
                with self.subTest(reason=reason):
                    with self.assertRaisesRegex(ValueError, reason):
                        profiles.change(*args, **kwargs)
                    self.assertEqual(store.inventory(store.home() / "store"), before)
            self.assertEqual(profiles.read_lock(profiles.lock_path("team"))["packs"], {})
            profiles.change("update", "occupied", expected=a["pin"], paths=[revised["path"]])
            self.assertTrue(packs.pack_root("alpha", revised["pin"]).exists())

    def test_import_checks_the_whole_bundle_before_persisting_inputs(self):
        a, b = self.pack("alpha", requires=["lab"]), self.pack("lab")
        profiles.change("add", "base", "team", paths=[a["path"], b["path"]])
        bundle = self.tmp / "transfer"
        transfer.export_profile("team", bundle)
        lock = store.load_json(bundle / "profile.lock.json")
        with patch.dict(os.environ, {"FAULT_RAG_HOME": str(self.tmp / "receiver")}):
            for reason in ("digest", "engine", "missing required", "owner", "allowed", "output lock"):
                with self.subTest(reason=reason):
                    incoming = self.tmp / reason
                    shutil.copytree(bundle, incoming)
                    engine_path = incoming / "engine.json"
                    cfg = store.home() / "config.toml"
                    cfg.unlink(missing_ok=True)
                    if reason in ("engine", "digest"):
                        store.write_json(engine_path, dict(store.load_json(engine_path), code="other"))
                        if reason == "engine":
                            store.write_json(incoming / "profile.lock.json",
                                             dict(lock, engine=store.file_digest(engine_path)))
                    elif reason == "missing required":
                        shutil.rmtree(incoming / "packs/lab")
                        store.write_json(incoming / "profile.lock.json",
                                         dict(lock, packs={"alpha": a["pin"]}))
                    elif reason == "owner":
                        store.write_bytes(cfg, b'[owners]\nalpha="different"\n')
                    elif reason == "allowed":
                        store.write_bytes(cfg, b'allow=["lab"]\n')
                    else:
                        store.write_json(profiles.lock_path("received"), dict(lock, packs={}))
                    with self.assertRaisesRegex(ValueError, reason):
                        transfer.import_profile(incoming, "received")
                    self.assertFalse((store.home() / "store").exists())

    def test_missing_reranker_fails_before_source_probes(self):
        case = {"case_id": "a", "query": "worker", "mode": "hybrid", "filters": {},
                "relevant": [{"repo": "lab", "id": "OPS-0001"}], "tags": ["a"], "rationale": "test"}
        pack = self.pack("lab", message="worker", cases=[case])
        res = self.build("team", [pack])
        from eval import run_eval
        with patch("fault_rag.rerank.available", return_value=False), \
                patch.object(run_eval, "evaluate_cases") as run:
            with self.assertRaisesRegex(ValueError, "pinned reranker"):
                generations._run_checks(Path(res["path"]), {"lab": (Path(pack["path"]), {})},
                                        {"lexical": False}, False)
            run.assert_not_called()

    def test_update_conflict_and_integrity(self):
        a = self.pack("alpha")
        self.build("team", [a])
        revised = self.tmp / "revision.yaml"
        store.write_yaml(revised, example("OPS-0001", "revised_marker"))
        sources.review("alpha", "OPS-0001", "approve", edited=revised)
        a2 = sources.release("alpha")
        for first, second in ((a, a2), (a2, a)):
            with self.assertRaisesRegex(ValueError, "conflict"):
                profiles.change("add", "base", "broken", paths=[first["path"], second["path"]])
        with self.assertRaisesRegex(ValueError, "expected old"):
            profiles.change("update", "team", paths=[a2["path"]], expected=a2["pin"])
        profiles.change("update", "team", paths=[a2["path"]], expected=a["pin"])
        path = Path(a2["path"]) / "entries/OPS-0001.yaml"
        path.write_text("corrupt")
        with self.assertRaisesRegex(ValueError, "digest"):
            generations.build("team")
        with index.using_index(generations.active("team")):
            self.assertEqual(search.lookup("alpha/OPS-0001")[0]["title"], "unique_marker")

    def test_policy_and_invalid_input(self):
        a = self.pack("alpha")
        profiles.init("limited", lexical=True, allow=["lab"])
        with self.assertRaisesRegex(ValueError, "allowed"):
            profiles.change("add", "limited", paths=[a["path"]])
        self.assertEqual(profiles.read_lock(profiles.lock_path("limited"))["packs"], {})
        for bad in ("inference", "training", "../etc", "public", "team/foo"):
            with self.assertRaises(ValueError):
                profiles.extend(self.x["lock"], [(bad, a["pin"])])
        with self.assertRaisesRegex(ValueError, "checkout"):
            profiles.lock_path(str(store.ROOT / "test.json"))
        bad = self.tmp / "bad.json"
        bad.write_text('{"packs":{},"packs":{}}')
        with self.assertRaisesRegex(ValueError, "duplicate key"):
            profiles.read_lock(bad)
        pack = self.tmp / "bad"
        shutil.copytree(a["path"], pack)
        path = pack / "entries/OPS-0001.yaml"
        with path.open("a") as f:
            f.write("title: duplicate\n")
        with self.assertRaisesRegex(ValueError, "duplicate key"):
            packs.import_pack(pack)
        path.unlink()
        path.symlink_to(Path(a["path"]) / "entries/OPS-0001.yaml")
        with self.assertRaisesRegex(ValueError, "symlink"):
            packs.import_pack(pack)
        (store.home() / "config.toml").write_text('[owners]\nalpha="elsewhere"\n')
        with self.assertRaisesRegex(ValueError, "owner"):
            packs.import_pack(Path(a["path"]))

    def test_external_requirements_and_scoped_checks(self):
        case = {"case_id": "case", "query": "unique_marker", "mode": "bm25", "filters": {},
                "relevant": [{"repo": "alpha", "id": "OPS-0001"}], "tags": ["basic"],
                "rationale": "synthetic label"}
        a = self.pack("alpha", requires=["lab"], cases=[case],
                      relations=[{"kind": "cross", "target": {"repo": "lab", "id": "OPS-0001"}}])
        with self.assertRaisesRegex(ValueError, "missing required"):
            self.build("team", [a])
        b = self.pack("lab")
        result = self.build("together", [b, a])
        self.assertEqual(result["checks"], ["alpha/scoped", "alpha/mixed"])
        c = self.pack("mismatch", cases=[dict(case, query="no_such_word")])
        with self.assertRaisesRegex(ValueError, "outside top 10"):
            self.build("fails", [a, b, c])
        self.assertIsNone(generations.show("fails")["active"])
        key = generations.show("fails")["desired"]
        report = store.load_json(store.home() / "reports/failed" / (key + ".json"))
        self.assertEqual(report["suite"], "mismatch/mixed")
        self.assertFalse((store.home() / "generations" / key).exists())

    def test_narrative_mentions_stay_local_or_respect_explicit_owners(self):
        a = self.pack("alpha", message="See lab/OPS-0001 and missing/OPS-0001 for details")
        b = self.pack("lab", message="See OPS-0001 for details")
        self.build("qualified", [b, a])
        with index.using_index(generations.active("qualified")):
            self.assertEqual([(r["repo"], r["link_kind"]) for r in search.related("alpha/OPS-0001")],
                             [("lab", "mentions")])
            self.assertEqual(search.related("lab/OPS-0001"), [])

    def test_paths_do_not_qualify_narrative_mentions(self):
        a = self.pack("alpha", message="See https://example.com/org/lab/OPS-0001 and "
                      "https://example.com/issues/INF-0001 and /tmp/lab/OPS-0001")
        self.build("team", [a, self.pack("lab")])
        with index.using_index(generations.active("team")):
            self.assertEqual([(e["repo"], e["id"]) for e in search.related("alpha/OPS-0001")],
                             [("inference", "INF-0001")])

    def test_slashes_in_names_and_filtered_qualified_pattern(self):
        root = self.tmp / "adopt" / "alpha"
        store.write_bytes(root / "rejected.md", b"## report bf16/fp16 conversion\n\nrejected\n")
        self.build("team", [self.pack("alpha", pattern=True)])
        with index.using_index(generations.active("team")) as idx:
            entry = next(e for e in idx.entries if e["neg"])
            for q in (entry["name"], "bf16/fp16", "alpha/" + entry["id"]):
                self.assertEqual([r["id"] for r in search.lookup(q)], [entry["id"]])
            with contextlib.redirect_stderr(io.StringIO()) as err:
                self.assertFalse(search.search("example", pattern="alpha/PAT-OPS-0001",
                                               confidence="verified", mode="bm25"))
            self.assertEqual(err.getvalue(), "")

    def test_explicit_lock_under_aliased_parent_keeps_activation_guard(self):
        self.build("team", [self.pack("alpha")])
        newer = profiles.change("add", "team", paths=[self.pack("lab")["path"]])
        alias = self.tmp / "alias"
        alias.symlink_to(store.home(), target_is_directory=True)
        generations.build(alias / "profiles/team/profile.lock.json", progress=False)
        self.assertTrue((store.home() / "state/team/candidates" / (newer["generation"] + ".json")).exists())

    def test_merge_resolution_and_inactive_diagnostics_are_pinned(self):
        a = self.pack("alpha")
        sources.review("alpha", "OPS-0002", "merge", "same event", dest="OPS-0001")
        newer = sources.release("alpha")
        b = self.pack("lab", relations=[{"kind": "cross", "target": "alpha/OPS-0002"}])
        self.build("before", [a, b])
        self.build("after", [newer, b])
        with index.using_index(generations.active("after")):
            with contextlib.redirect_stderr(io.StringIO()) as err:
                self.assertEqual(search.lookup("alpha/OPS-0002"), [])
            self.assertIn("merged_into OPS-0001", err.getvalue())
            self.assertEqual(search.related("lab/OPS-0001")[0]["id"], "OPS-0001")
        with index.using_index(generations.active("before")):
            with contextlib.redirect_stderr(io.StringIO()) as err:
                self.assertEqual(search.lookup("alpha/OPS-0002"), [])
            self.assertFalse(err.getvalue())
            self.assertEqual(search.related("lab/OPS-0001"), [])

    def test_reviewed_edges_dormant_stale_and_visible(self):
        a, b = self.pack("alpha"), self.pack("lab")
        edge = {"kind": "cross", "evidence": "reviewed comparison"}
        for side, release in (("source", a), ("target", b)):
            edge[side] = {"repo": release["repo"], "id": "OPS-0001"}
            edge[side + "_digest"] = store.file_digest(Path(release["path"]) / "entries/OPS-0001.yaml")
        sources.init("edges", "csv", "E", None)
        path = sources.workspace("edges") / "approved/relations.jsonl"
        store.write_lines(path, [edge])
        links = sources.release("edges")
        self.assertEqual(self.build("partial", [links, a])["dormant"], 1)
        self.build("connected", [a, links, b])
        with index.using_index(generations.active("connected")):
            self.assertEqual(search.related("lab/OPS-0001")[0]["repo"], "alpha")
        store.write_lines(path, [dict(edge, target_digest=store.digest(b"outdated"))])
        with self.assertRaisesRegex(ValueError, "stale"):
            self.build("fails", [sources.release("edges"), b, a])

    def test_isolated_site_and_qualified_patterns(self):
        a = self.pack("alpha", pattern=True,
                      relations=[{"kind": "var", "target": "unselected/OPS-0001"}])
        b = self.pack("lab", pattern=True)
        profiles.change("refresh", "base", web=True)
        result = self.build("team", [a, b])
        site = Path(result["path"]) / "web"
        self.assertTrue(store.load_json(site / "data/meta.json")["private"])
        self.assertFalse((site / "data/vectors.f32").exists())
        self.assertIn("lab/OPS-0001", (site / "lifecycle.html").read_text())
        self.assertEqual((site / "lifecycle.html").stat().st_mode & 0o077, 0)
        for rel, path in store.files(site):
            if rel.startswith("data/") or rel == "lifecycle.html":
                self.assertNotIn(b"unselected", path.read_bytes())
                self.assertNotIn(b"unreleased_secret", path.read_bytes())
        with index.using_index(generations.active("team")):
            with self.assertRaisesRegex(ValueError, "ambiguous pattern"):
                search.search("unique_marker", mode="bm25", pattern="PAT-OPS-0001")
            rows = search.search("unique_marker", mode="bm25", pattern="lab/PAT-OPS-0001")
            self.assertEqual([r["repo"] for r in rows], ["lab"])
        with self.assertRaisesRegex(ValueError, "lexical"):
            generations.active("team").mat

    def test_damaged_generation_rejected_and_no_private_fallback(self):
        result = self.build("team", [self.pack("lab")])
        (Path(result["path"]) / "index/bm25.pkl").write_bytes(b"corrupt")
        with self.assertRaisesRegex(ValueError, "damaged"):
            generations.active("team")
        with self.assertRaisesRegex(ValueError, "damaged"):
            generations.build("team")
        with contextlib.redirect_stdout(io.StringIO()) as out, contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(cli.main(["--profile", "team", "stats"]), 1)
            self.assertEqual(out.getvalue(), "")

    def test_public_site_manifest_rejects_extra_detail_and_changed_backlinks(self):
        from web import build_site
        out = self.tmp / "site"
        rows = parse.parse_all()

        def graph(out, docs):
            (Path(out) / "lifecycle.html").touch()
            return {}

        with patch.object(build_site.lifecycle, "build_site", graph):
            build_site._build(rows, str(out), True, base=self.base)
        meta = store.load_json(out / "data/meta.json")
        docs = store.load_json(out / "data/docs.json")
        build_site.check_public_output(out, meta, docs, rows)
        stale = out / "data/entry/lab/OPS-0001.json"
        stale.parent.mkdir()
        stale.write_text("{}")
        with self.assertRaisesRegex(ValueError, "site files"):
            build_site.check_public_output(out, meta, docs, rows)
        stale.unlink()
        docs[0]["links"].append({"repo": "lab", "id": "OPS-0001", "kind": "cross"})
        with self.assertRaisesRegex(ValueError, "public search row"):
            build_site.check_public_output(out, meta, docs, rows)

    def test_incremental_vectors_and_cache_separation(self):
        def embed(batch):
            return np.tile(np.array([0, 1], dtype=np.float32), (len(batch), 1))

        cache = self.tmp / "cache"
        rows = [{"embed_text": t} for t in ("shared", "second", "shared")]
        def compute(policy="p", model="m"):
            return index._profile_vectors(rows, cache / policy, {"model": model}, False)
        with patch.object(index.embed_mod, "embed", side_effect=embed), \
                patch.object(index.embed_mod, "DIM", 2):
            mat, computed = compute()
            self.assertEqual((computed, mat.shape), (2, (3, 2)))
            self.assertEqual(compute()[1], 0)
            cached = next((cache / "p").rglob("*.npy"))
            np.save(cached, np.array([0, 1, 0], dtype=np.float32))
            self.assertEqual(compute()[1], 1)
            self.assertEqual(np.load(cached).shape, (2,))
            self.assertEqual(compute("q")[1], 2)
            self.assertEqual(compute(model="revision")[1], 2)
            rows.append({"embed_text": "new"})
            self.assertEqual(compute()[1], 1)
            cached.unlink()
            cached.symlink_to(next((cache / "q").rglob("*.npy")))
            with self.assertRaisesRegex(ValueError, "linked"):
                compute()

    def test_runtime_selection_keeps_model_and_cache_identity(self):
        from fault_rag import embed, model_pins, onnx_backend
        torch_dir = self.tmp / "bge-m3"
        onnx_dir = self.tmp / "bge-m3-onnx"
        store.write_bytes(torch_dir / "pytorch_model.bin", b"synthetic")
        store.write_bytes(onnx_dir / "onnx/model.onnx", b"synthetic-fp32")
        manifest = {"BAAI/bge-m3": {"files": {"pytorch_model.bin": store.digest(b"synthetic")}},
                    "onnx-community/bge-m3-ONNX": {"files": {"onnx/model.onnx": store.digest(b"synthetic-fp32")}}}
        with patch.object(embed, "MODEL_DIR", str(torch_dir)), \
                patch.object(onnx_backend, "DENSE_DIR", str(onnx_dir)), \
                patch.object(model_pins, "load_json", return_value=manifest):
            os.environ["FAULT_RAG_BACKEND"] = "torch"
            pins = profiles.model_files(dense_only=True)
            os.environ["FAULT_RAG_BACKEND"] = "onnx"
            self.assertEqual(profiles.model_files(dense_only=True), pins)
            (onnx_dir / "onnx/model.onnx").write_bytes(b"changed")
            self.assertNotEqual(profiles.model_files(dense_only=True), pins)
            os.environ["FAULT_RAG_BACKEND"] = "torch"
            self.assertEqual(profiles.model_files(dense_only=True), pins)

    def test_neural_transfer_and_local_receipts(self):
        from fault_rag import embed, model_pins, onnx_backend, rerank

        assets = store.load_json(model_pins.MANIFEST)
        locations = {}
        def install(runtime):
            for family in model_pins.FAMILIES:
                directory = self.tmp / (family + ("-onnx" if runtime == "onnx" else ""))
                repo = ("onnx-community/" + family + "-ONNX" if runtime == "onnx" else "BAAI/" + family)
                for rel, pin in assets[repo]["files"].items():
                    # Stand in for the large files, exercising the actual published manifest.
                    store.write_bytes(directory / rel, b"fixture")
                    locations[directory / rel] = pin

        def fixture_hash(path):
            return locations[path] if path.read_bytes() == b"fixture" else store.file_digest(path)

        install("torch")
        td, tr, od, oro = [self.tmp / (family + suffix) for suffix in ("", "-onnx")
                            for family in model_pins.FAMILIES]
        with patch.object(embed, "MODEL_DIR", str(td)), patch.object(rerank, "MODEL_DIR", str(tr)), \
                patch.object(onnx_backend, "DENSE_DIR", str(od)), \
                patch.object(onnx_backend, "RERANK_DIR", str(oro)), \
                patch.object(model_pins, "file_digest", side_effect=fixture_hash) as hashed, \
                patch.object(embed, "embed", return_value=np.eye(2, dtype=np.float32)), \
                patch.object(index, "_public_seed", return_value=None), \
                patch.object(generations, "_run_checks", return_value={}):
            os.environ["FAULT_RAG_BACKEND"] = "torch"
            sent = profiles.init("sender")
            directory = self.tmp / "bundle"
            transfer.export_profile("sender", directory)
            install("onnx")
            self.assertEqual(profiles.init("both")["generation"], sent["generation"])
            td.rename(self.tmp / "offline-dense")
            tr.rename(self.tmp / "offline-rerank")
            os.environ.update(FAULT_RAG_BACKEND="onnx", FAULT_RAG_HOME=str(self.tmp / "receiver"))
            received = transfer.import_profile(directory, "team", sent["generation"])
            self.assertEqual(received["lock"], sent["lock"])
            n_assets = sum(len(m["files"]) for owner, m in assets.items() if owner.startswith("onnx-"))
            hashed.reset_mock()
            generations.build("team", progress=False)
            self.assertEqual(hashed.call_count, n_assets)
            generations.activate("team")
            self.assertEqual(hashed.call_count, n_assets * 2)
            hashed.reset_mock()
            for _ in range(2):
                self.assertEqual(generations.active("team").mat.shape, (2, 2))
            hashed.assert_not_called()
            changed = od / "onnx/model.onnx_data"
            store.write_bytes(changed, b"fixture")
            self.assertEqual(generations.active("team").mat.shape, (2, 2))
            hashed.assert_called_once_with(changed)
            store.write_bytes(changed, b"changed")
            with self.assertRaisesRegex(ValueError, "installed models"):
                _ = generations.active("team").mat

    def test_public_index_never_uses_legacy_mounts_or_private_vector_rows(self):
        directory = self.tmp / "public"
        directory.mkdir()
        model = {"bge-m3/model": "model"}
        paths = dict(DATA=str(directory), ENTRIES_JSONL=str(directory / "entries.jsonl"),
                     META_JSON=str(directory / "meta.json"), EMB_NPY=str(directory / "embeddings.npy"),
                     BM25_PKL=str(directory / "bm25.pkl"))
        with patch.multiple(index, **paths), patch.object(profiles, "model_files", return_value=model), \
                patch.object(index.embed_mod, "embed", return_value=np.eye(2, dtype=np.float32)):
            meta = index.build(progress=False)
            self.assertEqual(meta["by_repo"], {"inference": 1, "training": 1})
            rows = index.Index().entries
            self.assertEqual(index._profile_vectors(rows, self.tmp / "seed", model, False)[1], 0)
            index.build(progress=False, lexical=True)
            self.assertIsNotNone(index._public_seed())
            rows[0]["links"] = [{"repo": "lab", "id": "OPS-0001", "kind": "cross"}]
            store.write_lines(Path(index.ENTRIES_JSONL), rows)
            self.assertIsNone(index._public_seed())
            rows[0]["links"] = []
            rows[0]["repo"] = "fake"
            store.write_lines(Path(index.ENTRIES_JSONL), rows)
            self.assertIsNone(index._public_seed())
            with self.assertRaisesRegex(SystemExit, "legacy"):
                index.Index()
            self.assertEqual(index.build(progress=False)["n_reembedded"], 2)
            with open(index.EMB_NPY, "ab") as f:
                f.write(b"damaged")
            self.assertIsNone(index._public_seed())
            # A partial legacy rebuild cannot establish the model of its cached rows.
            rows = index.Index().entries
            rows[0]["embed_hash"] = "legacy"
            store.write_lines(Path(index.ENTRIES_JSONL), rows)
            with patch.object(profiles, "model_files") as hashed:
                built = index.build(progress=False)
                self.assertEqual(built["n_reembedded"], 1)
                self.assertNotIn("vector_seed", built)
                hashed.assert_not_called()


if __name__ == "__main__":
    unittest.main()
