"""Offline source tests. All records are synthetic and live in temporary directories."""
import contextlib
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from fault_rag import adapters, cli, packs, parse, sources, store


class SourceTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        env = patch.dict(os.environ, {"FAULT_RAG_HOME": str(self.tmp / "home"), "FAULT_RAG_PROFILE": "",
                                     "FAULT_RAG_EXTRA_CATALOGS": "", "FAULT_RAG_NO_EXTRA": ""})
        env.start()
        self.addCleanup(env.stop)
        self.raw = self.tmp / "raw"
        self.raw.mkdir()
        self.csv = self.raw / "issues.csv"
        self.ws = store.home() / "sources/ops"
        self.recipe = self.ws / "recipe.yaml"

    def prepare(self, text):
        self.csv.write_text("id,symptom\n" + text, encoding="utf8")
        return sources.prepare(self.recipe, self.raw)

    def test_cli_review_command_is_distinct_from_its_disposition(self):
        def call(*args):
            with contextlib.redirect_stdout(io.StringIO()) as out:
                self.assertEqual(cli.main(["source", *args]), 0)
            return json.loads(out.getvalue())

        call("init", "ops", "--prefix", "OPS")
        self.csv.write_text("id,symptom\n1,queue timeout\n2,out of scope\n")
        call("prepare", "--snapshot", str(self.raw), "--recipe", str(self.recipe))
        pending = call("status", "ops")["pending"]
        self.assertEqual(len(pending), 2)
        self.assertTrue(all(Path(r["draft"]).is_file() for r in pending))
        self.assertEqual(call("review", "ops", "OPS-0001", "--action", "approve")["action"],
                         "approve")
        call("review", "ops", "OPS-0002", "--action", "exclude", "--reason", "request")
        self.assertEqual(call("status", "ops")["pending"], [])
        self.assertEqual(store.load_lines(self.ws / "releases.jsonl"), [])
        self.assertEqual(call("release", "ops")["entries"], 1)

    def test_legacy_inventory_reports_missing_and_shadowed(self):
        first = self.tmp / "other"
        second = self.tmp / "local/ops"
        for path in (first, second):
            (path / "entries").mkdir(parents=True)
        with patch.object(parse, "LOCAL_CATALOGS", self.tmp / "local"):
            os.environ["FAULT_RAG_EXTRA_CATALOGS"] = f"ops={first}:missing={self.tmp}/absent"
            mounts = parse.inventory_mounts()
            self.assertEqual(len(mounts), 3)
            self.assertEqual(sum(m["conflict"] for m in mounts), 2)
            self.assertEqual(sum(m["missing"] for m in mounts), 1)
            with self.assertRaisesRegex(ValueError, "conflicting"):
                parse.discover_extra_catalogs()
            os.environ["FAULT_RAG_NO_EXTRA"] = "1"
            self.assertEqual(parse.discover_extra_catalogs(), [])

    def test_hidden_paths_are_excluded_at_every_depth(self):
        sources.init("ops", "documents", "OPS", None)
        doc = self.raw / "reports/worker.md"
        store.write_bytes(doc, b"worker stalled")
        expected = self.prepare_documents()
        store.write_bytes(self.raw / "reports/.DS_Store", b"finder")
        store.write_bytes(self.raw / "reports/.metadata/extra.txt", b"ignore")
        self.assertEqual(self.prepare_documents(), expected)
        self.assertEqual(len(list(adapters.extract(self.raw, {"adapter": "documents"}))), 1)
        self.assertEqual(set(store.inventory(self.ws / "snapshots" / store.hexkey(expected))),
                         {"reports/worker.md"})

    def prepare_documents(self):
        return sources.prepare(self.recipe, self.raw)["snapshot"]

    def test_invalid_yaml_key_is_a_cli_error(self):
        self.raw.joinpath("recipe.yaml").write_text("{[1, 2]: 3}")
        with contextlib.redirect_stderr(io.StringIO()) as err, contextlib.redirect_stdout(io.StringIO()) as out:
            status = cli.main(["source", "prepare", "--recipe", str(self.raw / "recipe.yaml"),
                               "--snapshot", str(self.raw)])
        self.assertEqual(status, 1)
        self.assertEqual(out.getvalue(), "")
        self.assertNotIn("Traceback", err.getvalue())
        self.assertIn("key", err.getvalue())

    def test_missing_toml_reader_has_an_actionable_error(self):
        store.write_bytes(store.home() / "config.toml", b"")
        with patch.dict(sys.modules, {"tomllib": None, "tomli": None}), \
                contextlib.redirect_stderr(io.StringIO()) as err:
            self.assertEqual(cli.main(["stats"]), 1)
        self.assertIn("install tomli", err.getvalue())

    def test_reviewed_release_is_repeatable_and_does_not_ship_raw_or_drafts(self):
        sources.init("ops", "csv", "OPS", None)
        self.prepare("2,unreviewed-marker\n1,worker stalled\n")
        sources.review("ops", "OPS-0001", "approve")
        pack = sources.release("ops")
        self.assertEqual(pack["pending"], ["OPS-0002"])
        path = Path(pack["path"])
        self.assertEqual(store.tree_pin(path), pack["pin"])
        self.assertEqual(set(store.inventory(path)),
                         {"entries/OPS-0001.yaml", "lineage.jsonl", "catalog.json"})
        self.assertNotIn(b"unreviewed-marker", b"".join(p.read_bytes() for _, p in store.files(path)))
        self.assertEqual(self.prepare("1,worker stalled\n2,unreviewed-marker\n")["changed"], [])
        self.assertEqual(sources.release("ops")["pin"], pack["pin"])
        result = self.prepare("1,worker stalled again\n")
        self.assertEqual(result["changed"], ["OPS-0001"])
        self.assertEqual(result["absent_kept"], ["OPS-0002"])
        with self.assertRaisesRegex(ValueError, "revised evidence"):
            sources.release("ops")
        sources.review("ops", "OPS-0001", "approve")
        self.assertNotEqual(sources.release("ops")["pin"], pack["pin"])
        self.assertEqual(store.tree_pin(path), pack["pin"])

    def test_negative_exclusion_split_merge_and_retirement(self):
        sources.init("ops", "csv", "OPS", None)
        self.prepare("1,negative\n2,ignore\n3,first\n4,last\n")
        sources.review("ops", "OPS-0001", "negative", "test setup error")
        sources.review("ops", "OPS-0002", "exclude", "feature request")
        sources.review("ops", "OPS-0003", "approve")
        other = sources.review("ops", "OPS-0003", "split", slot="second")
        self.assertEqual(other["id"], "OPS-0005")
        with self.assertRaisesRegex(ValueError, "slot"):
            sources.review("ops", "OPS-0003", "split", slot="second")
        sources.review("ops", "OPS-0005", "merge", "duplicate", dest="OPS-0003")
        sources.review("ops", "OPS-0004", "retire", "withdrawn")
        pack = sources.release("ops")
        self.assertEqual(pack["entries"], 3)
        self.assertEqual(pack["negative"], 1)
        inactive = []
        rows = parse.catalog_rows(pack["path"], "ops", inactive)
        self.assertEqual({e["id"] for e in rows}, {"OPS-0001", "OPS-0003"})
        self.assertEqual({r["status"] for r in inactive}, {"retired", "merged"})
        self.assertEqual([e["id"] for e in rows if e["neg"]], ["OPS-0001"])

    def test_csv_with_attachment_missing_then_resolved(self):
        recipe = self.tmp / "recipe.yaml"
        store.write_yaml(recipe, {"source": "ops", "adapter": "csv-with-attachments/v1",
                                  "record_key": "ticket", "fields": {"observation": "symptom",
                                                                      "evidence": "file"}})
        self.csv.write_text("ticket,symptom,file\na,restart,report.md\n")
        first = sources.prepare(recipe, self.raw)
        self.assertEqual(first["blocked"], ["CASE-0001"])
        with self.assertRaisesRegex(ValueError, "unresolved evidence"):
            sources.review("ops", "CASE-0001", "approve")
        (self.raw / "report.md").write_text("Supporting evidence")
        self.assertEqual(sources.prepare(recipe, self.raw)["changed"], ["CASE-0001"])
        sources.review("ops", "CASE-0001", "approve")
        root = Path(sources.release("ops")["path"])
        self.assertEqual(len(store.load_lines(root / "lineage.jsonl")[0]["spans"]), 2)
        self.assertNotIn("report.md", store.inventory(root))

    def test_duplicate_keys_and_unsafe_snapshots(self):
        sources.init("ops", "csv", "OPS", None)
        with self.assertRaisesRegex(ValueError, "duplicate record"):
            self.prepare("a,one\na,two\n")
        self.assertEqual(store.load_lines(self.ws / "registry.jsonl"), [])
        (self.raw / "outside").symlink_to(self.recipe)
        with self.assertRaisesRegex(ValueError, "symlink"):
            self.prepare("a,one\n")
        for value in ("training", "inference", "public", "../outside", "A/B", "MixedCase"):
            with self.assertRaises(ValueError):
                sources.init(value, "csv", "OPS", None)

    def test_document_and_json_readers(self):
        (self.raw / "guide.md").write_text("Example report")
        doc, = adapters.extract(self.raw, {"adapter": "documents"})
        self.assertEqual(doc["fields"]["observation"], "Example report")
        for kind in ("json", "jsonl"):
            row = {"id": 1, "symptom": "queue timeout"}
            (self.raw / ("in." + kind)).write_text(json.dumps([row] if kind == "json" else row))
            parsed, = adapters.extract(self.raw, {"adapter": kind})
            self.assertEqual(parsed["key"], "1")

    def test_single_file_snapshot_does_not_copy_other_exports(self):
        sources.init("ops", "csv", "OPS", None)
        self.csv.write_text("id,symptom\nissue,stalled queue\n")
        (self.raw / "other.csv").write_text("unrelated")
        prepared = sources.prepare(self.recipe, self.csv)
        snap = self.ws / "snapshots" / store.hexkey(prepared["snapshot"])
        self.assertEqual(set(store.inventory(snap)), {"issues.csv"})
        self.assertEqual(prepared["new"], ["OPS-0001"])

    def test_review_hash_and_release_allowlist(self):
        sources.init("ops", "csv", "OPS", None)
        self.prepare("a,worker issue\n")
        result = sources.review("ops", "OPS-0001", "approve")
        path = Path(result["file"])
        body = path.read_bytes()
        path.write_bytes(body + b"\n")
        with self.assertRaisesRegex(ValueError, "unreviewed edits"):
            sources.release("ops")
        path.write_bytes(body)
        (self.ws / "approved/extra.csv").write_text("must stay private")
        with self.assertRaisesRegex(ValueError, "unexpected"):
            sources.release("ops")

    def test_adopt_preserves_original_and_holds_pending(self):
        fixture = {"key": "x", "fields": {"observation": "worker issue"},
                   "spans": [{"artifact": "source", "locator": "one"}]}
        for n, status in enumerate(("active", "pending_audit"), 1):
            y = adapters.draft(fixture, f"OPS-{n:04d}")
            y["status"] = status
            store.write_yaml(self.raw / "entries" / (y["id"] + ".yaml"), y)
        (self.raw / "rejected.md").write_text("# intro\n\n## rejected\nwrong setting")
        store.write_bytes(self.raw / "drafts/.cache/broken.yaml", b"bad draft")
        pin = store.tree_pin(self.raw)
        summary = sources.adopt("ops", self.raw)
        self.assertEqual(summary["pending"], ["OPS-0002"])
        self.assertFalse((self.ws / "drafts/.cache").exists())
        release = sources.release("ops")
        self.assertEqual(release["negative"], 2)
        self.assertEqual(store.tree_pin(self.raw), pin)
        self.assertEqual(packs.read_pack(Path(release["path"]))["repo"], "ops")
        self.assertFalse((Path(release["path"]) / "entries/OPS-0002.yaml").exists())

    def test_adopt_keeps_stable_negative_ids_without_entries(self):
        store.write_bytes(self.raw / "negatives/NEG-LAB-001.md", b"## Setup error\n")
        sources.adopt("lab", self.raw)
        release = sources.release("lab")
        self.assertEqual(release["negative"], 1)
        row, = parse.catalog_rows(release["path"], "lab")
        self.assertTrue(row["neg"])
        self.assertEqual(row["id"], "NEG-LAB-001")

    def test_reserved_negative_ids_rejected_for_files_and_generated_chunks(self):
        for eid in ("NEG-INF-C1", "NEG-REJECTED-1", "NEG-BLINDSPOTS-1"):
            path = self.raw / "negatives" / (eid + ".md")
            store.write_bytes(path, b"negative")
            with self.subTest(eid=eid), self.assertRaisesRegex(ValueError, "reserved"):
                sources.adopt("ops", self.raw)
            path.unlink()
        store.write_bytes(self.raw / "rejected.md", b"## invalid shared prefix\nbody")
        with self.assertRaisesRegex(ValueError, "reserved"):
            sources.adopt("inf", self.raw)

    def test_active_local_links_must_resolve_to_visible_targets(self):
        sources.init("ops", "csv", "OPS", None)
        self.prepare("a,worker stalls\nb,old report\nc,new report\n")
        first, old, current = sources.status("ops")["pending"]
        path = Path(first["draft"])
        store.write_yaml(path, dict(store.read_yaml(path),
                                    relations=[{"kind": "cross", "target": old["id"]}]))
        for row in (first, current):
            sources.review("ops", row["id"], "approve")
        sources.review("ops", old["id"], "retire", "withdrawn")
        for action in (sources.check, sources.release):
            with self.assertRaisesRegex(ValueError, "inactive"):
                action("ops")
        sources.review("ops", old["id"], "merge", "redirect", current["id"])
        self.assertEqual(sources.release("ops")["entries"], 3)

    def test_graph_cases_and_assertions_validated_before_release(self):
        sources.init("ops", "csv", "OPS", None)
        self.prepare("a,worker stalled\n")
        eid = "OPS-0001"
        entry = Path(sources.review("ops", eid, "approve")["file"])
        pin = store.file_digest(entry)
        graph_path = self.ws / "approved/graphs/OPS-0001.json"
        graph = {"id": eid, "model": "example", "sha256": store.hexkey(pin),
                 "graph": {"id": eid, "nodes": [["runtime", "worker"], ["output", "delay"]],
                           "edges": [[0, 1, "导致", "original.behavior", "worker stalled"]],
                           "limit": "one report"}}
        store.write_json(graph_path, dict(graph, graph={"id": eid}))
        for action in (sources.check, sources.release):
            with self.assertRaisesRegex(ValueError, "graph"):
                action("ops")
        store.write_json(graph_path, graph)
        cases = self.ws / "approved/eval/cases.jsonl"
        for bad in (b"{", b'{"case_id":"only"}', b"null", b'{"relevant":[null]}'):
            store.write_bytes(cases, bad)
            with self.assertRaises(ValueError):
                sources.release("ops")
        case = {"case_id": "s", "mode": "bm25", "query": "worker", "filters": {},
                "tags": ["test"], "rationale": "test"}
        store.write_lines(cases, [dict(case, relevant=[{"repo": "ops", "id": "OPS-0099"}])])
        with self.assertRaisesRegex(ValueError, "unknown relevant"):
            sources.check("ops")
        # External labels and assertions are checked against the actual combination at build.
        remote = {"repo": "lab", "id": "OPS-0001"}
        store.write_lines(cases, [dict(case, relevant=[remote])])
        edge = {"source": {"repo": "ops", "id": eid}, "target": remote,
                "source_digest": pin, "target_digest": pin, "evidence": "report", "kind": "cross"}
        for changes in ({"source_digest": None}, {"evidence": " "}, {"evidence": ["x"]},
                        {"source": {"repo": "ops", "id": "OPS-0099"}},
                        {"source_digest": store.digest(b"changed")}):
            candidate = dict(edge, **changes)
            if candidate["source_digest"] is None:
                del candidate["source_digest"]
            store.write_lines(self.ws / "approved/relations.jsonl", [candidate])
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                sources.check("ops")
        store.write_lines(self.ws / "approved/relations.jsonl", [edge])
        self.assertEqual(sources.release("ops")["assertions"], 1)
