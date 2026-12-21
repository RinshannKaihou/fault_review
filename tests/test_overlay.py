"""Offline source tests. All records are synthetic and live in temporary directories."""
import contextlib
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from fault_rag import adapters, cli, packs, parse, sources, store


class SourceTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        env = patch.dict(os.environ, {"FAULT_RAG_HOME": str(self.tmp / "home"),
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
        pin = store.tree_pin(self.raw)
        summary = sources.adopt("ops", self.raw)
        self.assertEqual(summary["pending"], ["OPS-0002"])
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
