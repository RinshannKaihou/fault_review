"""Run from fault_review with python3 -B -m unittest topology.test_lifecycle."""
from contextlib import ExitStack, redirect_stdout
import hashlib
import io
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import yaml

from topology import lifecycle as build


def fixture(key):
    quote = "样本边界未隔离，后一个样本能看到前一个样本。"
    source = {
        "id": key, "slug": "fixture", "title": "样本串扰", "kind": "故障", "status": "active",
        "labels": {"confidence": "documented"},
        "cause": {"objects": [], "behavior": quote},
        "effect": {"objects": [], "detail": "验证分数可能虚高。"},
    }
    graph = {
        "id": key, "limit": "未验证分数变化。",
        "nodes": [["batch", "样本边界未隔离"], ["forward", "后一个样本读到前文"],
                  ["metric", "验证分数虚高"]],
        "edges": [[0, 1, "导致", "cause.behavior", quote],
                  [1, 2, "可能", "cause.behavior", quote, "effect.detail", "验证分数可能虚高。"]],
    }
    return source, graph


def embedded(html):
    return json.loads(re.search(r'<script id="graph"[^>]*>(.*?)</script>', html, re.S)[1])


class CatalogTests(unittest.TestCase):
    def test_promotion_keeps_unquoted_search_fields(self):
        source, graph = fixture("INF-9999")
        source["mitigation"] = {"detect": "使用独立样本对照检查", "fix": "待定"}
        waiting = build.record(source, "digest", None, build.ontology())
        row = {"sha256": "digest", "graph": graph, "model": "agent"}
        ready = build.record(source, "digest", row, build.ontology())
        self.assertEqual(waiting["texts"], ready["texts"])
        self.assertIn("mitigation.detect", ready["texts"])
        self.assertNotIn("mitigation.fix", ready["texts"])

    def test_all_active_faults_accounted_for_once(self):
        expected = {}
        for path in build.CAT.glob("*/entries/*.yaml"):
            raw = path.read_bytes()
            y = yaml.load(raw, Loader=build.LOADER)
            if y["status"] == "active" and y["kind"] == "故障":
                self.assertNotIn(y["id"], expected)
                expected[y["id"]] = hashlib.sha256(raw).hexdigest()
        payload, pins = build.assemble()
        self.assertEqual(pins, expected)
        records = payload["records"]
        self.assertTrue(records)
        self.assertEqual(len(records), len(expected))
        self.assertEqual({r["id"]: r["sha256"] for r in records}, pins)
        approved = build.approved()
        stats = build.statistics(payload)
        self.assertEqual(stats["graphs"] + stats["partial"], len(expected))
        self.assertEqual(stats["graphs"], stats["basic"] + stats["detailed"])
        ready = []
        for record in records:
            row = approved.get(record["id"])
            current = row and row["sha256"] == record["sha256"]
            self.assertEqual(record["stale"], bool(row and not current))
            projection = record["basic"]
            state = "ready" if current else "basic" if projection["complete"] else "partial"
            for side in ("cause", "effect"):
                item = projection[side]
                if item["field"]:
                    self.assertEqual(item["text"], record["texts"][item["field"]])
            self.assertEqual(record["state"], state, record["id"])
            if state != "ready":
                self.assertEqual((record["nodes"], record["edges"]), ([], []))
                continue
            ready.append(record)
            self.assertTrue(record["nodes"] and record["edges"])
            for edge in record["edges"]:
                for ref in edge["refs"]:
                    source = record["texts"][ref["field"]]
                    self.assertEqual(source[ref["start"]:ref["end"]], ref["quote"], record["id"])
        self.assertEqual(stats["detailed"], len(ready))
        self.assertEqual(stats["nodes"], sum(len(r["nodes"]) for r in ready))
        self.assertEqual(stats["edges"], sum(len(r["edges"]) for r in ready))
        self.assertEqual(stats["evidence"], sum(len(e["refs"]) for r in ready for e in r["edges"]))


class PublicationTests(unittest.TestCase):
    seed, new = "INF-999999", "TRN-999999"

    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        root = Path(stack.enter_context(TemporaryDirectory())).resolve()
        self.out = root / "web"
        stack.enter_context(patch.multiple(
            build, ROOT=root, CAT=root / "catalogs", PROMOTED=root / "approved",
            CANDIDATES=root / "candidates", LOCK=root / "sources.lock.json", INDEX=root / "index.html",
        ))
        stack.enter_context(patch.object(build, "load_rows", return_value={self.seed: fixture(self.seed)[1]}))
        for key in (self.seed, self.new):
            self.write_source(key)
        (build.CAT / "SOURCES.txt").write_text("fixture\n", encoding="utf8")
        build.LOCK.write_text(json.dumps({self.seed: build.read_source(self.seed)[1]}), encoding="utf8")
        build.CANDIDATES.mkdir()

    def write_source(self, key, **changes):
        path = build.entry_path(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({**fixture(key)[0], **changes}), encoding="utf8")

    def candidate(self, key):
        return {"id": key, "sha256": build.read_source(key)[1], "graph": fixture(key)[1], "model": "agent"}

    def cli(self, *args):
        out = io.StringIO()
        with patch("sys.argv", ["lifecycle", *args]), redirect_stdout(out):
            build.main()
        return json.loads(out.getvalue())

    def test_source_change_hides_old_graph_and_retirement_removes_record(self):
        self.write_source(self.seed, cause={"objects": [], "behavior": "已更正的源文。"})
        payload, _ = build.assemble()
        records = {r["id"]: r for r in payload["records"]}
        self.assertTrue(records[self.seed]["stale"])
        self.assertEqual(records[self.seed]["state"], "basic")
        self.assertFalse(records[self.seed]["edges"])
        self.assertEqual(records[self.seed]["basic"]["cause"]["text"], "已更正的源文。")
        self.assertEqual(records[self.seed]["texts"]["cause.behavior"], "已更正的源文。")
        self.assertEqual(records[self.new]["state"], "basic")
        self.assertCountEqual(build.pending_ids(), [self.seed, self.new])
        stats = build.statistics(payload)
        self.assertEqual([stats[k] for k in ("graphs", "stale", "nodes", "edges", "evidence")], [2, 1, 0, 0, 0])
        self.write_source(self.seed, status="retired")
        self.write_source("INF-999998", kind="方法")
        payload, pins = build.assemble()
        self.assertEqual([r["id"] for r in payload["records"]], [self.new])
        self.assertEqual(list(pins), [self.new])
        self.assertEqual(build.pending_ids(), [self.new])

    def test_missing_seed_pin_is_an_error(self):
        build.LOCK.write_text("{}", encoding="utf8")
        with self.assertRaisesRegex(ValueError, "source lock"):
            build.assemble()

    def test_missing_cause_is_not_inferred_from_effect(self):
        self.write_source(self.new, cause={"behavior": "待定", "objects": []})
        report = self.cli("--status")
        self.assertEqual((report["graphs"], report["partial"]), (1, 1))
        with self.assertRaisesRegex(ValueError, "incomplete source"):
            self.cli("--status", "--require-complete")
        rec = build.assemble()[0]["records"][-1]
        self.assertEqual((rec["state"], rec["edges"], rec["basic"]["cause"]["text"]), ("partial", [], ""))
        self.write_source(self.new, cause=None, effect={}, original={"behavior": "原始影响"})
        rec = build.assemble()[0]["records"][-1]
        self.assertEqual((rec["state"], rec["cause"], rec["effects"]), ("partial", [], []))
        self.assertEqual(rec["basic"]["effect"]["text"], "原始影响")

    def test_reviewed_update_supersedes_stale_seed_without_repinning_it(self):
        original_lock = build.LOCK.read_bytes()
        self.write_source(self.seed, title="更新过元数据")
        self.assertIn(self.seed, build.pending_ids())
        row = self.candidate(self.seed)
        row["graph"]["limit"] = "复核后的限定条件。"
        (build.CANDIDATES / f"{self.seed}.json").write_text(json.dumps(row), encoding="utf8")
        self.cli("--accept", self.seed)
        payload, _ = build.assemble()
        record, = [r for r in payload["records"] if r["id"] == self.seed]
        self.assertEqual(record["state"], "ready")
        self.assertEqual(record["limit"], row["graph"]["limit"])
        self.assertEqual(record["model"], row["model"])
        self.assertEqual(build.pending_ids(), [self.new])
        self.assertEqual(build.LOCK.read_bytes(), original_lock)

    def test_only_explicit_accept_publishes_and_rechecks_graph(self):
        row = self.candidate(self.new)
        path = build.CANDIDATES / f"{self.new}.json"
        path.write_text(json.dumps(row), encoding="utf8")
        self.assertNotIn(self.new, build.approved())
        self.assertEqual(build.pending_ids(), [self.new])
        self.assertEqual(self.cli("--status", "--require-complete")["basic"], 1)
        with self.assertRaisesRegex(ValueError, "still need"):
            self.cli("--status", "--require-detailed")
        self.assertEqual(self.cli("--accept", self.new), {"accepted": [self.new]})
        with self.assertRaisesRegex(ValueError, "already current"):
            self.cli("--accept", self.new)
        row["graph"]["edges"][0][-1] = "源文不存在的片段。"
        path.write_text(json.dumps(row), encoding="utf8")
        self.assertEqual(self.cli("--status", "--require-complete")["graphs"], 2)
        self.assertEqual(build.pending_ids(), [])
        (build.PROMOTED / path.name).write_text(json.dumps(row), encoding="utf8")
        with self.assertRaisesRegex(ValueError, "unmatched evidence"):
            build.assemble()

    def test_bad_candidate_cannot_partially_publish_batch(self):
        self.write_source(self.seed, title="更新过元数据")
        for key in (self.new, self.seed):
            row = self.candidate(key)
            if key == self.seed:
                row["graph"]["edges"][0][-1] = "源文不存在的片段。"
            (build.CANDIDATES / f"{key}.json").write_text(json.dumps(row), encoding="utf8")
        with self.assertRaisesRegex(ValueError, "unmatched evidence"):
            build.accept([self.new, self.seed])
        self.write_source(self.new, title="更新过元数据")
        with self.assertRaisesRegex(ValueError, "stale candidate"):
            build.accept([self.new])
        self.assertFalse(list(build.PROMOTED.glob("*.json")))

    def test_web_index_and_embedded_payload_agree(self):
        docs = [{"repo": "inference", "id": self.seed, "neg": False},
                {"repo": "training", "id": self.new, "neg": False},
                {"repo": "training", "id": "TRN-999998", "neg": True}]
        payload, _ = build.assemble()
        self.assertEqual(embedded(build.render(payload)), payload)
        build.build_site(self.out, docs)
        data = embedded((self.out / "lifecycle.html").read_text(encoding="utf8"))
        self.assertEqual([r.get("lifecycle_state") for r in docs], ["ready", "basic", None])
        self.assertEqual(data, {**payload, "site": True})
        self.assertEqual({(r["repo"], r["id"]) for r in data["records"]},
                         {(d["repo"], d["id"]) for d in docs if d.get("lifecycle")})

    def test_web_index_rejects_missing_wrong_or_duplicate_entries(self):
        seed = {"repo": "inference", "id": self.seed, "neg": False}
        new = {"repo": "training", "id": self.new, "neg": False}
        for extra in ([], [dict(new, repo="inference")], [dict(new, neg=True)], [new, new]):
            with self.subTest(extra=extra), self.assertRaises(ValueError):
                build.build_site(self.out, [seed, *extra])
        self.assertFalse((self.out / "lifecycle.html").exists())


class BindingTests(unittest.TestCase):
    def setUp(self):
        self.model = build.ontology()
        self.source, self.graph = fixture("TRN-999999")

    def bind(self):
        return build.bind(self.graph, self.source, self.model)

    def test_hypothesis_keeps_both_references(self):
        edge = self.bind()["edges"][1]
        self.assertEqual(self.model["relations"][edge["type"]], "possible")
        self.assertEqual([r["field"] for r in edge["refs"]], ["cause.behavior", "effect.detail"])

    def test_bad_second_quote(self):
        self.graph["edges"][1][-1] = "验证分数已经虚高。"
        with self.assertRaisesRegex(ValueError, "unmatched evidence"):
            self.bind()

    def test_wrong_source(self):
        self.source["id"] = "TRN-999998"
        with self.assertRaisesRegex(ValueError, "source mismatch"):
            self.bind()

    def test_disconnected_or_cyclic_graph(self):
        edge = self.graph["edges"].pop()
        with self.assertRaisesRegex(ValueError, "disconnected"):
            self.bind()
        self.graph["edges"].extend([edge, [2, 0, *edge[2:]]])
        with self.assertRaisesRegex(ValueError, "invalid order"):
            self.bind()

    def test_actions_cannot_feed_another_step(self):
        for action in ("检测", "规避", "修复"):
            self.graph["edges"][0][2] = action
            with self.subTest(action=action), self.assertRaisesRegex(ValueError, "cannot propagate"):
                self.bind()
