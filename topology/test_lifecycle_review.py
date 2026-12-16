"""The review pass reports cues without editing candidates or publishing them."""
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from topology import lifecycle, lifecycle_review as review


KEY = "TRN-9876"
FACT = "样本边界没有隔离，监督范围异常扩大。"


def example(verb="导致", source=FACT, quote=None, path="cause.behavior"):
    y = {"id": KEY, "title": "样本相互干扰", "slug": "sample", "status": "active", "kind": "故障",
         "cause": {"objects": [], "behavior": FACT}, "effect": {"objects": [], "detail": "监督范围异常扩大"},
         "labels": {"confidence": "documented"}}
    section, field = path.split(".")
    y.setdefault(section, {})[field] = source
    g = {"id": KEY, "nodes": [["batch", "样本边界没有隔离"], ["loss", "监督范围异常扩大"]],
         "edges": [[0, 1, verb, path, quote or source]], "limit": "未确认训练效果的变化。"}
    return g, y


class ConcernTests(unittest.TestCase):
    def cues(self, g, y):
        lifecycle.bind(g, y, lifecycle.ontology())
        return "\n".join(review.concerns(g, y))

    def test_uncertainty_can_be_cut_from_quote(self):
        g, y = example(source="报告者推测" + FACT, quote=FACT)
        self.assertIn("边 0→1", self.cues(g, y))
        g["edges"][0][2] = "可能"
        self.assertFalse(self.cues(g, y))
        g, y = example()
        y["labels"]["confidence"] = "speculative"
        self.assertIn("编目标为推测", self.cues(g, y))

    def test_decoding_and_unrelated_outcomes_are_not_hedges(self):
        text = "开启推测解码时，缓存状态出现偏差。"
        g, y = example(source=text + "输出可能退化。", quote=text)
        g["nodes"] = [["config", "开启推测解码"], ["kv", "缓存状态出现偏差"]]
        self.assertFalse(self.cues(g, y))

    def test_fix_requires_more_than_a_workaround_or_an_open_pr(self):
        quote = "关闭该配置使训练指标恢复正常"
        g, y = example("修复", "临时规避：" + quote + "。修复 PR 未合入。", quote, "mitigation.fix")
        g["nodes"][1] = ["config", "关闭该配置"]
        self.assertIn("规避", self.cues(g, y))
        self.assertIn("未合入", self.cues(g, y))
        g["edges"][0][2] = "规避"
        self.assertFalse(self.cues(g, y))
        g, y = example("修复", "修复已合入，改为按样本边界隔离掩码。", path="original.behavior")
        g["nodes"][1] = ["batch", "按样本边界隔离掩码"]
        self.assertFalse(self.cues(g, y))

    def test_action_cannot_rely_on_symptom_alone(self):
        for verb in ("修复", "规避", "检测"):
            with self.subTest(verb=verb):
                self.assertIn(verb, self.cues(*example(verb)))
        method = "固定顺序重放两份样本并对比掩码。"
        g, y = example("检测", "待定（" + method + "）", method, "mitigation.detect")
        self.assertIn("待定", self.cues(g, y))
        y["mitigation"]["detect"] = method
        self.assertFalse(self.cues(g, y))

    def test_missing_detail_and_short_evidence(self):
        g, y = example(quote="监督范围异常扩大")
        g["nodes"][0][1] = "原因"
        g["limit"] = "无"
        cues = self.cues(g, y)
        for term in ("引文过短", "节点 0", "limit"):
            self.assertIn(term, cues)
        g["edges"][0].extend(["cause.behavior", "样本边界没有隔离"])
        self.assertNotIn("引文过短", self.cues(g, y))


class ReviewCliTests(unittest.TestCase):
    def run_cli(self, *ids, code=0):
        out = io.StringIO()
        with redirect_stdout(out):
            self.assertEqual(review.main(ids), code)
        return json.loads(out.getvalue())

    def test_all_selected_invalid_and_stale_candidates_are_read_only(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            candidates = root / "data" / "lifecycle" / "candidates"
            with patch.multiple(lifecycle, ROOT=root, CAT=root / "catalogs", CANDIDATES=candidates,
                                PROMOTED=root / "approved"):
                g, y = example(source="疑似" + FACT)
                path = lifecycle.entry_path(KEY)
                path.parent.mkdir(parents=True)
                path.write_text(json.dumps(y), encoding="utf8")
                row = {"id": KEY, "graph": g, "sha256": lifecycle.read_source(KEY)[1], "model": "test"}
                candidates.mkdir(parents=True)
                candidate = candidates / f"{KEY}.json"
                candidate.write_text(json.dumps(row), encoding="utf8")
                (candidates / "INF-9998.json").write_text("{", encoding="utf8")
                report = self.run_cli(code=1)
                self.assertEqual((report["total"], report["invalid"], report["flagged"]), (2, 1, 1))
                selected = self.run_cli(KEY)
                self.assertEqual(selected["total"], 1)
                self.assertTrue(selected["rows"][0]["concerns"])
                path.write_text(json.dumps(y) + "\n", encoding="utf8")
                self.assertEqual(self.run_cli(KEY, code=1)["invalid"], 1)
                self.assertEqual(candidate.read_text(encoding="utf8"), json.dumps(row))
                self.assertFalse(lifecycle.PROMOTED.exists())
