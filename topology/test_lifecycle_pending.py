"""The raw preview must never rewrite evidence or mint a propagation chain."""
import copy
import unittest

from topology.lifecycle_pending import audit, fields, flags


class PendingTests(unittest.TestCase):
    def test_preserves_exact_text_and_qualified_placeholders(self):
        y = {
            "mitigation": {"fix": "待定（提供临时规避，尚未合入）", "detect": "N/A"},
            "original": {"trigger_surface": "仅在启用缓存时有效", "behavior": "源文档未给出该字段。",
                         "signature": "  计算结果正常。\n仅在第二轮偏离。  ", "repro": "不适用。"},
            "effect": {"detail": "未观察到崩溃", "objects": ["模型权重", "输出内容"]},
            "cause": {"behavior": " 待定 "},
        }
        before = copy.deepcopy(y)
        raw = fields(y)
        self.assertEqual(list(raw), ["effect.detail", "original.trigger_surface",
                                     "original.signature", "mitigation.fix"])
        self.assertEqual(raw["original.signature"], y["original"]["signature"])
        self.assertEqual(raw["mitigation.fix"], y["mitigation"]["fix"])
        self.assertIn("处置说明不能直接视为已修复", flags(y))
        self.assertEqual(y, before)

    def test_no_inference_from_tags_or_empty_fields(self):
        y = {"cause": {"objects": [{"subsystem": "算子/内核"}]},
             "effect": {"detail": None}, "original": {"mechanism": "  ", "repro": []},
             "mitigation": None, "labels": {"confidence": "speculative"}}
        self.assertEqual(fields(y), {})
        self.assertIn("编目标为推测", flags(y))

    def test_later_notes_do_not_replace_original_status(self):
        y = {"cause": {"behavior": "疑似共享缓冲被重用"}, "effect": {"detail": "输出间歇异常"},
             "mitigation": {"fix": "PR open，发布未核实"},
             "original": {"notes": ["回访发现 PR 已合入，版本未知"]}}
        self.assertIn("回访提及合入或修复，需按日期核对状态", flags(y))
        self.assertIn("原文含不确定措辞，需核对证据范围", flags(y))
        self.assertEqual(fields(y)["mitigation.fix"], "PR open，发布未核实")

    def test_decoding_name_is_not_an_uncertainty_marker(self):
        y = {"cause": {"behavior": "开启推测解码"}, "effect": {"detail": "生成结果变化"}}
        self.assertEqual(flags(y), [])
        y["effect"]["detail"] = "可能影响生成结果"
        self.assertIn("原文含不确定措辞，需核对证据范围", flags(y))

    def test_audit_counts_present_fields_not_successful_repairs(self):
        report = audit(iter([{"id": "INF-0001", "mitigation": {"fix": "待定（暂时规避）"}},
                             {"id": "TRN-0001", "mitigation": {"fix": "待定"}}]), details=True)
        self.assertEqual(report["pending"], 2)
        self.assertEqual(report["by_repo"], {"INF": 1, "TRN": 1})
        self.assertEqual(report["fields"]["mitigation.fix"], {"present": 1, "missing": 1})
        self.assertNotIn("mitigation.fix", report["rows"][0]["missing"])
        self.assertIn("mitigation.fix", report["rows"][1]["missing"])
        self.assertEqual(audit([])["pending"], 0)


if __name__ == "__main__":
    unittest.main()
