"""Run from fault_review with python3 -B -m unittest topology.test_lifecycle_basic."""
from copy import deepcopy
import json
from pathlib import Path
import unittest

from topology import lifecycle_basic as basic


EMPTY = {"field": "", "text": "", "objects": [], "modules": []}


class ProjectionTests(unittest.TestCase):
    def test_prefers_full_primary_text_and_keeps_parallel_objects(self):
        mechanism = "  待定：可能是通信时序问题。\n还未复现。\n"
        effect = "未知权重名可能被忽略。" * 40
        source = {
            "cause": {"behavior": mechanism, "objects": [
                {"subsystem": "集合通信", "component": "P2P"},
                {"subsystem": "算子/内核"},
                {"subsystem": "运行时/执行"},
                {"subsystem": "集合通信", "component": "RDMA"},
            ]},
            "effect": {"detail": effect, "objects": ["梯度", "待定", "测试判定", "梯度"]},
            "original": {"mechanism": "旧说明", "behavior": "旧现象"},
        }
        saved = deepcopy(source)
        self.assertEqual(basic.project(source), {
            "cause": {"field": "cause.behavior", "text": mechanism,
                      "objects": ["集合通信", "算子/内核", "运行时/执行", "集合通信"],
                      "modules": ["runtime", "kernel"]},
            "effect": {"field": "effect.detail", "text": effect,
                       "objects": ["梯度", "待定", "测试判定", "梯度"],
                       "modules": ["grad", "gate"]},
            "complete": True,
        })
        self.assertEqual(source, saved)

    def test_fallback_uses_original_text_and_normalized_objects(self):
        for placeholder in (None, "  ", " 待定 ", "未知。", "N/A", "源文档未给出该字段"):
            with self.subTest(placeholder=placeholder):
                result = basic.project({
                    "cause": {"behavior": placeholder, "objects": [{"subsystem": "KV缓存"}]},
                    "effect": {"detail": placeholder, "objects": ["输出内容", "KV状态"]},
                    "original": {"mechanism": " 条目失效\n", "behavior": "旧状态复用"},
                })
                self.assertEqual(result, {
                    "cause": {"field": "original.mechanism", "text": " 条目失效\n",
                              "objects": ["KV缓存"], "modules": ["kv"]},
                    "effect": {"field": "original.behavior", "text": "旧状态复用",
                               "objects": ["输出内容", "KV状态"], "modules": ["output", "kv"]},
                    "complete": True,
                })

    def test_missing_description_is_empty_even_if_labels_or_trigger_exist(self):
        result = basic.project({
            "cause": {"behavior": "待定", "objects": [{"subsystem": "分词/模板"}]},
            "effect": {"detail": "输出重复", "objects": ["输出内容"]},
            "original": {"mechanism": "N/A", "trigger_surface": "分词器"},
        })
        self.assertEqual(result["cause"], EMPTY)
        self.assertEqual(result["effect"]["text"], "输出重复")
        self.assertFalse(result["complete"])
        self.assertEqual(basic.project({}), {"cause": EMPTY, "effect": EMPTY, "complete": False})
        other = basic.project({"original": {"mechanism": "原因已知"}, "effect": None})
        self.assertEqual(other["effect"], EMPTY)
        self.assertEqual(other["cause"]["text"], "原因已知")
        self.assertFalse(other["complete"])

    def test_no_guess_from_text_stage_ambiguous_or_unrecognized_objects(self):
        causes = ["RL训练回路", "权重/检查点", "观测/评测", "待定", "未知", "非标准量化"]
        effects = ["数值结果", "性能/资源", "输出分布", "训练信号", "模型权重", "新对象"]
        result = basic.project({
            "labels": {"stage": "RL"},
            "cause": {"behavior": "模型前向时出现量化问题",
                      "objects": [{"subsystem": item, "component": "KV缓存"} for item in causes]},
            "effect": {"detail": "可能影响测试判定", "objects": effects},
        })
        self.assertTrue(result["complete"])
        for side, labels in (("cause", causes), ("effect", effects)):
            self.assertEqual(result[side]["objects"], labels)
            self.assertEqual(result[side]["modules"], [])

    def test_malformed_objects_do_not_leak_between_sides(self):
        for left, right in ((["KV缓存", None, {}, {"subsystem": 1}], [{"subsystem": "梯度"}]),
                            (None, "梯度")):
            result = basic.project({"cause": {"objects": left, "behavior": "原因"},
                                    "effect": {"objects": right, "detail": "影响"}})
            self.assertTrue(result["complete"])
            for side in ("cause", "effect"):
                self.assertEqual(result[side]["objects"], [])
                self.assertEqual(result[side]["modules"], [])

    def test_all_mappings_reference_known_ontology_modules(self):
        path = Path(__file__).resolve().parents[1] / "docs/lifecycle-graph/ontology.json"
        groups = json.loads(path.read_text(encoding="utf8"))["groups"]
        valid = {code for group in groups for code in group["modules"]}
        for mapping in (basic._CAUSE_MODULES, basic._EFFECT_MODULES):
            self.assertFalse(set(mapping.values()) - valid)


if __name__ == "__main__":
    unittest.main()
