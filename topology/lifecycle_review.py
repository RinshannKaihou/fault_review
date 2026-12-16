"""Read-only review cues for bound lifecycle candidates. A clean report is not approval."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import sys


UNCERTAIN = re.compile(
    r"(?<![不尽])可能|疑似|推测(?!\s*(?:解码|采样|生成|推理))|猜测|怀疑|或许|"
    r"预期(?:会|导致|造成|引发|出现)|尚未证实|未经验证|根因未明|\b(?:may|might|suspected)\b", re.I)
UNCONFIRMED = re.compile(
    r"未(?:被|确认|正式)?(?:合入|合并|修复|落地)|待合[入并]|(?:未|无)(?:给出?|提供|见)?修复|"
    r"建议|拟修复|待验证|尚无补丁|\b(?:open|proposed|unmerged|not merged)\b|merged\s*=\s*false", re.I)
WORKAROUND = re.compile(r"规避|绕过|临时(?:方案|措施)|变通|权宜|workaround", re.I)
FIX = re.compile(r"修复|修正|已合[入并]|补丁|\b(?:merge[ds]?|fix(?:ed|es)?)\b", re.I)
DETECT = re.compile(r"检[测查]|复核|判定|比[较对]|对[照比]|断言|监[控测]|度量|统计|记录|阈值|捕获|识别|告警")
PLACEHOLDER = re.compile(r"^\s*(?:待定|不适用|源文档未给出该字段|N/A\b|TBD\b)", re.I)


def _source(y, path):
    section, key = path.split(".")
    return y[section][key]


def _context(text, quote, *, action):
    """Include nearby qualifiers without borrowing uncertainty from later outcomes."""
    before, _, after = text.partition(quote)
    if action:
        return before[-45:] + quote + after[:45]
    return re.split(r"[。！？；，\n]", before)[-1][-24:] + quote


def concerns(g: dict, y: dict) -> list[str]:
    """Heuristics for human review after lifecycle.bind. Never modify or accept a graph."""
    cues = []
    limit = g["limit"].strip().rstrip("。.")
    if len(limit) < 6 or re.fullmatch(r"无(?:其他|更多|特殊)?(?:限制|说明|信息|适用条件)|待定|暂无更多信息", limit):
        cues.append("limit 缺少具体条件或未验证范围")
    for i, (_, label) in enumerate(g["nodes"]):
        title = label.strip().rstrip("。.")
        if len(title) < 2 or re.fullmatch(
                r"待定|未知|N/A|TBD|节点\s*\d*|原因|触发|影响|结果|故障|异常|检测|修复|规避|问题|表现", title, re.I):
            cues.append(f"节点 {i} 标题缺少具体状态或动作")
    verbs = {e[2] for e in g["edges"]}
    if ((y.get("labels") or {}).get("confidence") == "speculative"
            and "可能" not in verbs and verbs & {"触发", "导致", "表现"}):
        cues.append("编目标为推测，图中未区分可能关系")

    for a, b, verb, *refs in g["edges"]:
        edge = f"边 {a}→{b}（{verb}）"
        paths, quotes = refs[::2], refs[1::2]
        quoted = "\n".join(dict.fromkeys(q.strip() for q in quotes))
        sources = [_source(y, p) for p in paths]
        action = verb in {"修复", "规避", "检测"}
        context = "\n".join(_context(s, q, action=action) for s, q in zip(sources, quotes))
        target = g["nodes"][b][1]
        if len(re.sub(r"\s", "", quoted)) < 12:
            cues.append(edge + " 引文过短，核对能否同时支持两端")
        if any(PLACEHOLDER.match(text) for text in sources + quotes):
            cues.append(edge + " 引用含待定或缺失说明，核对限定条件")
        if verb in {"触发", "导致", "表现"} and UNCERTAIN.search(context + "\n" + target):
            cues.append(edge + " 原文或终点含推测措辞，核对是否应标可能")
        elif verb == "修复":
            if WORKAROUND.search(context + "\n" + target):
                cues.append(edge + " 可能将规避措施写成修复")
            if UNCONFIRMED.search(context):
                cues.append(edge + " 有未合入或建议性措辞，核对修复状态")
            elif not FIX.search(quoted):
                cues.append(edge + " 引文缺少明确修复依据")
        elif verb == "检测":
            if (("mitigation.detect" not in paths and not DETECT.search(quoted))
                    or re.search(r"(?:无法|不能|缺乏|无可用|未提供)检[测查]", context)):
                cues.append(edge + " 核对引文是否给出可用的检测方法")
        elif verb == "规避" and not (WORKAROUND.search(quoted) or "mitigation.fix" in paths
                                   or re.search(r"消除|恢复|复原|正常|降到|可避免|均得", quoted)):
            cues.append(edge + " 引文缺少明确规避依据")
    return cues


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ids", nargs="*", metavar="ID", help="defaults to all local candidate files")
    args = parser.parse_args(argv)
    if __package__ in (None, ""):
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from topology import lifecycle, lifecycle_batch as batch

    keys = args.ids or sorted(p.stem for p in lifecycle.CANDIDATES.glob("*.json"))
    model = lifecycle.ontology()
    rows = []
    for key in dict.fromkeys(keys):
        try:
            row = json.loads(batch.candidate_path(key).read_text(encoding="utf8"))
            batch.validate(key, row, model)
            source = batch.source_for(key, row["sha256"])
            cues = concerns(row["graph"], source)
            rows.append({"id": key, "model": row["model"], "concerns": cues})
        except (*batch.INVALID, OSError) as exc:
            rows.append({"id": key, "error": str(exc)[:250]})
    invalid = sum("error" in r for r in rows)
    print(json.dumps({"total": len(rows), "flagged": sum(bool(r.get("concerns")) for r in rows),
                      "invalid": invalid, "rows": rows}, ensure_ascii=False, indent=2))
    return int(invalid > 0)


if __name__ == "__main__":
    sys.exit(main())
