"""Read-only source excerpts and review cues for active faults awaiting extraction."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import re
import sys


ROOT = Path(__file__).resolve().parents[1]
PATHS = (
    "cause.behavior", "effect.detail", "original.mechanism", "original.trigger_surface",
    "original.behavior", "original.signature", "original.repro", "mitigation.detect",
    "mitigation.fix",
)
EMPTY = {"", "待定", "n/a", "不适用", "源文档未给出该字段"}


def fields(y: dict) -> dict[str, str]:
    """Keep field order and verbatim text, including qualified placeholders."""
    result = {}
    for path in PATHS:
        section, key = path.split(".")
        block = y.get(section)
        text = block.get(key) if isinstance(block, dict) else None
        if isinstance(text, str) and text.strip().rstrip("。.").casefold() not in EMPTY:
            result[path] = text
    return result


def flags(y: dict) -> list[str]:
    """Flag wording for review, without certifying a cause, remedy or release."""
    raw = fields(y)
    cues = []
    if "cause.behavior" not in raw:
        cues.append("原因栏缺失或待定")
    if "effect.detail" not in raw:
        cues.append("影响详情缺失或待定")
    if (y.get("labels") or {}).get("confidence") == "speculative":
        cues.append("编目标为推测")
    elif any(re.search(r"疑似|推测(?!解码|采样)|尚未证实|(?<![不尽])可能|原因未明|根因尚未", value)
             for path, value in raw.items() if not path.startswith("mitigation.")):
        cues.append("原文含不确定措辞，需核对证据范围")

    if raw.get("mitigation.detect", "").lstrip().startswith("待定"):
        cues.append("检测说明含待定项，需核对适用条件")
    fix = raw.get("mitigation.fix", "")
    if re.search(r"^\s*待定|未合[入并]|未核实|未发布|建议|规避|\bopen\b", fix, re.I):
        cues.append("处置说明不能直接视为已修复")
        notes = (y.get("original") or {}).get("notes") or []
        if isinstance(notes, str):
            notes = [notes]
        if any(re.search(r"已合[入并]|已修复|merged=True", s, re.I)
               for s in notes if isinstance(s, str)):
            cues.append("回访提及合入或修复，需按日期核对状态")
    return cues


def audit(entries, *, details=False):
    """Count source fields, not confirmed fixes or causally supported edges."""
    by_repo, present, cues = Counter(), Counter(), Counter()
    rows = []
    for y in entries:
        raw = fields(y)
        warnings = flags(y)
        by_repo[y["id"].split("-")[0]] += 1
        present.update(raw.keys())
        cues.update(warnings)
        if details:
            rows.append({"id": y["id"], "missing": [k for k in PATHS if k not in raw],
                         "flags": warnings})
    total = sum(by_repo.values())
    report = {"pending": total, "by_repo": dict(by_repo),
              "fields": {k: {"present": present[k], "missing": total - present[k]} for k in PATHS},
              "flags": dict(cues)}
    if details:
        report["rows"] = rows
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--details", action="store_true", help="include missing fields and cues by ID")
    args = parser.parse_args()
    if __package__ in (None, ""):
        sys.path.insert(0, str(ROOT))
    from topology.lifecycle import pending_ids, read_source

    entries = (read_source(key)[0] for key in sorted(pending_ids()))
    print(json.dumps(audit(entries, details=args.details), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
