#!/usr/bin/env python3
"""Build the live-panel config for the fault-catalog daily loop shown in README.

  python3 build_daily_loop.py terminal-dark daily-loop-dark.json
  python3 build_daily_loop.py light-pastel  daily-loop-light.json
Render and encode with render_daily_loop.py (2x pixel density; the skill's render.py alone gives a blurry README image).
Numbers on screen: active entry counts from catalogs/SOURCES.txt, active pattern count from catalogs/*/patterns/*.yaml,
and recent daily scan additions from the two catalog repos (2026-11-26..12-02).
"""
import json
import re
import sys
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]


def load_catalog_stats():
    """Read live active entry counts, snapshot date, and active pattern count from catalogs/."""
    inf_n, trn_n, dates = 2600, 813, []
    sources_path = REPO_ROOT / "catalogs" / "SOURCES.txt"
    if sources_path.is_file():
        for line in sources_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            m_ent = re.search(r"\bentries=(\d+)\b", line)
            m_dt = re.search(r"\b(\d{4}-\d{2}-\d{2})T", line)
            if m_dt:
                dates.append(m_dt.group(1))
            if line.startswith("inference_error_review") and m_ent:
                inf_n = int(m_ent.group(1))
            elif line.startswith("training_error_review") and m_ent:
                trn_n = int(m_ent.group(1))
    pat_n = 0
    for repo in ("inference", "training"):
        pdir = REPO_ROOT / "catalogs" / repo / "patterns"
        if pdir.is_dir():
            for p in pdir.iterdir():
                if p.suffix != ".yaml":
                    continue
                doc = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
                if doc.get("status") not in ("merged", "retired") and doc.get("members"):
                    pat_n += 1
    snap_date = max(dates) if dates else "2026-12-02"
    return inf_n, trn_n, pat_n, snap_date


theme = sys.argv[1] if len(sys.argv) > 1 else "terminal-dark"
out = sys.argv[2] if len(sys.argv) > 2 else "config.json"
inf_n, trn_n, pat_n, snap_date = load_catalog_stats()

N = lambda id, row, col, **k: dict(id=id, row=row, col=col, **k)
nodes = [
    # row 0: trigger, legend, status
    N("cron", 0, 0, type="trigger", hue="cyan", icon="timer", label="hermes cron", en="UTC",
      desc=["推理 23:00 · 训练 00:30", "审计 02:00 · 同步 03:30"]),
    N("legend", 0, 1, span=2, type="legend",
      items=[{"style": "solid", "text": "前进"}, {"style": "dashed", "text": "回环 · 复议/返工"},
             {"style": "dot", "text": "当前进度"}]),
    N("status", 0, 3, span=2, type="note", label="", desc=[], icon="refresh-cw"),
    # rows 1-2: scan agent (Git precheck + NPU/GH/arXiv + RAG semantic triage + Tier-1 rework)
    N("precheck", 1, 0, group="scan", type="diamond", label="Git 干净？", en="precheck"),
    N("search", 1, 1, group="scan", icon="eye", label="采集搜索", en="Search",
      desc=["GitHub · arXiv · NPU", "近 7 日 + 回访旧源"]),
    N("triage", 1, 2, group="scan", icon="bug", label="语义查重", en="Triage",
      desc=["规范 URL + fault-rag", "排查同机制 · 负结果"]),
    N("cross", 1, 3, group="scan", icon="refresh-cw", label="归属关联", en="Cross",
      desc=["训推分域 · 同族 var", "同机制标 cross 边"]),
    N("record", 1, 4, group="scan", icon="ticket", label="写入 + 返工", en="Record",
      desc=["catalog_tool 读写", "pending · 核销返工单"]),
    N("blocked", 2, 0, group="scan", icon="bell", label="停扫报告", en="Blocked",
      desc=["不 pull/reset/强推", "等人工整理"]),
    N("scannote", 2, 1, group="scan", type="note", icon="info", label="",
      desc=["校验不过 → 重交 ≤3 次", "质检瑕疵 → 次日返工"]),
    N("report", 2, 2, group="scan", icon="git-pull-request", label="日报 + 推送", en="Push",
      desc=["commit · SHA 核验", "推进采集消费水位"]),
    N("valid", 2, 3, group="scan", type="diamond", label="校验通过？", en="validate"),
    # rows 3-4: audit script (02:00 UTC, no agent)
    N("judges", 3, 3, group="audit", icon="bot", label="三评委盲审", en="Judge×3",
      desc=["分类 + 忠实度", "空票重试一次"]),
    N("decided", 3, 2, group="audit", type="diamond", label="全票一致？", en="unanimous?"),
    N("fixer", 3, 1, group="audit", icon="shield-check", label="改写 + 双验", en="Fix",
      desc=["失实文本才改写", "两验证都过才留"]),
    N("apply", 3, 0, group="audit", icon="git-merge", label="定稿合入", en="Merge",
      desc=["active · 模式归族", "反向 cross · push"]),
    N("panel", 4, 2, group="audit", icon="message-square", label="六票复议", en="Panel×6",
      desc=["≥4 有效票 · ≥2/3", "不足则保留原值"]),
    N("growth", 4, 3, span=2, group="audit", type="note", icon="info",
      label=f"编目 {inf_n} + {trn_n} 条 · 模式 {pat_n}",
      desc=["近期日增（11-26~12-02）：推理 +13~18 · 训练 +3~9"]),
    # rows 5-6: automated gated RAG sync & 3-tier closed loop (03:30 UTC, no agent)
    N("mergenote", 5, 0, span=2, group="merge", type="note", icon="hand",
      label="人仅裁决异常工单 · 无冲突自动上线",
      desc=["单条挤占 · 疑似重复 · 滞留待审 → pending_human"]),
    N("quarantine", 5, 2, group="merge", icon="shield-check", label="单条自动隔离", en="Isolate",
      desc=["剥离挤占条目重验放行", "挂起人工裁决工单"]),
    N("gate", 5, 3, group="merge", type="diamond", label="四道门禁？", en="CLI·Web·拓扑"),
    N("sync", 5, 4, group="merge", icon="refresh-cw", label="隔离同步", en="Sync",
      desc=["rag_auto_sync.py", "跳过 pending · reindex"]),
    N("release", 6, 0, group="merge", type="output", icon="bot", label="上线检索", en="Release",
      desc=["CLI + Pages + 因果图", "供人 / agent 实时引用"]),
    N("publish", 6, 1, group="merge", icon="git-pull-request", label="原子发布", en="Publish",
      desc=["commit · push main", "data/ 原子切换"]),
    N("qa", 6, 3, group="merge", icon="eye", label="盲测 + 拓扑质检", en="QA",
      desc=["口语盲测 Top-10", "近邻漏边 · 因果逆序"]),
    N("rework", 6, 4, group="merge", icon="ticket", label="Tier-1 返工单", en="Rework",
      desc=["弱检索 · 漏边 · 逆序", "写 todo 交次日回访"]),
]
E = lambda a, b, **k: dict({"from": a, "to": b}, **k)
edges = [
    E("cron", "precheck", fromSide="bottom", toSide="top"),
    E("precheck", "search", kind="yes", label="Yes"),
    E("precheck", "blocked", kind="no", dashed=False, fromSide="bottom", toSide="top"),
    E("search", "triage"),
    E("triage", "cross"),
    E("cross", "record"),
    E("record", "valid", fromSide="bottom", toSide="top"),
    E("valid", "record", kind="no", label="No · 重交", fromSide="right", toSide="bottom"),
    E("valid", "report", kind="yes", label="Yes"),
    E("report", "judges", fromSide="bottom", toSide="top"),
    E("judges", "decided"),
    E("decided", "fixer", kind="yes", label="Yes"),
    E("decided", "panel", kind="no", dashed=True, fromSide="bottom", toSide="top"),
    E("panel", "fixer", fromSide="left", toSide="bottom"),
    E("fixer", "apply"),
    E("apply", "sync", fromSide="bottom", toSide="top"),
    E("sync", "gate"),
    E("gate", "qa", kind="yes", fromSide="bottom", toSide="top"),
    E("gate", "quarantine", kind="no", label="冲突", dashed=True),
    E("quarantine", "qa", dashed=True, fromSide="bottom", toSide="left"),
    E("qa", "rework", kind="no", dashed=True),
    E("rework", "record", kind="back", label="Tier-1 返工 · 次日回访", lane="right", fromSide="right", toSide="right"),
    E("qa", "publish"),
    E("publish", "release"),
    E("release", "cron", kind="back", label="次日再来 · next day", lane="left", fromSide="left", toSide="left"),
]
walk = [
    "cron", "precheck", "search", "triage", "cross", "record", "valid", "record", "valid", "report",
    "judges", "decided", "fixer", "apply",
    "sync", "gate", "qa", "rework",
    "record", "valid", "report",
    "judges", "decided", "panel", "fixer", "apply",
    "sync", "gate", "quarantine", "qa", "publish", "release",
    "cron",
]

view = {
    "type": "view", "kind": "loop",
    "title": "故障模式库 · 每日自主增长 Loop",
    "subtitle": "推理 / 训练两库 · 每夜扫描 → 盲审定稿 → 03:30 门禁同步 + 返工闭环 · 人仅裁决异常工单",
    "period": 48, "cols": 5, "font": "sans",
    "status": {"node": "status", "round": "每日 · 无人值守", "step": "当前 · {label}"},
    "groups": [
        {"id": "scan", "label": "① 每日扫描 · 采集 + 记录", "sub": "前置采集 + 扫描 agent", "hue": "blue"},
        {"id": "audit", "label": "② 每日审计 · 02:00 UTC", "sub": "脚本 · 无 agent", "hue": "amber"},
        {"id": "merge", "label": "③ 自动门禁同步 · 03:30 UTC", "sub": "脚本 · 隔离 worktree · 分级闭环", "hue": "green"},
    ],
    "nodes": nodes, "edges": edges, "walks": [walk],
    # one moving dot only: the token, in step with the status dots. tokenOnly is applied by render_daily_loop.py
    # (it drops the view's resident and background flow dots); the unpatched view ignores the key.
    "motion": "walk", "tokenOnly": True,
}
cfg = {
    "meta": {"title": "fault-rag daily loop", "lang": "zh"},
    "canvas": {"width": 1344, "height": 1050, "duration": 48, "fps": 24},
    "theme": {"preset": theme, "titleFont": "smiley"},
    "titlebar": {"text": "~/fault_review/daily-loop — live-panel"},
    "credit": {
        "text": f"流程：daily_scan.prompt.md · catalog_audit.py · rag_auto_sync.py · audit_topology.py · 数字：SOURCES.txt（{snap_date}）· 节奏为示意",
        "c": "muted", "x": 16, "w": 1312, "align": "left",
    },
    "elements": [view],
}
Path(out).parent.mkdir(parents=True, exist_ok=True)
json.dump(cfg, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print(out)
