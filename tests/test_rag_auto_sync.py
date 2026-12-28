#!/usr/bin/env python3
"""Unit tests for scripts/rag_auto_sync.py (staging, quarantine, feedback loop, topology QA)."""

from __future__ import annotations

import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import Mock, patch

import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import rag_auto_sync as RAS  # noqa: E402
from eval.run_eval import load_fix_list  # noqa: E402


def _init_git_repo(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "-C", str(path), "init", "-q"], check=True)
    subprocess.run(["git", "-C", str(path), "config", "user.email", "test@local"], check=True)
    subprocess.run(["git", "-C", str(path), "config", "user.name", "Test"], check=True)


def _make_entry(eid: str, status: str = "active", effects: list[str] | None = None) -> dict:
    return {
        "id": eid,
        "slug": f"slug_{eid.lower().replace('-', '_')}",
        "title": f"Title {eid}",
        "kind": "故障",
        "status": status,
        "cause": {
            "objects": [{"subsystem": "算子/内核", "stack": "cann", "component": "aclnnTestOp"}],
            "behavior": "参数未校验直接传入核函数",
        },
        "effect": {
            "objects": effects or ["数值结果", "输出内容"],
            "detail": "输出静默错误",
            "visibility": "静默错误",
        },
        "labels": {"confidence": "documented", "discovered": "2026-11-26"},
        "evidence": [{"url": f"https://example.com/{eid}", "kind": "github_issue"}],
        "relations": [],
        "original": {"mechanism": "m", "behavior": "b", "source": "s"},
        "migration": {"scanned": "2026-11-26"},
    }


class RagAutoSyncTests(unittest.TestCase):
    def test_idle_index_refresh(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _init_git_repo(root)
            (root/'data').mkdir()
            (root/'fault_rag').mkdir()
            source = root/'fault_rag/index.py'
            source.write_text('old')
            (root/'catalogs').mkdir()
            (root/'catalogs/SOURCES.txt').touch()
            RAS.git(root, 'add', 'fault_rag', 'catalogs')
            RAS.git(root, 'commit', '-qm', 'base')
            (root/'catalog/entries').mkdir(parents=True)
            args = RAS.build_parser().parse_args(['sync', '--no-llm'])
            def idle():
                with patch.object(RAS, 'stage_catalogs', return_value={'excluded_pending': {'inference': [], 'training': []}}), \
                     patch.object(RAS, 'run_post_gate_qa', return_value={'tier2_items': []}):
                    return RAS._run_sync_locked(args, root, root, root, root)
            RAS.git(root, 'branch', '-M', 'main')
            RAS.git(root, 'remote', 'add', 'origin', str(root))
            RAS.git(root, 'fetch', '-q', 'origin', 'main')
            RAS.git(root, 'branch', '-u', 'origin/main')
            (root/'.git/info/exclude').write_text('/data/\n/catalog/\n')
            with patch.object(RAS, 'run_worktree_gates', return_value={'passed': False, 'failures': ['test']}) as gates:
                self.assertEqual(idle(), 1)
                gates.assert_called_once()
                def build(wt, lexical_only=False):
                    for name in ('entries.jsonl', 'bm25.pkl', 'embeddings.npy', 'meta.json'):
                        (wt/'data'/name).write_text('{}')
                    return {'passed': True}
                gates.side_effect = build
                self.assertEqual(idle(), 0)
                self.assertEqual(idle(), 0)
                self.assertEqual(gates.call_count, 2)
                source.write_text('new')
                RAS.git(root, 'commit', '-qam', 'change indexer')
                self.assertEqual(idle(), 0)
                self.assertEqual(gates.call_count, 3)

    def test_cli_restart_pins_fast_forward_head(self):
        with tempfile.TemporaryDirectory() as tmp:
            remote, root = Path(tmp)/'remote', Path(tmp)/'local'
            _init_git_repo(remote)
            RAS.git(remote, 'branch', '-M', 'main')
            script = remote/'scripts/rag_auto_sync.py'
            script.parent.mkdir()
            shutil.copy2(ROOT/'scripts/rag_auto_sync.py', script)
            (remote/'.gitignore').write_text('/data/\n')
            RAS.git(remote, 'add', '.')
            RAS.git(remote, 'commit', '-qm', 'base')
            RAS.git(remote, 'clone', '-q', str(remote), str(root))
            script.write_text(script.read_text().replace(
                '    raise SystemExit(main())',
                '    print("restarted:", os.getenv("FAULT_RAG_FF_EXPECTED_HEAD"))\n    raise SystemExit(main())'))
            RAS.git(remote, 'commit', '-qam', 'update')
            expected = RAS.git(remote, 'rev-parse', 'HEAD').stdout.strip()

            def cli(**env):
                return subprocess.run([sys.executable, 'scripts/rag_auto_sync.py', 'sync',
                                       '--src-inference', 'missing', '--src-training', 'missing'],
                                      cwd=root, env={**os.environ, **env}, text=True,
                                      capture_output=True, timeout=15)

            result = cli()
            self.assertIn('无法读取上游', result.stdout, result.stderr)
            self.assertIn('restarted: ' + expected, result.stdout)
            RAS.git(remote, 'commit', '--allow-empty', '-qm', 'concurrent update')
            restart = dict(FAULT_RAG_FF_RESTARTED='1', FAULT_RAG_FF_EXPECTED_HEAD=expected)
            result = cli(**restart)
            self.assertEqual(result.returncode, 1)
            self.assertEqual(RAS.git(root, 'rev-parse', 'HEAD').stdout.strip(), expected)
            # Another lock holder has already advanced local main to the new tip.
            RAS.git(root, 'fetch', '-q', 'origin')
            RAS.git(root, 'merge', '--ff-only', 'origin/main')
            result = cli(**restart)
            self.assertEqual(result.returncode, 1)
            self.assertIn('HEAD 已变化', result.stdout)
            self.assertNotIn('无法读取上游', result.stdout)

    def test_restart_rejects_both_refs_advancing_during_fetch(self):
        with tempfile.TemporaryDirectory() as tmp:
            remote, root = Path(tmp)/'remote', Path(tmp)/'local'
            git = RAS.git
            _init_git_repo(remote)
            git(remote, 'branch', '-M', 'main')
            git(remote, 'commit', '--allow-empty', '-qm', 'base')
            git(remote, 'clone', '-q', str(remote), str(root))
            expected = git(root, 'rev-parse', 'HEAD').stdout.strip()
            git(remote, 'commit', '--allow-empty', '-qm', 'concurrent update')

            def advance(repo, *cmd, **kwargs):
                result = git(repo, *cmd, **kwargs)
                if cmd[0] == 'fetch':
                    git(repo, 'merge', '--ff-only', 'origin/main')
                return result

            args = RAS.build_parser().parse_args(['sync'])
            with patch.dict(os.environ, FAULT_RAG_FF_RESTARTED='1', FAULT_RAG_FF_EXPECTED_HEAD=expected), \
                 patch.object(RAS, 'git', side_effect=advance), redirect_stdout(io.StringIO()) as out:
                self.assertEqual(RAS._run_sync_locked(args, root, root, root, root), 1)
            self.assertNotEqual(git(root, 'rev-parse', 'HEAD').stdout.strip(), expected)
            self.assertIn('HEAD 已变化', out.getvalue())

    def test_worktree_pins_dry_run_and_non_cli_fast_forward(self):
        with tempfile.TemporaryDirectory() as tmp:
            remote, root = Path(tmp)/'remote', Path(tmp)/'local'
            git = RAS.git
            _init_git_repo(remote)
            git(remote, 'branch', '-M', 'main')
            git(remote, 'commit', '--allow-empty', '-qm', 'base')
            git(remote, 'clone', '-q', str(remote), str(root))
            (root/'catalog/entries').mkdir(parents=True)
            git(remote, 'commit', '--allow-empty', '-qm', 'update')

            def check_base(repo, *cmd, **kwargs):
                if cmd[:2] == ('worktree', 'add'):
                    self.assertEqual(cmd[-1], expected)
                    raise StopIteration
                return git(repo, *cmd, **kwargs)

            for dry_run in (True, False):
                expected = git(root if dry_run else remote, 'rev-parse', 'HEAD').stdout.strip()
                args = RAS.build_parser().parse_args(['sync'])
                args.dry_run = dry_run
                with self.subTest(dry_run=dry_run), patch.object(RAS, 'git', side_effect=check_base), \
                     self.assertRaises(StopIteration):
                    RAS._run_sync_locked(args, root, root, root, root)

    def test_concurrent_catalog_changes_do_not_affect_staging_or_retry(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _init_git_repo(root)
            (root / 'catalog/entries').mkdir(parents=True)
            entry = Path('inference/entries/INF-0001.yaml')
            live = root / 'catalogs' / entry
            live.parent.mkdir(parents=True)
            live.write_text('pinned')
            RAS.git(root, 'add', 'catalogs')
            RAS.git(root, 'commit', '-qm', 'base')
            seen = []

            def stage(*, baseline_catalogs, dst_catalogs, **kwargs):
                live.write_text(f'concurrent-{len(seen)}')
                (dst_catalogs / entry).write_text('staged')
                seen.append((baseline_catalogs / entry).read_text())
                return {}

            def retry(stats, gate, wt, trial, *, negatives):
                self.assertEqual(negatives, {})
                trial(('training', 'TRN-9000'))
                raise StopIteration

            args = RAS.build_parser().parse_args(['sync', '--dry-run'])
            with (patch.object(RAS, 'stage_catalogs', stage),
                  patch.object(RAS, 'run_worktree_gates', return_value={'passed': False}),
                  patch.object(RAS, 'try_single_quarantine', retry), self.assertRaises(StopIteration)):
                RAS._run_sync_locked(args, root, root, root, root)
            self.assertEqual(seen, ['pinned', 'pinned'])

    def test_mixed_index_never_seeds_public_worktree(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = root / "data"
            data.mkdir()
            (data / "embeddings.npy").write_bytes(b"mixed")
            (data / "entries.jsonl").write_text('{"repo":"inference"}\n{"repo":"lab"}\n')
            RAS.prepare_worktree_links(root, root / "work")
            self.assertEqual(list((root / "work/data").iterdir()), [])
            (data / "entries.jsonl").write_text('{"repo":"training","links":[{"repo":"lab"}]}\n')
            (data / "meta.json").write_text('{"vector_seed":{}}')
            RAS.prepare_worktree_links(root, root / "work")
            self.assertEqual(list((root / "work/data").iterdir()), [])

    def test_full_build_reuses_only_verified_index(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _init_git_repo(root)
            RAS.git(root, 'branch', '-M', 'main')
            (root/'.gitignore').write_text('/data/\n/catalog/\n')
            (root/'catalogs/inference').mkdir(parents=True)
            (root/'catalogs/inference/base').touch()
            RAS.git(root, 'add', '.')
            RAS.git(root, 'commit', '-qm', 'base')
            RAS.git(root, 'remote', 'add', 'origin', str(root))
            RAS.git(root, 'fetch', '-q', 'origin', 'main')
            RAS.git(root, 'branch', '-u', 'origin/main')
            (root/'catalog/entries').mkdir(parents=True)
            data = root/'data'
            data.mkdir()
            original = {'entries.jsonl': '{"repo":"inference","id":"INF-9000"}\n',
                        'bm25.pkl': 'original', 'embeddings.npy': 'original',
                        'meta.json': '{"vector_seed":{"model":{"dense":"digest"}}}'}
            for name, content in original.items():
                (data/name).write_text(content)
            RAS.atomic_write_json(data/'.sync-index.json', RAS.index_stamp(root, root))

            class GateReached(Exception):
                pass

            for force in (False, True):
                for case in ('valid', 'damaged', 'entries.jsonl', 'embeddings.npy', 'meta.json'):
                    with self.subTest(force=force, case=case):
                        (data/'embeddings.npy').write_text('damaged' if case == 'damaged' else 'original')
                        copy2 = shutil.copy2

                        def racing_copy(src, dst):
                            if src == data/case:
                                src.write_text('concurrent')
                                copy2(src, dst)
                                src.write_text(original[case])
                                return dst
                            return copy2(src, dst)

                        args = RAS.build_parser().parse_args(['sync'] + (['--force'] if force else []))

                        def stage(dst_catalogs, **kwargs):
                            if not force:
                                (dst_catalogs/'inference/new.yaml').touch()
                            return {}

                        attempts = []

                        def gate(wt, lexical_only=False):
                            for name in ('embeddings.npy', 'entries.jsonl', 'meta.json'):
                                path = wt/'data'/name
                                if case == 'valid':
                                    self.assertEqual(path.read_text(), original[name], name)
                                else:
                                    self.assertFalse(path.exists(), name)
                            if len(attempts) == 2:
                                raise GateReached
                            (wt/'data/embeddings.npy').write_text('failed build')
                            (wt/'data/meta.json').write_text('failed build')
                            attempts.append(wt)
                            return {'passed': False}

                        def quarantine(stats, failed, wt, trial, *, negatives):
                            self.assertEqual(negatives, {})
                            trial(('inference', 'INF-001'))
                            trial(('inference', 'INF-002'))

                        with (patch.object(shutil, 'copy2', racing_copy),
                              patch.object(RAS, 'stage_catalogs', stage),
                              patch.object(RAS, 'try_single_quarantine', quarantine),
                              patch.object(RAS, 'run_worktree_gates', gate), self.assertRaises(GateReached)):
                            RAS._run_sync_locked(args, root, root, root, root)

    def test_sync_git_preflight(self):
        with tempfile.TemporaryDirectory() as tmp:
            remote, root = Path(tmp)/'remote', Path(tmp)/'local'
            _init_git_repo(remote)
            RAS.git(remote, 'checkout', '-qb', 'main')
            RAS.git(remote, 'commit', '--allow-empty', '-qm', 'base')
            RAS.git(remote, 'clone', '-q', str(remote), str(root))
            def sync():
                args = RAS.build_parser().parse_args(['sync'])
                with redirect_stdout(io.StringIO()) as out:
                    RAS._run_sync_locked(args, root, root, root, root)
                return out.getvalue()
            self.assertIn('无法读取上游', sync())
            RAS.git(root, 'branch', '--unset-upstream')
            self.assertIn('跟踪', sync())
            RAS.git(root, 'branch', '-u', 'origin/main')
            RAS.git(remote, 'commit', '--allow-empty', '-qm', 'next')
            dirty = root/'untracked'
            dirty.touch()
            self.assertIn('未提交', sync())
            dirty.unlink()
            self.assertIn('已安全快进', sync())
            self.assertEqual(RAS.git(root, 'rev-parse', 'HEAD').stdout,
                             RAS.git(remote, 'rev-parse', 'HEAD').stdout)
            RAS.git(root, 'checkout', '-qb', 'other')
            self.assertIn('非 main', sync())
            RAS.git(root, 'checkout', '-q', 'main')
            RAS.git(root, '-c', 'user.name=test', '-c', 'user.email=test@local',
                    'commit', '--allow-empty', '-qm', 'local')
            local = RAS.git(root, 'rev-parse', 'HEAD').stdout
            self.assertIn('未推送', sync())
            RAS.git(remote, 'commit', '--allow-empty', '-qm', 'diverge')
            self.assertIn('分叉', sync())
            self.assertEqual(local, RAS.git(root, 'rev-parse', 'HEAD').stdout)

    def test_stage_catalogs_skips_new_pending_and_preserves_baseline_reaudit(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            src_inf = base / "inference_error_review"
            src_tr = base / "training_error_review"
            base_cats = base / "baseline_catalogs"
            dst_cats = base / "dst_catalogs"

            for repo_dir, prefix in ((src_inf, "INF"), (src_tr, "TRN")):
                _init_git_repo(repo_dir)
                (repo_dir / "catalog" / "entries").mkdir(parents=True)
                (repo_dir / "catalog" / "patterns").mkdir(parents=True)
                (repo_dir / "catalog" / "rejected.md").write_text("# Rejected\n", encoding="utf-8")
                (repo_dir / "catalog" / "blindspots.md").write_text("# Blindspots\n", encoding="utf-8")
                if prefix == "INF":
                    (repo_dir / "FAULT_MASTER_REFERENCE.zh.md").write_text("# Master\n", encoding="utf-8")

            # Baseline has INF-0001 (active) and TRN-0001 (active)
            (base_cats / "inference" / "entries").mkdir(parents=True)
            (base_cats / "training" / "entries").mkdir(parents=True)
            (base_cats / "inference" / "patterns").mkdir(parents=True)
            (base_cats / "training" / "patterns").mkdir(parents=True)
            (base_cats / "inference" / "entries" / "INF-0001.yaml").write_text(
                yaml.safe_dump(_make_entry("INF-0001", status="active"), allow_unicode=True),
                encoding="utf-8",
            )
            (base_cats / "training" / "entries" / "TRN-0001.yaml").write_text(
                yaml.safe_dump(_make_entry("TRN-0001", status="active"), allow_unicode=True),
                encoding="utf-8",
            )

            # Upstream inference has:
            # - INF-0001 temporarily in pending_audit (reaudit) -> should preserve baseline active YAML!
            # - INF-0002 active (graduated) -> should sync!
            # - INF-0003 pending_audit (brand new held) -> should skip!
            # - INF-0004 active but quarantined -> should skip!
            for eid, st in (("INF-0001", "pending_audit"), ("INF-0002", "active"), ("INF-0003", "pending_audit"), ("INF-0004", "active")):
                (src_inf / "catalog" / "entries" / f"{eid}.yaml").write_text(
                    yaml.safe_dump(_make_entry(eid, status=st), allow_unicode=True),
                    encoding="utf-8",
                )
            (src_inf / "catalog" / "id_registry.tsv").write_text(
                "id\tslug\nINF-0001\ts1\nINF-0002\ts2\nINF-0003\ts3\nINF-0004\ts4\n",
                encoding="utf-8",
            )
            # Pattern with 1 active + 1 new pending -> keeps active member; pattern with only new pending -> dropped
            (src_inf / "catalog" / "patterns" / "PAT-INF-0001.yaml").write_text(
                yaml.safe_dump({"id": "PAT-INF-0001", "title": "P1", "members": ["INF-0002", "INF-0003"]}, allow_unicode=True),
                encoding="utf-8",
            )
            (src_inf / "catalog" / "patterns" / "PAT-INF-0002.yaml").write_text(
                yaml.safe_dump({"id": "PAT-INF-0002", "title": "P2", "members": ["INF-0003"]}, allow_unicode=True),
                encoding="utf-8",
            )

            (src_tr / "catalog" / "entries" / "TRN-0001.yaml").write_text(
                yaml.safe_dump(_make_entry("TRN-0001", status="active"), allow_unicode=True),
                encoding="utf-8",
            )
            (src_tr / "catalog" / "id_registry.tsv").write_text("id\tslug\nTRN-0001\ts1\n", encoding="utf-8")

            for repo_dir in (src_inf, src_tr):
                subprocess.run(["git", "-C", str(repo_dir), "add", "."], check=True)
                subprocess.run(["git", "-C", str(repo_dir), "commit", "-q", "-m", "init"], check=True)

            stats = RAS.stage_catalogs(
                src_inf=src_inf,
                src_tr=src_tr,
                baseline_catalogs=base_cats,
                dst_catalogs=dst_cats,
                quarantined={"inference": {"INF-0004"}, "training": set()},
            )

            self.assertEqual(stats["added_ids"]["inference"], ["INF-0002"])
            self.assertEqual(stats["preserved_baseline_pending"]["inference"], ["INF-0001"])
            self.assertEqual([x["id"] for x in stats["excluded_pending"]["inference"]], ["INF-0003"])
            self.assertEqual(stats["excluded_quarantined"]["inference"], ["INF-0004"])
            self.assertEqual(stats["active_counts"]["inference"], 2)

            staged_inf = sorted(os.listdir(dst_cats / "inference" / "entries"))
            self.assertEqual(staged_inf, ["INF-0001.yaml", "INF-0002.yaml"])
            preserved_doc = yaml.safe_load((dst_cats / "inference" / "entries" / "INF-0001.yaml").read_text(encoding="utf-8"))
            self.assertEqual(preserved_doc["status"], "active")

            reg_txt = (dst_cats / "inference" / "id_registry.tsv").read_text(encoding="utf-8")
            self.assertIn("INF-0002", reg_txt)
            self.assertNotIn("INF-0003", reg_txt)
            self.assertNotIn("INF-0004", reg_txt)

            self.assertTrue((dst_cats / "inference" / "patterns" / "PAT-INF-0001.yaml").exists())
            self.assertFalse((dst_cats / "inference" / "patterns" / "PAT-INF-0002.yaml").exists())
            p1 = yaml.safe_load((dst_cats / "inference" / "patterns" / "PAT-INF-0001.yaml").read_text(encoding="utf-8"))
            self.assertEqual(p1["members"], ["INF-0002"])

    def test_find_candidate_culprits_pinpoints_failing_case_only(self):
        added = {("inference", "INF-2599"), ("inference", "INF-2600")}
        gate_res = {
            "failures": ["cli/indy: indy-025 dropped out of recall_at_5"],
            "cli_indy": {
                "cases": [
                    {
                        "case_id": "indy-001",
                        "metrics": {"recall_at_5": 1.0, "recall_at_10": 1.0},
                        "top_10": [["inference", "INF-2600"], ["inference", "INF-0001"]],
                    },
                    {
                        "case_id": "indy-025",
                        "metrics": {"recall_at_5": 0.0, "recall_at_10": 1.0},
                        "top_10": [["inference", "INF-2599"], ["inference", "INF-0042"]],
                    },
                ]
            },
        }
        culprits = RAS.find_candidate_culprits(gate_res, added)
        self.assertEqual(culprits, [(("inference", "INF-2599"), "indy-025")])

    def test_negative_evidence_follows_content_not_shifted_ids(self):
        with tempfile.TemporaryDirectory() as tmp:
            base, staged = Path(tmp) / 'base', Path(tmp) / 'staged'
            for folder in (base, staged):
                (folder / 'training').mkdir(parents=True)
                (folder / 'inference').mkdir()
            old = '# policy\n## Original\nsame\n'
            for repo, name in [('training', 'rejected.md'), ('inference', 'blindspots.md')]:
                (base / repo / name).write_text(old)
                (staged / repo / name).write_text(old + '## New\nextra\n')
            changes = RAS.negative_changes(base, staged)
            self.assertEqual(set(changes), {('training', 'NEG-REJECTED-3'),
                                            ('inference', 'NEG-INF-BLINDSPOTS-3')})
            key = ('training', 'NEG-REJECTED-3')
            self.assertEqual(changes[key]['section'], 'New')
            self.assertTrue(changes[key]['append_only'])
            # A prepended section shifts every subsequent ID. Do not blame old text.
            (staged / 'training/rejected.md').write_text('# policy\n## New\nextra\n## Original\nsame\n')
            changes = RAS.negative_changes(base, staged)
            self.assertNotIn(key, changes)
            self.assertFalse(changes['training', 'NEG-REJECTED-2']['append_only'])

    def test_negative_append_detects_only_the_extra_copy(self):
        with tempfile.TemporaryDirectory() as tmp:
            base, staged = Path(tmp) / 'base', Path(tmp) / 'staged'
            for folder, count in ((base, 2), (staged, 3)):
                (folder / 'training').mkdir(parents=True)
                (folder / 'training/rejected.md').write_text('## Original\nsame\n' * count)
            changes = RAS.negative_changes(base, staged)
            key = ('training', 'NEG-REJECTED-3')
            self.assertEqual(set(changes), {key})
            self.assertTrue(changes[key]['append_only'])

    @staticmethod
    def _complete_web_fixture(*rows):
        metrics = dict(recall_at_5=1, recall_at_10=1, mrr_at_10=.5, ndcg_at_10=.63)
        return {label: {'cases': [dict(row, metrics={**metrics, **row['metrics']}) for row in rows]}
                for label in ('bench_bm25', 'indy_bm25', 'bench_hybrid', 'indy_hybrid')}

    def test_web_reports_require_valid_metrics_on_every_row(self):
        web = self._complete_web_fixture(dict(case_id='first', metrics={'recall_at_5': 0}))
        self.assertTrue(RAS._complete_web_reports(web))
        first = web['indy_bm25']['cases'][0]
        metrics = first['metrics']
        bad_rows = [None, {}, dict(first, case_id=' \t'), dict(first, case_id=1),
                    dict(case_id='second'), dict(case_id='second', metrics=[])]
        for name in metrics:
            missing = metrics.copy()
            del missing[name]
            bad_rows.append(dict(case_id='second', metrics=missing))
            for value in (True, False, float('nan'), -.01, 1.01, '0.5', None):
                bad_rows.append(dict(case_id='second', metrics={**metrics, name: value}))
        for bad in bad_rows:
            with self.subTest(row=bad):
                web['indy_bm25']['cases'] = [first, bad]
                self.assertFalse(RAS._complete_web_reports(web))

    def test_negative_append_can_only_be_deferred_with_full_gate_recovery(self):
        key = ('training', 'NEG-REJECTED-3')
        change = dict(file='rejected.md', section='New', line=4, append_only=True)
        original = dict(added_ids={'training': [], 'inference': []})
        row = dict(case_id='indy-001', relevant=[['training', 'NEG-REJECTED-1']],
                   metrics={'recall_at_5': 0.}, top_10=[list(key)])
        failed = {'passed': False, 'failures': ['web: WEB QUALITY GATE: indy/hybrid: indy-001 dropped out of recall_at_5'],
                  'web': {'indy_hybrid': {'cases': [row]}}}
        good = dict(row, metrics={'recall_at_5': 1.})
        web = self._complete_web_fixture(good)
        recovered = dict(passed=True, web=web)
        trial = Mock(return_value=(original, recovered))
        _, _, item = RAS.try_single_quarantine(original, failed, ROOT, trial, negatives={key: change})
        trial.assert_called_once_with(key)
        self.assertEqual(item['negative'], change)
        for result in (failed, dict(recovered, web={'indy_hybrid': web['indy_hybrid']}),
                       dict(recovered, web=self._complete_web_fixture(row))):
            self.assertEqual(RAS.try_single_quarantine(original, failed, ROOT, lambda k: ({}, result),
                                                       negatives={key: change}), (original, failed, None))
        for bad in (None, {}, {'cases': []}, {'cases': 'invalid'}, {'cases': [None]}):
            with self.subTest(bench_bm25=bad):
                result = dict(recovered, web=dict(web, bench_bm25=bad))
                self.assertEqual(RAS.try_single_quarantine(original, failed, ROOT, lambda k: ({}, result),
                                                           negatives={key: change}), (original, failed, None))
        for label in web:
            for metrics in ({}, dict(recall_at_10=1., mrr_at_10=.5, ndcg_at_10=.63)):
                with self.subTest(label=label, metrics=metrics):
                    bad = {'cases': [dict(good, metrics=metrics)]}
                    result = dict(recovered, web={**web, label: bad})
                    self.assertEqual(RAS.try_single_quarantine(original, failed, ROOT, lambda k: ({}, result),
                                                               negatives={key: change}), (original, failed, None))
        change['append_only'] = False
        trial.reset_mock()
        RAS.try_single_quarantine(original, failed, ROOT, trial, negatives={key: change})
        trial.assert_not_called()

    def test_markdown_retry_preserves_stable_ids_and_does_not_suppress_yaml(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'catalog/entries').mkdir(parents=True)
            old = '# policy\n## Old\nsame\n'
            new = old + '## New\nextra\n## Later\nother\n'
            original = dict(added_ids={'training': ['TRN-9000'], 'inference': []},
                            modified_ids={'training': [], 'inference': []})
            row = dict(case_id='indy-001', relevant=[['training', 'NEG-REJECTED-1']],
                       metrics={'recall_at_5': 0.}, top_10=[['training', 'NEG-REJECTED-3']])
            failed = {'passed': False, 'failures': ['web: WEB QUALITY GATE: indy/hybrid: indy-001 dropped out of recall_at_5'],
                      'web': {'indy_hybrid': {'cases': [row]}}}
            def prepare(_, wt):
                (wt / 'catalogs/training').mkdir(parents=True)
                (wt / 'catalogs/training/rejected.md').write_text(old)
            def stage(dst_catalogs, quarantined, **kw):
                self.assertFalse(any(quarantined.values()))
                (dst_catalogs / 'training/rejected.md').write_text(new)
                (dst_catalogs / 'SOURCES.txt').write_text('# sources\n')
                return original
            def gates(wt, **kw):
                if (wt / 'catalogs/training/rejected.md').read_text() == new:
                    return failed
                self.assertEqual((wt / 'catalogs/training/rejected.md').read_text(), old)
                self.assertIn('training/rejected.md', (wt / 'catalogs/SOURCES.txt').read_text())
                good = dict(row, metrics={'recall_at_5': 1.})
                return dict(passed=True, web=self._complete_web_fixture(good))
            changes = iter([' M catalogs/training/rejected.md', ''])
            def git(cwd, cmd, *args, **kw):
                output = next(changes) if cmd == 'status' and cwd != root else 'main'
                return subprocess.CompletedProcess(args, 0, stdout=output)
            output = io.StringIO()
            args = RAS.build_parser().parse_args(['sync', '--dry-run'])
            with (patch.object(RAS, 'git', git), patch.object(RAS, 'prepare_worktree_links', prepare),
                  patch.object(RAS, 'stage_catalogs', stage), patch.object(RAS, 'run_worktree_gates', gates),
                  redirect_stdout(output)):
                self.assertEqual(RAS._run_sync_locked(args, root, root, root, root), 0)
            self.assertIn('training/rejected.md', output.getvalue())
            self.assertIn('indy-001', output.getvalue())
            self.assertFalse((root / 'data/pending_human.json').exists())

    def test_single_file_retry_reports_only_the_recovered_competitor(self):
        keys = [('training', f'NEG-REJECTED-{n}') for n in (3, 4)]
        docs = {key: dict(file='rejected.md', section=key[1], append_only=True) for key in keys}
        original = dict(added_ids={'training': [], 'inference': []})
        rows = [dict(case_id=f'indy-{i}', relevant=[['training', 'NEG-REJECTED-1']],
                     metrics={'recall_at_5': 0.}, top_10=[list(key)]) for i, key in enumerate(keys)]
        failed = dict(passed=False, failures=[f"cli/indy: {r['case_id']} dropped out of recall_at_5" for r in rows],
                      cli_indy={'cases': rows})
        web = self._complete_web_fixture(*rows)
        trial = Mock(return_value=(original, dict(passed=True, web=web, cli_indy={'cases': [
            rows[0], dict(rows[1], metrics={'recall_at_5': 1.})]})))
        _, _, item = RAS.try_single_quarantine(original, failed, ROOT, trial, negatives=docs)
        trial.assert_called_once()
        self.assertEqual(item['entry_id'], keys[1][1])
        self.assertEqual(item['negative'], docs[keys[1]])

    def test_missing_or_invalid_cli_score_cannot_confirm_recovery(self):
        original = dict(added_ids={'training': ['TRN-9000'], 'inference': []})
        row = dict(case_id='indy-001', metrics={'recall_at_5': 0.}, top_10=[['training', 'TRN-9000']])
        failed = dict(passed=False, failures=['cli/indy: indy-001 dropped out of recall_at_5'],
                      cli_indy={'cases': [row]})
        for metrics in ({}, None, {'recall_at_5': True}, {'recall_at_5': '1'}, {'recall_at_5': 2}):
            with self.subTest(metrics=metrics):
                result = dict(passed=True, cli_indy={'cases': [dict(row, metrics=metrics)]})
                self.assertEqual(RAS.try_single_quarantine(original, failed, ROOT, lambda k: ({}, result)),
                                 (original, failed, None))

    def test_aggregate_loss_uses_failed_tier_and_only_new_entries_above_gold(self):
        gold = ['inference', 'INF-0888']
        new = ['inference', 'INF-2799']
        other = ['inference', 'INF-2793']
        row = dict(case_id='inf-bf16-rope-precision-007', relevant=[gold],
                   metrics=dict(recall_at_5=1., recall_at_10=1., mrr_at_10=.5),
                   top_10=[new, gold, other])
        noise = dict(row, top_10=[other, gold], metrics=dict(recall_at_5=0., mrr_at_10=.5))
        result = {'failures': ['web: WEB QUALITY GATE: bench/bm25: mrr_at_10 regressed by 0.030093 (limit 0.020000)'],
                  'web': {'bench_bm25': {'cases': [row]}, 'bench_hybrid': {'cases': [noise]},
                          'heldout_bm25': {'cases': [noise]}}, 'cli_bench': {'cases': [noise]}}
        added = {tuple(new), tuple(other)}
        self.assertEqual(RAS.find_candidate_culprits(result, added), [(tuple(new), row['case_id'])])
        row.update(metrics=dict(recall_at_5=1., recall_at_10=1., mrr_at_10=1.))
        self.assertEqual(RAS.find_candidate_culprits(result, added), [])
        result['failures'] = ['topology: unknown term']
        self.assertEqual(RAS.find_candidate_culprits(result, added), [])

    def test_quarantine_requires_isolated_recovery_and_preserves_original_on_failure(self):
        first, second = ('training', 'TRN-9000'), ('training', 'TRN-9001')
        row = dict(case_id='indy-001', relevant=[['training', 'TRN-0001']],
                   metrics={'recall_at_5': 0.}, top_10=[list(first), list(second)])
        failed = {'passed': False, 'failures': ['web: WEB QUALITY GATE: indy/hybrid: indy-001 dropped out of recall_at_5'],
                  'web': {'indy_hybrid': {'cases': [row]}}}
        recovered = {'passed': True, 'web': {'indy_hybrid': {'cases': [dict(row, metrics={'recall_at_5': 1.})]}}}
        seen = []

        def trial(key):
            seen.append(key)
            return {'excluded': key}, recovered if key == second else failed

        original = {'added_ids': {'training': [first[1], second[1]], 'inference': []}}
        stats, gate, item = RAS.try_single_quarantine(original, failed, ROOT, trial)
        self.assertEqual(seen, [first, second])
        self.assertEqual(stats, {'excluded': second})
        self.assertIs(gate, recovered)
        self.assertEqual(item['entry_id'], second[1])
        self.assertEqual(item['gate_surfaces'], ['web'])
        self.assertEqual(item['evidence'][0]['after'], 1.)
        for no_recovery in [failed, dict(failed, passed=True)]:
            self.assertEqual(RAS.try_single_quarantine(original, failed, ROOT, lambda key: ({}, no_recovery)),
                             (original, failed, None))

    def _sync_only_candidate(self, root, failed, recovered, *, dry_run):
        (root / "catalog" / "entries").mkdir(parents=True)
        original = {"added_ids": {"training": ["TRN-9000"], "inference": []}, "modified_ids": {}}
        changes = iter(["?? catalogs/training/entries/TRN-9000.yaml", ""])

        def git(cwd, command, *args, **kwargs):
            output = ""
            if command == "symbolic-ref":
                output = "refs/heads/main"
            elif "@{upstream}" in args:
                output = "refs/remotes/origin/main"
            elif command == "rev-parse":
                output = "main" if "--abbrev-ref" in args else "same-sha"
            elif command == "status" and cwd != root:
                output = next(changes)
            return subprocess.CompletedProcess(args, 0, stdout=output)

        def prepare(_, wt):
            (wt / "eval").mkdir(parents=True)
            (wt / "eval" / "indy_cases.jsonl").write_text(
                '{"case_id":"indy-001"}\n{"case_id":"indy-002"}\n', encoding="utf-8")

        output = io.StringIO()
        with (patch.object(RAS, "git", git), patch.object(RAS, "prepare_worktree_links", prepare),
              patch.object(RAS, "stage_catalogs", side_effect=[original, {}]) as stage,
              patch.object(RAS, "run_worktree_gates", side_effect=[failed, recovered]),
              patch.object(RAS, "measure_single_channel_ranks", return_value={}), redirect_stdout(output)):
            args = RAS.build_parser().parse_args(["sync", "--no-push"] + (["--dry-run"] if dry_run else []))
            self.assertEqual(RAS._run_sync_locked(args, root, root, root, root), 0)
        self.assertEqual(stage.call_count, 2)  # initial staging + one omission
        self.assertEqual(stage.call_args.kwargs["quarantined"]["training"], {"TRN-9000"})
        return output.getvalue()

    def test_quarantine_ticket_uses_second_case_when_first_does_not_improve(self):
        first = dict(case_id="indy-001", top_10=[["training", "TRN-9000"]], metrics={"recall_at_5": 0.})
        second = dict(first, case_id="indy-002")
        failed = {"passed": False, "cli_indy": {"cases": [first, second]}, "failures": [
            "cli/indy: indy-001 dropped out of recall_at_5", "cli/indy: indy-002 dropped out of recall_at_5"]}
        recovered = {"passed": True, "cli_indy": {"cases": [first, dict(second, metrics={"recall_at_5": 1.})]}}
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._sync_only_candidate(root, failed, recovered, dry_run=False)
            item, = RAS.load_pending_human(root)["items"]
            self.assertEqual(item["item_id"], "quarantine-training-TRN-9000-indy-002")
            self.assertEqual(item["case_id"], "indy-002")
            self.assertEqual([e["case_id"] for e in item["evidence"]], ["indy-002"])

    def test_quarantine_multiple_recoveries_limit_exemption_to_primary_case_surfaces(self):
        first = dict(case_id="indy-001", top_10=[["training", "TRN-9000"]], metrics={"recall_at_5": 0.})
        second = dict(first, case_id="indy-002")
        failed = {"passed": False, "cli_indy": {"cases": [first]}, "web": {"indy_bm25": {"cases": [second]}},
                  "failures": ["cli/indy: indy-001 dropped out of recall_at_5",
                               "web: indy/bm25: indy-002 dropped out of recall_at_5"]}
        recovered = {"passed": True, "cli_indy": {"cases": [dict(first, metrics={"recall_at_5": 1.})]},
                     "web": {"indy_bm25": {"cases": [dict(second, metrics={"recall_at_5": 1.})]}}}
        trial = Mock(return_value=({}, recovered))
        original = {"added_ids": {"training": ["TRN-9000"], "inference": []}}
        _, _, item = RAS.try_single_quarantine(original, failed, ROOT, trial)
        trial.assert_called_once_with(("training", "TRN-9000"))
        self.assertEqual(item["case_id"], "indy-001")
        self.assertEqual(item["gate_surfaces"], ["cli"])
        self.assertEqual([e["case_id"] for e in item["evidence"]], ["indy-001", "indy-002"])

    def test_dry_run_quarantine_without_remaining_changes_reports_no_ticket_written(self):
        row = dict(case_id="indy-001", top_10=[["training", "TRN-9000"]], metrics={"recall_at_5": 0.})
        failed = {"passed": False, "cli_indy": {"cases": [row]},
                  "failures": ["cli/indy: indy-001 dropped out of recall_at_5"]}
        recovered = {"passed": True, "cli_indy": {"cases": [dict(row, metrics={"recall_at_5": 1.})]}}
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            output = self._sync_only_candidate(root, failed, recovered, dry_run=True)
            self.assertFalse((root / "data" / "pending_human.json").exists())
            self.assertIn("预演", output)
            self.assertIn("未写入工单", output)
            self.assertNotIn("pending_human.json", output)

    def test_reconcile_requires_full_publication_and_actual_changes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            repo, a, b = 'inference', 'INF-0101', 'INF-0102'
            src = root / 'catalog/entries'
            dst = root / 'catalogs/inference/entries'
            for directory in (src, dst, root / 'data'):
                directory.mkdir(parents=True)
            for eid in (a, b):
                for directory in (src, dst):
                    (directory / f'{eid}.yaml').write_text(yaml.safe_dump(_make_entry(eid)))
            rows = [dict(repo=repo, id=eid, status='active') for eid in (a, b)]
            index = root / 'data/entries.jsonl'
            index.write_text(json.dumps(rows[0]) + '\n')
            audit = dict(kind='stuck_pending_audit', repo=repo, entry_id=a, status='open')
            cb = dict(kind='gate_circuit_break', added_ids={repo: [a], 'training': []},
                      modified_ids={repo: [b], 'training': []}, status='open')
            protected = [dict(audit, kind=k) for k in ('gate_quarantined_entry', 'suspected_duplicate')]
            protected += [dict(audit, status='dismissed'), dict(cb, added_ids={}, modified_ids={})]
            store = {'items': [audit, cb, *protected]}
            def publish(sha, added, modified):
                stats = dict(added_ids={repo: added, 'training': []}, modified_ids={repo: modified, 'training': []})
                return RAS.reconcile_published(root, store, {repo: root}, stats, sha)
            original = (src / f'{a}.yaml').read_text()
            (src / f'{a}.yaml').write_text(yaml.safe_dump(_make_entry(a, 'pending_audit')))
            self.assertEqual(publish('p0', [a], []), 0)
            (src / f'{a}.yaml').write_text(original)
            self.assertEqual(publish('p1', [a], []), 1)
            self.assertEqual(audit['status'], 'resolved')
            self.assertEqual(cb['status'], 'open')
            index.write_text(''.join(json.dumps(r) + '\n' for r in rows))
            self.assertEqual(publish('p2', [], []), 0)  # old version indexed, not a published edit
            self.assertEqual(publish('p3', [], [b]), 1)
            self.assertEqual(cb['resolved_commit'], 'p3')
            self.assertEqual(cb['published_changes'], {a: 'p1', b: 'p3'})
            self.assertEqual(publish('p4', [a], [b]), 0)
            self.assertEqual([t['status'] for t in protected], ['open', 'open', 'dismissed', 'open'])

    def test_same_day_circuit_retry_with_smaller_scope_keeps_original_open(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            repo, a, b = 'inference', 'INF-0101', 'INF-0102'
            for directory in (root / 'catalog/entries', root / 'catalogs/inference/entries'):
                directory.mkdir(parents=True)
                (directory / f'{b}.yaml').write_text(yaml.safe_dump(_make_entry(b)))

            def changes(ids):
                return dict(added_ids={repo: ids, 'training': []}, modified_ids={repo: [], 'training': []})

            def git(cwd, command, *args, **kwargs):
                output = 'main' if command == 'rev-parse' else ''
                if command == 'symbolic-ref':
                    output = 'refs/heads/main'
                if '@{upstream}' in args:
                    output = 'refs/remotes/origin/main'
                return subprocess.CompletedProcess(args, 0, stdout=output)

            args = RAS.build_parser().parse_args(['sync', '--no-push', '--force'])
            failed = {'passed': False, 'failures': ['topology: unknown term']}
            with (patch.object(RAS, 'utc_now', return_value=RAS.utc_now()), patch.object(RAS, 'git', git),
                  patch.object(RAS, 'prepare_worktree_links'), patch.object(RAS, 'stage_catalogs') as stage,
                  patch.object(RAS, 'run_worktree_gates', return_value=failed), redirect_stdout(io.StringIO())):
                for ids in ([a, b], [b, a], [b]):
                    stage.return_value = changes(ids)
                    self.assertEqual(RAS._run_sync_locked(args, root, root, root, root), 0)

            store = RAS.load_pending_human(root)
            (root / 'data/entries.jsonl').write_text(json.dumps(dict(repo=repo, id=b, status='active')) + '\n')
            RAS.reconcile_published(root, store, {repo: root}, changes([b]), 'p1')
            self.assertEqual(store['items'][0]['status'], 'open')
            self.assertEqual(len(store['items']), 2)
            self.assertEqual(store['items'][1]['status'], 'resolved')

    def test_recurrence_after_auto_close_or_retry_preserves_history(self):
        for resolution in ('auto_published', 'unquarantined_for_retry'):
            kind = 'gate_circuit_break' if resolution == 'auto_published' else 'gate_quarantined_entry'
            old = dict(item_id='again', kind=kind, status='resolved', resolution=resolution,
                       resolved_at='past', published_changes={'INF-0101': 'old'})
            store = {'items': [old.copy()]}
            item = dict(item_id='again', kind=kind, repo='inference', entry_id='INF-0101')
            self.assertTrue(RAS.upsert_human_item(store, item.copy())[1])
            self.assertFalse(RAS.upsert_human_item(store, item.copy())[1])
            reopened, = store['items']
            self.assertEqual(reopened['status'], 'open')
            self.assertEqual(reopened['history'], [old])
            self.assertNotIn('published_changes', reopened)
        for status in ('dismissed', 'resolved'):
            manual = dict(item, status=status, resolution='approved_exemption')
            self.assertFalse(RAS.upsert_human_item({'items': [manual]}, item)[1])
            self.assertEqual(manual['status'], status)

    def test_tier1_feedback_dedup_and_lifecycle(self):
        with tempfile.TemporaryDirectory() as tmp:
            fb_dir = Path(tmp) / "rag_feedback"
            tid1, created1 = RAS.enqueue_tier1_todo(
                fb_dir,
                repo="inference",
                entry_id="INF-2600",
                kind="topology_inversion",
                dedup_key="输出内容,KV状态",
                instruction="Fix order",
            )
            self.assertTrue(created1)
            # Duplicate enqueue must be suppressed immediately
            tid2, created2 = RAS.enqueue_tier1_todo(
                fb_dir,
                repo="inference",
                entry_id="INF-2600",
                kind="topology_inversion",
                dedup_key="输出内容,KV状态",
                instruction="Fix order",
            )
            self.assertEqual(tid1, tid2)
            self.assertFalse(created2)

            todo_lines = (fb_dir / "inference_todo.jsonl").read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(todo_lines), 1)

            # Mark done via CLI
            rc = RAS.main(["--feedback-dir", str(fb_dir), "done-todo", "--id", tid1, "--note", "reordered via catalog_tool"])
            self.assertEqual(rc, 0)
            self.assertEqual((fb_dir / "inference_todo.jsonl").read_text(encoding="utf-8"), "")

            # Even after completion, same signature must NEVER re-enqueue (loop prevention!)
            _, created3 = RAS.enqueue_tier1_todo(
                fb_dir,
                repo="inference",
                entry_id="INF-2600",
                kind="topology_inversion",
                dedup_key="输出内容,KV状态",
                instruction="Fix order",
            )
            self.assertFalse(created3)

    def test_human_inbox_quarantine_and_approve_exemption_cli_and_web(self):
        with tempfile.TemporaryDirectory() as tmp:
            rag_root = Path(tmp)
            (rag_root / "eval").mkdir(parents=True)
            (rag_root / "web" / "eval").mkdir(parents=True)
            (rag_root / "eval" / "fix_list.json").write_text(json.dumps({"fix_list": []}), encoding="utf-8")
            (rag_root / "web" / "eval" / "fix_list.json").write_text(json.dumps({"fix_list": []}), encoding="utf-8")

            store = RAS.load_pending_human(rag_root)
            item_id = "quarantine-inference-INF-2599-indy-025"
            RAS.upsert_human_item(store, {
                "item_id": item_id,
                "tier": 3,
                "kind": "gate_quarantined_entry",
                "repo": "inference",
                "entry_id": "INF-2599",
                "case_id": "indy-025",
                "gate_surfaces": ["cli", "web"],
                "pre_sync_ranks": {"hybrid": 5, "bm25": 8, "dense": 12},
            })
            RAS.save_pending_human(rag_root, store)
            self.assertEqual(RAS.active_quarantined_ids(RAS.load_pending_human(rag_root))["inference"], {"INF-2599"})

            rc = RAS.main([
                "--rag-root", str(rag_root),
                "resolve", item_id,
                "--action", "approve_exemption",
                "--reason", "Benign sibling INF-2599 shares exact PD prefix cache symptom.",
            ])
            self.assertEqual(rc, 0)
            self.assertEqual(RAS.active_quarantined_ids(RAS.load_pending_human(rag_root))["inference"], set())

            # Both fix_list.json files must pass eval/run_eval.py's strict load_fix_list validator
            self.assertEqual(load_fix_list(str(rag_root / "eval" / "fix_list.json")), {"indy-025": "accepted_regression"})
            self.assertEqual(load_fix_list(str(rag_root / "web" / "eval" / "fix_list.json")), {"indy-025": "accepted_regression"})

    def test_scrub_identifiers_and_topology_inversion_detection(self):
        q = RAS.scrub_identifiers_from_blind_query(
            "在 fp16 下调用 aclnnKvRmsNormRopeCacheV2 后缓存错位",
            "cann_kv_rms_norm_rope_cache_v2_index_rank_unchecked",
            "aclnnKvRmsNormRopeCacheV2",
        )
        self.assertNotIn("aclnnKvRmsNormRopeCacheV2", q)
        self.assertIn("fp16", q)

        with tempfile.TemporaryDirectory() as tmp:
            wt = Path(tmp)
            shutil.copytree(ROOT / "topology", wt / "topology")
            (wt / "data").mkdir(parents=True)
            rows = [
                # Inverted: 输出内容 -> KV状态 (exact INF-2600 post-audit shape in entries.jsonl)
                {
                    "repo": "inference",
                    "id": "INF-2600",
                    "neg": False,
                    "kind": "故障",
                    "stage": "serving",
                    "fields": {"subsystem": "运行时/执行", "effect_objects": "输出内容、KV状态"},
                },
                # Valid LOOP-2: KV状态 -> 数值结果 (INF-2588 shape)
                {
                    "repo": "inference",
                    "id": "INF-2588",
                    "neg": False,
                    "kind": "故障",
                    "stage": "serving",
                    "fields": {"subsystem": "KV缓存", "effect_objects": "KV状态、数值结果"},
                },
                # Valid LOOP-1: 模型权重 -> 数值结果 (INF-2594 / TRN-0813 shape)
                {
                    "repo": "training",
                    "id": "TRN-0813",
                    "neg": False,
                    "kind": "故障",
                    "stage": "pretrain",
                    "fields": {"subsystem": "量化", "effect_objects": "模型权重、数值结果、训练轨迹"},
                },
            ]
            with (wt / "data" / "entries.jsonl").open("w", encoding="utf-8") as fh:
                for r in rows:
                    fh.write(json.dumps(r, ensure_ascii=False) + "\n")

            defects = RAS.inspect_new_entry_topology(
                wt, {("inference", "INF-2600"), ("inference", "INF-2588"), ("training", "TRN-0813")}
            )
            self.assertEqual(len(defects), 1)
            self.assertEqual(defects[0]["entry_id"], "INF-2600")
            self.assertEqual(defects[0]["defect"], "causal_inversion")

    def test_publish_index_artifacts_relocates_worktree_paths_and_batch_search_bm25(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            wt = base / "wt"
            live = base / "live"
            (wt / "data").mkdir(parents=True)
            (live / "data").mkdir(parents=True)
            (wt / "data" / "entries.jsonl").write_text(
                json.dumps({"id": "INF-0001", "file": f"{wt.resolve()}/catalogs/inference/entries/INF-0001.yaml"}) + "\n",
                encoding="utf-8",
            )
            (wt / "data" / "meta.json").write_text(
                json.dumps({"sources": {"inference_entries": f"{wt.resolve()}/catalogs/inference/entries"}}),
                encoding="utf-8",
            )
            RAS.publish_index_artifacts(wt, live)
            relocated_entry = json.loads((live / "data" / "entries.jsonl").read_text(encoding="utf-8").strip())
            relocated_meta = json.loads((live / "data" / "meta.json").read_text(encoding="utf-8"))
            self.assertEqual(relocated_entry["file"], f"{live.resolve()}/catalogs/inference/entries/INF-0001.yaml")
            self.assertEqual(relocated_meta["sources"]["inference_entries"], f"{live.resolve()}/catalogs/inference/entries")

        # Also verify batch_search_in_worktree works end-to-end against ROOT in lexical bm25 mode
        res = RAS.batch_search_in_worktree(ROOT, [{"query": "KV cache", "topk": 3, "mode": "bm25", "no_rerank": True}])
        self.assertEqual(len(res), 1)
        self.assertGreaterEqual(len(res[0]), 1)

    def test_publish_worktree_commit_fast_forwards_without_network_fetch(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            origin = base / "origin.git"
            live = base / "live"
            wt = base / "wt"

            subprocess.run(["git", "init", "--bare", "-q", "-b", "main", str(origin)], check=True)
            _init_git_repo(live)
            subprocess.run(["git", "-C", str(live), "checkout", "-q", "-b", "main"], check=True)
            (live / "a.txt").write_text("v1\n", encoding="utf-8")
            subprocess.run(["git", "-C", str(live), "add", "a.txt"], check=True)
            subprocess.run(["git", "-C", str(live), "commit", "-q", "-m", "init"], check=True)
            subprocess.run(["git", "-C", str(live), "remote", "add", "origin", str(origin)], check=True)
            subprocess.run(["git", "-C", str(live), "push", "-q", "-u", "origin", "main"], check=True)

            # Simulate broken HTTPS fetch url while SSH pushurl remains reachable
            subprocess.run(["git", "-C", str(live), "remote", "set-url", "--push", "origin", str(origin)], check=True)
            subprocess.run(
                ["git", "-C", str(live), "remote", "set-url", "origin", str(base / "unreachable.git")],
                check=True,
            )

            subprocess.run(["git", "-C", str(live), "worktree", "add", "--quiet", "--detach", str(wt), "HEAD"], check=True)
            try:
                (wt / "a.txt").write_text("v2\n", encoding="utf-8")
                subprocess.run(["git", "-C", str(wt), "add", "a.txt"], check=True)
                subprocess.run(["git", "-C", str(wt), "commit", "-q", "-m", "sync"], check=True)

                ok, wt_sha = RAS.publish_worktree_commit(wt, live, push=True)
                self.assertTrue(ok)
                self.assertEqual(RAS.git(origin, "rev-parse", "refs/heads/main").stdout.strip(), wt_sha)
                self.assertEqual(RAS.git(live, "rev-parse", "HEAD").stdout.strip(), wt_sha)
                self.assertEqual(RAS.git(live, "rev-parse", "origin/main").stdout.strip(), wt_sha)
                self.assertEqual((live / "a.txt").read_text(encoding="utf-8"), "v2\n")
            finally:
                subprocess.run(["git", "-C", str(live), "worktree", "remove", "--force", str(wt)], check=False)


if __name__ == "__main__":
    unittest.main()
