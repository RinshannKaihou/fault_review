"""Isolated interruption/replay tests; no live state or network."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / 'fault_scan_sources'))
import collect  # pyright: ignore[reportMissingImports]
import scan_progress  # pyright: ignore[reportMissingImports]


class ProgressTest(unittest.TestCase):
    def setUp(self):
        t = tempfile.TemporaryDirectory()
        self.addCleanup(t.cleanup)
        self.root = Path(t.name)
        self.row = dict(key='a', content_digest='d1', state='open', updated_at='1')

    def begin(self, rows, scope='inference', until='2026-01-01T12:00:00Z', cursor=None):
        batch = self.root / ('batch-' + until)
        batch.mkdir(exist_ok=True)
        delta = batch / (scope + '_delta.jsonl')
        delta.write_text(''.join(json.dumps(r) + '\n' for r in rows))
        info = dict(scope=scope, batch=str(batch), delta_candidates=str(delta), delta_count=len(rows),
                    registry_hash='reg', scope_window=dict(until=until, cursor=cursor))
        return scan_progress.prepare_progress(self.root, info)

    def cli(self, work, action, data='', ok=True):
        p = subprocess.run([sys.executable, str(HERE / 'fault_scan_sources/scan_progress.py'),
                            work, action], input=data, text=True, cwd=getattr(self, "repo", self.root), capture_output=True)
        self.assertEqual(p.returncode == 0, ok, p.stderr + p.stdout)
        return json.loads(p.stdout) if ok else {}

    def test_resume_changes_and_scope(self):
        a = self.begin([self.row, dict(self.row, key='b')])
        d = Path(a['dir'])
        first = json.loads((d / 'pending.jsonl').read_text().splitlines()[0])
        line = json.dumps(dict(key='a', version=first['version'], decision='reject', reason='outside scope'))
        self.cli(d, 'record', line)
        self.cli(d, 'record', line + '\n{', ok=False)
        later = '2026-01-02T12:00:00Z'
        b = self.begin([self.row, dict(self.row, key='b'), dict(self.row, key='c')], until=later)
        self.assertEqual((a['dir'], 2), (b['dir'], b['pending']))
        self.assertNotEqual(self.begin([self.row], 'training')['dir'], b['dir'])
        c = self.begin([dict(self.row, content_digest='d2')], until='2026-01-03T12:00:00Z')
        self.assertEqual(c['pending'], 3)  # carry missing b/c, invalidate edited a
        self.cli(d, 'record', line, ok=False)
        self.cli(d, 'check', ok=False)

    def test_guard_before_mark_and_after_resume(self):
        info = self.begin([self.row]); work = Path(info['dir'])
        until = info['until']
        with self.assertRaisesRegex(ValueError, 'missing'):
            collect.mark_consumed('inference', until, self.root)
        self.assertFalse((self.root / 'state.json').exists())
        v = json.loads((work / 'pending.jsonl').read_text())['version']
        self.cli(work, 'record', json.dumps(dict(key='a', version=v, decision='watch', reason='need repro')))
        self.cli(work, 'check')
        with self.assertRaisesRegex(ValueError, 'until'):
            collect.mark_consumed('inference', '2026-01-03T00:00:00Z', self.root)
        collect.mark_consumed('inference', until, self.root)
        self.cli(work, 'status', ok=False)
        self.assertNotEqual(self.begin([self.row], cursor=until)['dir'], str(work))
        self.assertEqual(collect.load_state(self.root)['scope_cursors'], {'inference': until})

    def test_truncated_and_overlong_inputs_never_replace_a_draft(self):
        work = Path(self.begin([])['dir'])
        repo = self.root / 'inference_error_review'
        self.repo = repo
        (repo / 'tools').mkdir(parents=True)
        (repo / 'tools/catalog_tool.py').write_text(
            "import json,sys; assert sys.argv[1:]==['new','--dry-run']; "
            "print(json.dumps(dict(ok='original' in json.load(sys.stdin),dry_run=True)))")
        data = json.dumps(dict(slug='valid', original={'source':'https://example.org/1'}))
        got = self.cli(work, 'stage', data)
        draft = Path(got['file'])
        saved = draft.read_bytes()
        for bad in (data[:-1], data * 2, '[' + data + ']', data + ' ' * 7000, '{"slug":"x"}'):
            self.cli(work, 'stage', bad, ok=False)
        self.assertEqual(self.cli(work, 'stage', data)['file'], str(draft))
        self.assertEqual(saved, draft.read_bytes())
        self.assertEqual(self.cli(work, 'status')['drafts'], 1)

    def test_cron_entry_enables_progress(self):
        import importlib.util
        spec = importlib.util.spec_from_file_location('entry', HERE / 'fault_scan_npu_entry.py')
        assert spec and spec.loader
        entry = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(entry)
        from unittest.mock import patch
        import io
        for scope in collect.SCOPES:
            cmd = entry.collector_command(scope)
            self.assertIn('--progress', cmd)
            info = self.begin([], scope)
            output = dict(scope=scope, complete=True, batch='test', delta_count=0,
                          scope_window=dict(cursor=None, until=info['until']),
                          delta_candidates=str(self.root / ('batch-' + info['until']) / (scope + '_delta.jsonl')))
            with patch.object(collect, 'run', return_value=output), patch('sys.stdout', new=io.StringIO()) as stream:
                self.assertEqual(collect.main(cmd[2:] + ['--output-dir', str(self.root)]), 0)
                self.assertEqual(json.loads(stream.getvalue())['progress']['dir'], info['dir'])

    def test_checkpoint_loss_is_not_legacy(self):
        info = self.begin([self.row])
        (self.root / 'progress').rename(self.root / 'lost')
        with self.assertRaisesRegex(ValueError, 'missing'):
            collect.mark_consumed('inference', info['until'], self.root)
        with self.assertRaisesRegex(ValueError, 'missing'):
            self.begin([self.row])

    def test_bad_record_cli(self):
        work = self.begin([self.row])['dir']
        for args in ([], ['bad.jsonl']):
            p = subprocess.run([sys.executable, str(HERE / 'fault_scan_sources/scan_progress.py'),
                                work, 'record', *args], input='', text=True, capture_output=True)
            self.assertNotEqual(p.returncode, 0)

    def test_first_run_resume_across_scope_collection(self):
        from unittest.mock import patch
        reg = self.root / 'sources.json'
        collect.dump(reg, dict(cache_hours=3, sources=[dict(platform='github', repo='o/r',
                     web_url='https://github.com/o/r', scopes=list(collect.SCOPES))]))
        with patch.object(collect, 'request', return_value=([], {})):
            first = collect.run('inference', None, self.root, registry=reg)
            before = scan_progress.prepare_progress(self.root, first)
            collect.run('training', None, self.root, registry=reg)
            retry = collect.run('inference', None, self.root, registry=reg)
            after = scan_progress.prepare_progress(self.root, retry)
            self.assertEqual(before['dir'], after['dir'])
