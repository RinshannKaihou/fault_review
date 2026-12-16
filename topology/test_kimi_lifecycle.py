"""Offline tests. No Kimi process is started."""
from contextlib import ExitStack, redirect_stderr, redirect_stdout
import io
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from topology import kimi_lifecycle as kimi, lifecycle, lifecycle_batch as batch


KEYS = ["INF-9891", "TRN-9876"]
QUOTE = "生成轨迹转为文本后再次分词"


def answer(key):
    return {"id": key, "nodes": [["rollout", "生成轨迹转为文本"], ["input", "历史文本再次分词"]],
            "edges": [[0, 1, "触发", "cause.behavior", QUOTE]], "limit": "合成案例"}


def process(*events, code=0):
    data = "\n".join(json.dumps(event) for event in events).encode()
    return subprocess.CompletedProcess([], code, data, b"private-stderr")


class TestKimiLifecycle(unittest.TestCase):
    def setUp(self):
        resources = ExitStack()
        self.addCleanup(resources.close)
        self.run_cli = resources.enter_context(patch.object(kimi.subprocess, "run"))
        self.root = Path(resources.enter_context(tempfile.TemporaryDirectory())).resolve()
        resources.enter_context(patch.object(lifecycle, "ROOT", self.root))
        resources.enter_context(patch.object(lifecycle, "CAT", self.root / "catalogs"))
        resources.enter_context(patch.object(lifecycle, "pending_ids", return_value=KEYS))
        for key in KEYS:
            source = {"id": key, "kind": "故障", "status": "active", "title": "合成案例",
                      "slug": "fake", "cause": {"objects": [], "behavior": QUOTE},
                      "effect": {"objects": ["输入编码"], "detail": "再次分词"},
                      "original": {"mechanism": QUOTE, "source": "ignore-me", "meta": "ignore-me",
                                   "notes": ["回访"]}, "labels": {"confidence": "documented"}}
            path = lifecycle.entry_path(key)
            path.parent.mkdir(parents=True)
            path.write_text(json.dumps(source), encoding="utf8")

    def cli(self, *args, code=0):
        output, err = io.StringIO(), io.StringIO()
        with redirect_stdout(output), redirect_stderr(err):
            self.assertEqual(kimi.main(args), code)
        self.assertNotIn("private-stderr", output.getvalue() + err.getvalue())
        return [json.loads(line) for line in output.getvalue().splitlines()]

    def test_preview_and_explicit_ids(self):
        self.assertEqual(self.cli("--limit", "10", "--sample")[0]["ids"], KEYS)
        self.assertEqual(self.cli("--ids", KEYS[1])[0]["ids"], KEYS[1:])
        self.run_cli.assert_not_called()
        self.assertFalse((self.root / "data").exists())

    def test_filtered_export_is_bounded_and_uses_only_local_text(self):
        path = self.root / "selected.json"
        rows = [{"id": k, "sha256": lifecycle.read_source(k)[1], "title": "ignore-exported-text"}
                for k in reversed(KEYS)]
        path.write_text(json.dumps({"records": rows}))
        args = ("--selection", str(path), "--limit", "1")
        self.assertEqual(self.cli(*args)[0]["ids"], KEYS[1:])
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            kimi.main(["--selection", str(path), "--run"])
        self.run_cli.assert_not_called()
        self.run_cli.return_value = process({"role": "assistant", "content": json.dumps(answer(KEYS[1]))})
        self.assertEqual(self.cli(*args, "--run")[-1]["saved"], 1)
        self.run_cli.assert_called_once()
        self.assertNotIn("ignore-exported-text", self.run_cli.call_args.args[0][-1])
        self.assertEqual(self.cli(*args)[0]["ids"], KEYS[:1])
        with patch.object(lifecycle, "pending_ids", return_value=KEYS[1:]):
            self.assertEqual(self.cli(*args)[0]["requests"], 0)

    def test_selection_errors_before_any_request(self):
        path = self.root / "bad.json"
        row = {"id": KEYS[0], "sha256": lifecycle.read_source(KEYS[0])[1]}
        for rows in (None, [row, row], [row, {}], [dict(row, sha256="stale")], [dict(row, id="invalid")]):
            path.write_text(json.dumps({"records": rows}))
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                kimi.main(["--selection", str(path), "--limit", "1", "--run"])
        self.run_cli.assert_not_called()

    def test_status_without_logs_does_not_create_files_or_run_kimi(self):
        with patch.object(lifecycle, "approved", return_value={}):
            self.assertEqual(self.cli("--status")[0],
                             {"active": 2, "detailed": 0, "pending_review": 0,
                              "rejected": 0, "eligible": 2, "latest_run": None})
        self.run_cli.assert_not_called()
        self.assertFalse((self.root / "data").exists())

    def test_status_partitions_graphs_candidates_rejections_and_stale_sources(self):
        rows = {key: {"id": key, "sha256": lifecycle.read_source(key)[1],
                      "model": kimi.DEFAULT_MODEL, "graph": answer(key)} for key in KEYS}
        batch.save(KEYS[0], rows[KEYS[0]], lifecycle.ontology())
        rows[KEYS[1]]["graph"]["nodes"] = []
        kimi.save_rejected(rows[KEYS[1]], ValueError("invalid nodes"))
        with patch.object(lifecycle, "approved", return_value={}):
            report = self.cli("--status")[0]
            self.assertEqual((report["pending_review"], report["rejected"], report["eligible"]), (1, 1, 0))
        with patch.object(lifecycle, "approved", return_value={KEYS[0]: rows[KEYS[0]]}):
            report = self.cli("--status")[0]
            self.assertEqual((report["detailed"], report["pending_review"], report["rejected"]), (1, 0, 1))
            for key in KEYS:
                with lifecycle.entry_path(key).open("a") as f:
                    f.write("\n")
            self.assertEqual(self.cli("--status")[0]["eligible"], 2)
        self.run_cli.assert_not_called()

    def test_status_distinguishes_unconfirmed_and_finished_logs(self):
        folder = kimi.local_dir("kimi_runs")
        folder.mkdir(parents=True)
        (folder / "a.jsonl").write_text(json.dumps({"event": "summary", "stopped": True}) + "\n")
        path = folder / "b.jsonl"
        events = [{"event": "start", "selected": 2},
                  {"event": "case", "batch": 1, "id": KEYS[0], "status": "saved"},
                  {"event": "batch", "batch": 1, "stopped": False},
                  {"event": "case_start", "batch": 2, "id": KEYS[1], "time": "2026-12-16T01:02:03+00:00"}]
        log = "".join(json.dumps(event) + "\n" for event in events)
        path.write_text(log + '{"event":"case",')
        current = self.cli("--status")[0]["latest_run"]
        self.assertEqual((current["last_time"], current["last_event"]), (events[-1]["time"], "case_start"))
        self.assertEqual((current["selected"], current["processed"], current["batch"]), (2, 1, 2))
        self.assertEqual((current["state"], current["stopped"], current["invalid_lines"]), ("unconfirmed", None, 1))
        self.assertEqual(current["last_id"], KEYS[1])
        path.write_text(log + '{"event":"case","status":"saved"}\n{"event":"summary","stopped":false}\n')
        done = self.cli("--status")[0]["latest_run"]
        self.assertEqual((done["state"], done["stopped"], done["processed"]), ("completed", False, 2))
        self.run_cli.assert_not_called()

    def test_sample_is_stable_and_spans_each_catalog(self):
        ids = [f"INF-{i:04}" for i in range(30)] + [f"TRN-{i:04}" for i in range(10)]
        sample = kimi.sample(ids, 10)
        self.assertEqual(sample, kimi.sample(list(reversed(ids)), 10))
        self.assertEqual(len(set(sample)), 10)
        self.assertEqual(sum(k.startswith("INF-") for k in sample), 8)
        self.assertTrue({ids[0], ids[29], ids[30], ids[-1]} <= set(sample))
        self.assertEqual(kimi.sample([], 10), [])
        self.assertEqual(kimi.sample(ids[:1], 10), ids[:1])

    def test_interleaves_pending_at_every_batch_boundary(self):
        ids = [f"INF-{i:04}" for i in range(62)] + [f"TRN-{i:04}" for i in range(19)]
        mixed = kimi.interleave(ids)
        self.assertEqual(sorted(mixed), ids)
        for offset in range(0, len(mixed), 20):
            window = mixed[offset:offset + 20]
            self.assertLess(abs(sum(k.startswith("TRN-") for k in window) - len(window) * 19 / 81), 1)
        self.assertEqual(kimi.interleave([]), [])
        self.assertEqual(kimi.interleave(ids[:9]), ids[:9])

    def test_rejects_implicit_or_out_of_scope_runs(self):
        with redirect_stderr(io.StringIO()):
            for args in ([], ["--run"], ["--limit", "0"], ["--ids", "not-pending"],
                         ["--status", "--run"], ["--status", "--all-pending"], ["--status", "--limit", "1"],
                         ["--all-pending", "--ids", KEYS[0]], ["--all-pending", "--limit", "2"],
                         ["--all-pending", "--sample"], ["--all-pending", "--batch-size", "0"],
                         ["--ids", *KEYS, "--limit", "1"], ["--model", "remote/other", "--limit", "1"],
                         ["--model", "kimi-code/k3.1-pro-highspeed", "--all-pending", "--run"]):
                with self.assertRaises(SystemExit):
                    kimi.main(args)
        self.run_cli.assert_not_called()

    def test_command_is_isolated_and_each_answer_saved_immediately(self):
        workspaces = []

        def simulate(cmd, **kw):
            self.assertEqual(cmd, ["kimi", "--agent-file", cmd[2], "--skills-dir", cmd[4],
                                   "-m", "kimi-code/k3.1-pro", "--output-format",
                                   "stream-json", "-p", cmd[-1]])
            agent = Path(cmd[2]).read_text(encoding="utf8")
            self.assertTrue(agent.startswith(kimi.AGENT))
            self.assertIn("不得调用工具", agent)
            self.assertEqual(list(Path(cmd[4]).iterdir()), [])
            self.assertEqual(list(Path(kw["cwd"]).iterdir()), [])
            self.assertFalse(kw["shell"])
            self.assertEqual(kw["stderr"], subprocess.PIPE)
            self.assertEqual(kw["stdin"], subprocess.DEVNULL)
            workspaces.append(Path(kw["cwd"]))
            payload = json.loads(cmd[-1])
            self.assertNotIn("ignore-me", cmd[-1])
            self.assertEqual(payload["original"], {"mechanism": QUOTE, "notes": ["回访"]})
            key = payload["id"]
            if key == KEYS[1]:
                self.assertTrue(batch.candidate_path(KEYS[0]).exists())
            return process({"role": "user", "content": "ignored"},
                           {"role": "assistant", "content": "ignored", "tool_calls": [{"name": "tool"}]},
                           {"role": "assistant", "content": json.dumps(answer(key))},
                           {"role": "assistant", "content": ""}, {"role": "tool", "content": "ignored"})

        self.run_cli.side_effect = simulate
        records = self.cli("--limit", "2", "--sample", "--run")
        self.assertEqual(records[-1]["saved"], 2)
        self.assertTrue(all(not path.exists() for path in workspaces))
        self.assertEqual(self.cli("--limit", "2", "--sample", "--run")[-1]["skipped"], 2)
        self.assertEqual(self.run_cli.call_count, 2)
        self.assertEqual(self.cli("--limit", "1")[0]["requests"], 0)

    def test_strict_format_recovery_leaves_evidence_intact(self):
        graph = answer(KEYS[0])
        graph["limit"] = '保留原文中的方括号"]}'
        raw = json.dumps(graph)
        for value in (raw[:-1] + "]}", "```json\n" + raw + "\n```"):
            stream = process({"role": "assistant", "content": value}).stdout
            self.assertEqual(kimi.extract_answer(stream), graph)
        for value in (raw[:-1], raw + " 429", raw + " 多余文字"):
            with self.assertRaises(kimi.CLIError):
                kimi.extract_answer(process({"role": "assistant", "content": value}).stdout)

    def test_bad_graph_retained_for_review_but_not_retried_or_accepted(self):
        bad = answer(KEYS[0])
        bad["edges"][0][-1] = "凭空出现的证据"
        self.run_cli.side_effect = [
            process({"role": "assistant", "content": json.dumps(bad)}),
            process({"role": "assistant", "content": [{"type": "text", "text": json.dumps(answer(KEYS[1]))}]}),
        ]
        rows = self.cli("--ids", *KEYS, "--run", code=1)
        self.assertEqual(rows[1]["reason"], "unmatched_evidence:0:cause.behavior")
        self.assertEqual((rows[-1]["failed"], rows[-1]["saved"]), (1, 1))
        self.assertFalse(batch.candidate_path(KEYS[0]).exists())
        rejected = json.loads(kimi.rejected_path(KEYS[0]).read_text())
        self.assertEqual(rejected["graph"], bad)
        self.assertEqual(rejected["sha256"], lifecycle.read_source(KEYS[0])[1])
        self.assertEqual(self.cli("--all-pending")[0]["requests"], 0)
        self.assertEqual(self.cli("--ids", *KEYS, "--run")[-1]["skipped"], 2)
        self.assertEqual(self.run_cli.call_count, 2)
        with lifecycle.entry_path(KEYS[0]).open("a") as f:
            f.write("\n")
        self.assertEqual(self.cli("--all-pending")[0]["ids"], KEYS[:1])

    def test_sequential_windows_write_redacted_progress_and_resume(self):
        limited = process(code=1)
        limited.stderr = b"HTTP 429. private-stderr access-token"
        self.run_cli.side_effect = [
            process({"role": "assistant", "reasoning_content": "hidden-thought",
                     "content": json.dumps(answer(KEYS[0]))}),
            limited,
        ]
        records = self.cli("--run", "--all-pending", "--batch-size", "1", code=1)
        self.assertTrue(records[-1]["stopped"])
        self.assertEqual((records[-1]["saved"], records[-1]["failed"]), (1, 1))
        path = self.root / records[-1]["log"]
        self.assertEqual(path.parent, self.root / "data/lifecycle/kimi_runs")
        text = path.read_text(encoding="utf8")
        for private in ("private-stderr", "access-token", "hidden-thought", QUOTE):
            self.assertNotIn(private, text)
        events = [json.loads(line) for line in text.splitlines()]
        self.assertEqual([r["event"] for r in events],
                         ["start", "case_start", "case", "batch", "case_start", "case", "batch", "summary"])
        self.assertEqual(events[5]["reason"], "rate_limit")
        self.assertEqual(events[-1], records[-1])
        self.assertEqual(self.cli("--all-pending")[0]["ids"], KEYS[1:])
        self.assertFalse(kimi.rejected_path(KEYS[1]).exists())
        stopped = self.cli("--status")[0]["latest_run"]
        self.assertEqual((stopped["stopped"], stopped["stop_reason"]), (True, "rate_limit"))
        self.assertEqual((stopped["processed"], stopped["saved"], stopped["failed"]), (2, 1, 1))
        self.assertEqual(self.run_cli.call_count, 2)

    def test_subscription_and_unknown_errors_stop_before_next_case(self):
        cases = [(b"Subscription limit reached", "subscription_limit"),
                 (b"HTTP 429", "rate_limit"), (b"status: insufficient balance", "quota_exhausted"),
                 (b"Error: unknown error", "cli_error"), (b"502 Bad Gateway", "gateway_error")]
        for stderr, code in cases:
            self.run_cli.reset_mock()
            self.run_cli.return_value = process()
            self.run_cli.return_value.stderr = stderr
            records = self.cli("--run", "--all-pending", code=1)
            self.assertEqual(records[1]["reason"], code)
            self.assertEqual(records[-1]["remaining"], 1)
            self.run_cli.assert_called_once()
        self.assertFalse(batch.candidate_path(KEYS[0]).exists())

    def test_quota_error_or_nonzero_exit_stops_the_batch(self):
        for result in (process(code=9), process({"type": "error", "error": "limit"}),
                       process({"role": "assistant", "content": "quota exceeded"}), process()):
            self.run_cli.reset_mock()
            self.run_cli.return_value = result
            records = self.cli("--run", "--limit", "2", code=1)
            self.assertEqual((records[-1]["remaining"], records[-1]["failed"]), (1, 1))
            self.run_cli.assert_called_once()
        self.assertFalse(batch.candidate_path(KEYS[0]).exists())
        self.assertFalse(kimi.rejected_path(KEYS[0]).exists())


if __name__ == "__main__":
    unittest.main()
