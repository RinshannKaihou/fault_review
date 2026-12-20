"""Offline tests. No Kimi process is started."""
from contextlib import ExitStack, redirect_stderr, redirect_stdout
import io
import json
from pathlib import Path
import subprocess
import tempfile
import threading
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
        self.pending = resources.enter_context(patch.object(lifecycle, "pending_ids", return_value=KEYS))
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

    def pending_window(self, start, size=15):
        source, _ = lifecycle.read_source(KEYS[0])
        keys = [f"{'TRN' if i % 3 == 0 else 'INF'}-{start + i:04}" for i in range(size)]
        for key in keys:
            lifecycle.entry_path(key).write_text(json.dumps(dict(source, id=key)), encoding="utf8")
        self.pending.return_value = keys
        return kimi.interleave(keys)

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

    def test_profile_must_still_be_standard_max_for_each_case(self):
        with patch.object(kimi, "check_max_profile", side_effect=[
                None, None, kimi.CLIError("nonstandard_model_or_effort")]):
            self.run_cli.return_value = process({"role": "assistant", "content": json.dumps(answer(KEYS[0]))})
            summary = self.cli("--run", "--all-pending", "--require-max", code=1)[-1]
        self.assertEqual((summary["saved"], summary["reason"]), (1, "nonstandard_model_or_effort"))
        self.run_cli.assert_called_once()

    def test_max_guard_rejects_fast_alias_and_lower_effort(self):
        import sys
        if sys.version_info < (3, 11):
            self.skipTest("max guard requires tomllib")
        with patch.object(Path, "home", return_value=self.root):
            config = self.root / ".kimi-code/config.toml"
            config.parent.mkdir()
            for model, effort in [("k3.1-pro-highspeed", "max"), ("k3.1-pro", "high"), ("k3.1-pro", "max")]:
                config.write_text('[models."kimi-code/k3.1-pro"]\nprovider = "managed:kimi-code"\n'
                                  f'model = "{model}"\n[thinking]\nenabled = true\neffort = "{effort}"\n')
                if model == "k3.1-pro" and effort == "max":
                    self.assertEqual(self.cli("--require-max", "--limit", "1")[0]["effort"], "max")
                else:
                    with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                        kimi.main(["--run", "--require-max", "--limit", "1"])
        self.run_cli.assert_not_called()

    def test_single_writer_stop_and_resume(self):
        def during_call(*args, **kw):
            self.assertEqual(kimi.latest_run()["state"], "running")
            self.assertEqual(kimi.latest_run()["in_flight"], KEYS[:1])
            self.assertEqual(self.cli("--run", "--all-pending", code=1)[-1]["error"], "already_running")
            self.assertEqual(self.cli("--stop")[0]["state"], "draining")
            self.assertEqual(kimi.latest_run()["state"], "draining")
            return process({"role":"assistant", "content":json.dumps(answer(KEYS[0]))})
        self.run_cli.side_effect = during_call
        summary = self.cli("--run", "--all-pending", code=1)[-1]
        self.assertEqual((summary["saved"], summary["reason"]), (1, "user_pause"))
        self.run_cli.assert_called_once()
        self.assertEqual(self.cli("--stop")[0]["state"], "idle")
        self.assertEqual(self.cli("--all-pending")[0]["ids"], KEYS[1:])

    def test_invalid_worker_count_never_starts_a_request(self):
        for workers in ("-1", "0", "6", "1.5"):
            with self.subTest(workers=workers), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                kimi.main(["--run", "--workers", workers, "--all-pending"])
        self.run_cli.assert_not_called()
        self.assertFalse((self.root / "data").exists())

    def test_worker_limit_and_exactly_once_across_batches(self):
        for workers in range(1, 6):
            with self.subTest(workers=workers):
                keys = self.pending_window(9000 + 100 * workers)
                first_wave = threading.Barrier(workers, timeout=5)
                lock = threading.Lock()
                started = []
                active = peak = 0

                def simulate(cmd, **kw):
                    nonlocal active, peak
                    key = json.loads(cmd[-1])["id"]
                    with lock:
                        started.append(key)
                        active += 1
                        peak = max(peak, active)
                        first = len(started) <= workers
                    try:
                        if first:
                            first_wave.wait()
                        return process({"role": "assistant", "content": json.dumps(answer(key))})
                    finally:
                        with lock:
                            active -= 1

                self.run_cli.side_effect = simulate
                rows = self.cli("--run", "--workers", str(workers), "--all-pending", "--batch-size", "7")
                self.assertEqual(peak, workers)
                self.assertCountEqual(started, keys)
                self.assertEqual([r["saved"] for r in rows if r.get("event") == "batch"], [7, 7, 1])
                self.assertEqual((rows[-1]["saved"], rows[-1]["remaining"], rows[-1]["stopped"]),
                                 (len(keys), 0, False))
                events = [json.loads(line) for line in (self.root / rows[-1]["log"]).read_text().splitlines()]
                self.assertEqual(events[0]["workers"], workers)
                for event in ("case_start", "case"):
                    self.assertCountEqual([(r["batch"], r["id"]) for r in events if r["event"] == event],
                                          [(i // 7 + 1, key) for i, key in enumerate(keys)])
                self.assertEqual(self.cli("--all-pending")[0]["requests"], 0)

    def test_quota_stops_dispatch_but_keeps_inflight_results_and_reason(self):
        for start, diagnostic, reason in ((9600, b"HTTP 429", "rate_limit"),
                                          (9700, b"Subscription limit reached", "subscription_limit")):
            with self.subTest(reason=reason):
                keys = self.pending_window(start)
                # The third submission fails first, before either earlier request finishes.
                limited = keys[2]
                saved = [key for key in keys[:5] if key != limited]
                first_wave = threading.Barrier(5, timeout=5)
                failure_logged = threading.Event()
                emit = kimi.emit
                progress = []

                def observe(**row):
                    emit(**row)
                    if row.get("event") == "case":
                        progress.append(kimi.latest_run()["stop_reason"])
                        if row["status"] == "failed":
                            failure_logged.set()

                def simulate(cmd, **kw):
                    key = json.loads(cmd[-1])["id"]
                    if key in keys[:5]:
                        first_wave.wait()
                    if key == limited:
                        result = process(code=1)
                        result.stderr = diagnostic + b" private-stderr"
                        return result
                    # Finish other calls strictly after the error, independent of thread timing.
                    self.assertTrue(failure_logged.wait(5))
                    return process({"role": "assistant", "content": json.dumps(answer(key))})

                self.run_cli.reset_mock()
                self.run_cli.side_effect = simulate
                with patch.object(kimi, "emit", observe):
                    rows = self.cli("--run", "--workers", "5", "--all-pending", "--batch-size", "7", code=1)
                self.assertCountEqual([json.loads(c.args[0][-1])["id"] for c in self.run_cli.call_args_list],
                                      keys[:5])
                summary = rows[-1]
                self.assertEqual((summary["stopped"], summary["saved"], summary["failed"], summary["remaining"]),
                                 (True, 4, 1, len(keys) - 5))
                events = [json.loads(line) for line in (self.root / summary["log"]).read_text().splitlines()]
                cases = [r for r in events if r["event"] == "case"]
                self.assertEqual((cases[0]["id"], cases[0]["reason"]), (limited, reason))
                self.assertCountEqual([r["id"] for r in cases[1:] if r["status"] == "saved"], saved)
                self.assertEqual(progress, [reason] * 5)
                self.assertEqual(events[-1], summary)
                status = self.cli("--status")[0]["latest_run"]
                self.assertEqual((status["stopped"], status["stop_reason"], status["processed"]),
                                 (True, reason, 5))
                self.assertCountEqual(self.cli("--all-pending")[0]["ids"], [limited, *keys[5:]])
                for key in saved:
                    self.assertEqual(json.loads(batch.candidate_path(key).read_text())["graph"], answer(key))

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
