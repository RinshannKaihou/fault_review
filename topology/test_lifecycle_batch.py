"""Batch contract tests. The HTTP transport is mocked in every test."""
from contextlib import ExitStack, redirect_stderr, redirect_stdout
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from urllib.error import HTTPError

from topology import lifecycle, lifecycle_batch as batch


IDS = ["TRN-9876", "INF-9877"]
RUN = ["--run", "--model", "test-model", "--limit", "2", "--workers", "1"]
QUOTE = "样本边界丢失导致监督范围偏离"


def graph(key):
    return {"id": key, "nodes": [["batch", "样本边界丢失"], ["loss", "监督范围偏离"]],
            "edges": [[0, 1, "导致", "cause.behavior", QUOTE]], "limit": "仅限合成用例。"}


def response(req, timeout):
    assert timeout > 0
    body = json.loads(req.data)
    source = json.loads(body["messages"][1]["content"])
    content = json.dumps(graph(source["id"]))
    return io.BytesIO(json.dumps({"choices": [{"message": {"content": content}}]}).encode())


class LifecycleBatchTests(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.root = Path(stack.enter_context(tempfile.TemporaryDirectory())).resolve()
        stack.enter_context(patch.object(lifecycle, "ROOT", self.root))
        stack.enter_context(patch.object(lifecycle, "CAT", self.root / "catalogs"))
        stack.enter_context(patch.object(lifecycle, "pending_ids", return_value=IDS))
        stack.enter_context(patch.dict(os.environ, {
            "JUDGE_API_URL": "https://example.invalid/v1/chat/completions",
            "JUDGE_API_KEY": "mock-token",
        }))
        self.http = stack.enter_context(patch.object(batch.request, "urlopen", side_effect=response))
        stack.enter_context(patch.object(batch.time, "sleep"))
        for key in IDS:
            source = {"id": key, "kind": "故障", "status": "active", "title": "合成",
                      "slug": "sample", "cause": {"objects": [], "behavior": QUOTE},
                      "effect": {"objects": ["训练信号"], "detail": "监督范围偏离"},
                      "labels": {"confidence": "documented"}}
            path = lifecycle.entry_path(key)
            path.parent.mkdir(parents=True)
            path.write_text(json.dumps(source), encoding="utf8")
        self.first = batch.candidate_path(IDS[0])

    def cli(self, *args, stdin="", code=0):
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err), patch("sys.stdin", io.StringIO(stdin)):
            self.assertEqual(batch.main(args), code, err.getvalue())
        self.assertNotIn("mock-token", out.getvalue() + err.getvalue())
        return [json.loads(line) for line in out.getvalue().splitlines()]

    def test_offline_roundtrip_and_invalidated_source(self):
        exported, = self.cli("--prepare", "--limit", "1")
        self.assertEqual(set(exported), {"id", "sha256", "instruction", "source"})
        key = exported["id"]
        row = {"id": key, "model": "human", "sha256": exported["sha256"], "graph": graph(key)}
        answers = json.dumps(row)
        imported, = self.cli("--import", "-", stdin=answers)
        self.assertEqual(imported["saved"], 1)
        self.assertEqual(json.loads(self.first.read_text()), row)
        self.assertEqual(self.cli("--import", "-", stdin=answers)[0]["skipped"], 1)
        self.assertEqual(self.cli("--status")[0]["ready"], 1)
        self.assertEqual([x["id"] for x in self.cli("--prepare")], IDS[1:])
        with lifecycle.entry_path(key).open("a") as f:
            f.write("\n")
        self.assertEqual(self.cli("--status")[0]["stale_or_invalid"], 1)
        self.assertEqual(self.cli("--import", "-", stdin=answers, code=1)[0]["failed"], 1)
        self.assertEqual([x["id"] for x in self.cli("--prepare")], IDS)
        self.http.assert_not_called()

    def test_rejects_malformed_unknown_or_unsupported_claims(self):
        key = IDS[0]
        row = {"id": key, "model": "agent", "sha256": lifecycle.read_source(key)[1], "graph": graph(key)}
        forged = graph(key)
        forged["edges"][0][-1] = "并无这段证据的断言"
        rows = [dict(row, id="../outside"), dict(row, graph=graph(IDS[1])),
                dict(row, sha256="stale"), dict(row, graph=forged)]
        result, = self.cli("--import", "-", stdin="!\n" + "\n".join(map(json.dumps, rows)), code=1)
        self.assertEqual(result["failed"], 5)
        self.assertFalse(self.first.parent.exists())
        self.http.assert_not_called()

    def test_explicit_opt_in_and_limits(self):
        with redirect_stderr(io.StringIO()):
            for args in ([], ["--run"], ["--run", "--model", "m"], ["--run", "--limit", "1"],
                         RUN + ["--workers", "9"], RUN + ["--token-budget", "100"]):
                with self.assertRaises(SystemExit):
                    batch.main(args)
            with patch.dict(os.environ, {}, clear=True), self.assertRaises(SystemExit):
                batch.main(RUN)
        self.http.assert_not_called()

    def test_retry_charges_budget_and_next_run_resumes(self):
        def gateway(req, timeout):
            if self.http.call_count == 1:
                raise HTTPError(req.full_url, 429, "busy", {}, None)
            return response(req, timeout)

        self.http.side_effect = gateway
        result, = self.cli(*RUN, "--token-budget", "8192", code=1)
        self.assertEqual(result, {"requests": 2, "output_tokens_reserved": 8192,
                                  "saved": 1, "failed": 0, "skipped": 0, "deferred": 1})
        req = self.http.call_args.args[0]
        self.assertEqual(req.get_header("Authorization"), "Bearer mock-token")
        self.assertEqual(json.loads(req.data)["model"], "test-model")
        self.assertNotIn(IDS[1], req.data.decode())
        self.assertEqual(self.cli(*RUN)[0]["saved"], 1)
        self.assertEqual(self.cli(*RUN)[0]["requests"], 0)
        self.assertEqual(self.http.call_count, 3)
        self.assertEqual(set(self.first.parent.glob("*")), {batch.candidate_path(k) for k in IDS})

    def test_budget_with_concurrent_workers(self):
        result, = self.cli(*RUN[:-2], "--workers", "2", "--token-budget", "4096", code=1)
        self.assertEqual((result["saved"], result["deferred"], self.http.call_count), (1, 1, 1))

    def test_changed_source_during_request_is_not_saved(self):
        def gateway(req, timeout):
            with lifecycle.entry_path(IDS[0]).open("a") as f:
                f.write("\n")
            return response(req, timeout)

        self.http.side_effect = gateway
        result, = self.cli(*RUN, code=1)
        self.assertEqual((result["saved"], result["failed"]), (1, 1))
        self.assertFalse(self.first.exists())

    def test_invalid_gateway_answer_cannot_poison_cache(self):
        self.http.side_effect = lambda *a, **kw: io.BytesIO(b'{"choices":[{"message":{"content":"{}"}}]}')
        result, = self.cli(*RUN, code=1)
        self.assertEqual(result["failed"], 2)
        self.assertFalse(self.first.parent.exists())

    def test_stale_prompt_and_large_input_never_sent(self):
        stale, large = map(lifecycle.prompt_item, IDS)
        stale["sha256"] = "old-version"
        large["instruction"] = "x" * batch.MAX_REQUEST_BYTES
        with patch.object(lifecycle, "prompt_item", side_effect=[stale, large]):
            result, = self.cli(*RUN, code=1)
        self.assertEqual((result["failed"], result["requests"]), (2, 0))
        self.http.assert_not_called()

    def test_bad_cache_replaced_only_by_valid_answer(self):
        self.first.parent.mkdir(parents=True)
        self.first.write_text("{")
        self.assertEqual(self.cli("--status")[0]["stale_or_invalid"], 1)
        self.http.side_effect = HTTPError("https://example.invalid", 400, "bad request", {}, None)
        result, = self.cli(*RUN, code=1)
        self.assertEqual(result["requests"], 2)
        self.assertEqual(self.first.read_text(), "{")
        self.http.side_effect = response
        self.assertEqual(self.cli(*RUN)[0]["saved"], 2)
        self.assertEqual(json.loads(self.first.read_text())["graph"], graph(IDS[0]))

    def test_symlink_cannot_redirect_candidate_writes(self):
        (self.root / "data").symlink_to(self.root / "catalogs", target_is_directory=True)
        with self.assertRaises(ValueError):
            batch.candidate_path(IDS[0])
        self.assertFalse((self.root / "catalogs" / "lifecycle").exists())


if __name__ == "__main__":
    unittest.main()
