import test from "node:test";
import assert from "node:assert/strict";
import { Index } from "../web/src/search.js";

const docs = ["lab", "ops"].map(repo => ({
  repo, id: "OPS-0001", pattern: "PAT-OPS-0001", name: "queue_stall",
  aliases: ["same_alias", "OPS-0099"], title: "queue stall",
  links: [{ kind: "cross", id: "OPS-0001", repo: repo === "lab" ? "ops" : "lab" }],
}));
const index = new Index(docs, { n: 2, k1: 1.5, b: 0.75, avgdl: 1, dl: [1, 1],
                               postings: { queue: [0, 1, 1, 1] } });

test("local identifiers are qualified in the result set and graph traversal", () => {
  assert.deepEqual(index.lookup("OPS-0001"), [0, 1]);
  assert.deepEqual(index.lookup("same_alias"), [0, 1]);
  assert.deepEqual(index.exactLookup("ops/OPS-0001"), [1]);
  assert.deepEqual(index.lookup("elsewhere/OPS-0001"), []);
  assert.deepEqual(index.lookup("OPS-0099"), []);
  assert.deepEqual(index.exactLookup("OPS-0099"), []);
  assert.throws(() => index.related("OPS-0001"), /Ambiguous/);
  assert.throws(() => index.related("queue_stall"), /Ambiguous/);
  assert.deepEqual(index.related("ops/OPS-0001", 2), [{ row: 0, link_kind: "cross" }]);
});

test("identical filters and tied ranks stay source-specific", () => {
  assert.deepEqual(index.search("queue").map(row => row.repo), ["lab", "ops"]);
  assert.deepEqual(index.filter({ repo: "lab", pattern: "PAT-OPS-0001" }), [0]);
  assert.deepEqual(index.filter({ pattern: "ops/PAT-OPS-0001" }), [1]);
  assert.throws(() => index.filter({ pattern: "PAT-OPS-0001" }), /Ambiguous/);
});

test("slashes in names, aliases and substrings stay searchable without fuzzy ID fallback", () => {
  const rows = new Index([{ ...docs[0], name: "report bf16/fp16 conversion",
    aliases: ["Data/IO", "other/OPS-0001"] }], { postings: {} });
  assert.deepEqual(rows.exactLookup("report bf16/fp16 conversion"), [0]);
  assert.deepEqual(rows.exactLookup("Data/IO"), [0]);
  assert.deepEqual(rows.exactLookup("bf16/fp16"), []);
  assert.deepEqual(rows.lookup("bf16/fp16"), [0]);
  assert.deepEqual(rows.lookup("other/OPS-0001"), []);
});
