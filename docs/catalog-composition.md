# Composable fault catalogs

Keep one checkout of the retrieval engine. Prepare each additional source once, release its reviewed records as a **pack**, and select packs in a **profile**. A profile has a small desired lock and an independently activated search index. Adding a source requires no source-specific code in the public repository and no branch per combination.

For a public snapshot X and compatible releases A, B and Y, the following operations produce the same corpus.

```text
X → add A → add B → add Y
X → add B → add Y → add A       =  X + { A, B, Y }
X → add Y, A and B together
```

**First time here?** Follow the [model-free walkthrough in the README](../README.md#组合私有编目) or use the English instructions below. You can work directly from a fresh clone without a public index.

| Starting point | Next step |
| --- | --- |
| Raw tickets, reports or notes | [Prepare and review one source](#prepare-one-source) |
| Reviewed entry YAML | [Adopt an existing directory](#from-an-existing-curated-directory) |
| Released directory containing `catalog.json` | [Add the pack to a new or existing profile](#extend-an-installation) |
| New version of a source already in your profile | [Update its pin](#update-remove-refresh-and-roll-back) |

```mermaid
flowchart TB
  subgraph Public["Public checkout"]
    X["Vendored snapshot X"] --> PublicBuild["Public CLI and Pages"]
  end
  subgraph Author["Source owner"]
    Y["Raw source Y"] --> Drafts["Extract and review drafts"]
    Drafts -->|Approved| Pack["Release Y once"]
    Drafts -->|Hold| Pending["Keep drafts in the workspace"]
  end
  subgraph Deployment["Private home"]
    X --> Base["Freeze X"]
    Base --> Lock["Desired profile lock"]
    Existing["Released packs A and B"] --> Lock
    Pack --> Lock
    Lock --> Build["Resolve links, index and test"]
    Build -->|Pass| Generation["Verified generation"]
    Generation -->|Activate| Active["CURRENT"]
    Active --> Query["CLI and optional private site"]
  end
```

## File layout

There are two roots. The launcher `fault-rag` is an executable, `fault_rag/` is its Python package, and `~/.fault-rag/` is the default private home. Set `FAULT_RAG_HOME` to use a private volume outside the checkout. Relative input paths passed to the launcher are resolved from the calling directory.

```text
fault_review/                               public Git checkout
  fault-rag                                 Bash entry point
  fault_rag/                                reader, importers, composition and CLI
  normalize/                                validator and vocabulary
  catalogs/                                 vendored, read-only X
    SOURCES.txt
    inference/                              entries, patterns, negatives, ID registry
    training/
  docs/lifecycle-graph/sources.lock.json     graph evidence pins for X
  eval/                                     public retrieval cases and gates
  tests/                                    synthetic composition tests
  models/                                   ignored local weights shared by builds
  data/                                     ignored public CLI index
  web/dist/                                 ignored public site output
```

```text
~/.fault-rag/                               private, outside the checkout
  config.toml                               optional local settings
  sources/ops/                              authoring workspace for one source
    recipe.yaml                             source name, adapter and field mapping
    snapshots/<digest>/                     original export and attachments
    registry.jsonl                          source keys, issue slots, revisions, evidence
    decisions.jsonl                         review actions and approved digests
    drafts/                                 editable candidates
    approved/                               reviewed entries and supporting files
    releases.jsonl                          source release history
  store/                                    immutable, shared between profiles
    bases/<digest>/catalogs/                frozen public snapshot
    engines/<digest>.json                   code and model fingerprints, build options
    policies/<digest>.json                  audience and optional allowlist
    packs/ops/<digest>/                     one reviewed release
      catalog.json                          versioned manifest
      entries/<id>.yaml                     active, merged or retired records
      lineage.jsonl                         source locators for released records
      negatives/<id>.md                     optional negative findings
      patterns/<id>.yaml                    optional families
      graphs/<id>.json                      optional reviewed lifecycle graphs
      relations.jsonl                       optional cross-source assertions
      eval/cases.jsonl                      optional source-owned retrieval cases
  profiles/
    team/profile.lock.json                  desired combination
    pilot/profile.lock.json                 a different combination
  state/team/
    CURRENT                                 active generation key
    candidates/                             parent observed by each build
    history/                                previously activated generations
  generations/<key>/                        one checked build per distinct lock
    profile.lock.json                       exact inputs used by this generation
    index/
      entries.jsonl                         projected rows and resolved links
      inactive.json                         retired and merged records
      bm25.pkl                              corpus-wide term frequencies and lengths
      embeddings.npy                        neural builds only
      meta.json                             row counts and corpus digest
    reports/links.json                      dormant relations
    reports/checks.json                     private evaluation results
    web/                                    optional private keyword site and graph
    verified.json                           generation and artifact digests
  cache/<policy>/<model>/                   reusable private vectors by input digest
  cache/model-verification/                 local file checks for the selected runtime
  reports/failed/<key>.json                 latest failed retrieval gate for a lock
```

Digest directories use the full hexadecimal portion of each SHA-256 pin. The author retains the workspace. Consumers need only the reviewed pack directories and the inputs named by their lock. A citation resolves to the retained file in `store/` even after a public `git pull` or a new source release. Keep active and rollback inputs, review ledgers and source snapshots in protected storage.

## Prepare one source

Run the examples in one Bash session from the root of your clone. Use Python 3.10+ on a POSIX filesystem with file locking and atomic rename. For keyword search, install the following dependencies once. Add `pypdf` for PDF input.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install "numpy>=1.24" "jieba>=0.42" "PyYAML>=6" "tomli>=2"
```

The example uses a synthetic ticket and a new source named `ops`. Set `FAULT_RAG_HOME` to a private directory **outside** the clone. For a disposable tutorial, run `export FAULT_RAG_HOME="$(mktemp -d)"` first. Keep the same home for every command in the walkthrough.

### From a raw export

```bash
export FAULT_RAG_HOME="${FAULT_RAG_HOME:-$HOME/.fault-rag}"
./fault-rag source init ops --adapter csv --prefix OPS
workspace="$FAULT_RAG_HOME/sources/ops"

# Example snapshot directory with one small table.
snapshot=$(mktemp -d)
printf 'id,symptom\ncase-73,Worker stalls after restart\n' > "$snapshot/issues.csv"
./fault-rag source prepare --recipe "$workspace/recipe.yaml" --snapshot "$snapshot"
./fault-rag source status ops
```

The default CSV recipe reads `id` and `symptom`. Edit the recipe before preparation to map different columns. Pass a single file to `--snapshot` to exclude its siblings. Pass a directory to include attachments. A single table is detected automatically. Use `input` to choose one when several are present. An attachment column contains a relative path within the snapshot directory. For example, this recipe maps ticket numbers and supporting documents.

```yaml
source: ops
owner: ops
prefix: OPS
adapter: csv-with-attachments/v1
input: tickets.csv
record_key: ticket
fields:
  title: summary
  observation: symptom
  mechanism: cause
  remediation: fix
  evidence: report
```

| Adapter | Input contract |
| --- | --- |
| `csv`, `csv-with-attachments/v1` | UTF-8 table with a unique, stable record key. The latter example maps an attachment column. |
| `json`, `jsonl` | Array of flat objects or one object per line. Use the same field mapping as CSV. |
| `documents` | A directory of Markdown, plain text or text-bearing PDF files. Each relative path is a stable key. A rename creates a new candidate. |

Provide durable keys for keyless spreadsheets before import. Avoid row numbers and mutable titles. For other formats, first export to a supported layout or implement an offline adapter in [adapters.py](../fault_rag/adapters.py). The adapter yields a key, mapped fields, evidence spans and any blocking reasons. The reader only consumes released data.

Map `observation` for every table. Optional mappings include `title`, `mechanism`, `remediation`, `trigger_surface`, `signature`, `repro`, `detect`, `subsystem`, `stack`, `component`, `source` and `evidence`. An attachment's extracted text appears in the draft notes. Review it for material that should stay private to the author before releasing the entry.

Preparation freezes the input, generates candidate YAML with `pending_audit`, and records the source locator and digest. It preserves attributable text under `original` and uses placeholders for missing information. PDFs include page markers. Supply a reviewed transcript for scanned documents. A missing referenced attachment blocks approval. Inspect the draft reported by `source status`, verify the evidence, edit the extracted fields and set the appropriate confidence before approving.

```bash
# Run only after reviewing the draft. The first record in a new ops workspace has this ID.
./fault-rag source review ops OPS-0001 --action approve
./fault-rag source check ops
OPS_PACK="$(./fault-rag source release ops | python -c 'import json,sys; print(json.load(sys.stdin)["path"])')"
printf '%s\n' "$OPS_PACK"
```

The command saves the released directory in `OPS_PACK`. Continue with [Extend an installation](#extend-an-installation) to make the record searchable. Run `./fault-rag source release ops` without the pipe to see the full JSON response with `repo`, `pin` and `path`. Repeating the release with the same approved inputs returns the same pin.

Both `source check` and `source release` validate local relation targets, reviewed assertions and evaluation labels. A graph for the current entry must bind its quoted evidence even when the profile has no web site. A stale graph produces a warning and the site falls back to the basic view. Cross-source labels and links are resolved against the selected releases at build time.

| Review action | Effect |
| --- | --- |
| `approve` | Validate and freeze the reviewed draft. Supply `--file edited.yaml` to use a separate edit. |
| `split --slot cleanup` | Create a second draft with its own ID for a distinct fault in the same report. Review both. |
| `negative --reason "..."` | Record a searchable negative finding, flagged with `neg=true`. |
| `exclude --reason "..."` | Keep an out-of-scope candidate in the ledger only. |
| `merge --into OPS-0001 --reason "..."` | Preserve a redirect to a source-local record. A cycle or inactive final target fails validation. |
| `retire --reason "..."` | Preserve an inactive record for exact lookup diagnostics. |

Re-run `prepare` against the same workspace for each revision. The registry preserves IDs by source key and issue slot across reordering and edits. An absent record stays in the registry. Changed evidence gets a new draft, with earlier drafts retained. Revised previously published records require a new decision before the next release. The previous release remains usable. New pending candidates stay out of the pack.

### From an existing curated directory

```bash
./fault-rag source inventory
./fault-rag source adopt lab /private/export/lab
./fault-rag source status lab
./fault-rag source check lab
./fault-rag source release lab
```

Inventory reports legacy `local_catalogs/` directories and `FAULT_RAG_EXTRA_CATALOGS` mounts, including missing and conflicting paths. The public reader ignores those mounts. Adopt each selected directory once under a unique source name. Adoption assumes the existing active records have already been reviewed. It copies reviewed YAML, preserves existing IDs and aliases, separates drafts, and leaves the original untouched. Legacy `rejected.md` and `blindspots.md` keep their historical chunk boundaries, including an introductory chunk when present. Use per-finding files for new negatives.

## Extend an installation

If you followed the raw example, `OPS_PACK` is already set. For a pack received through a trusted private channel, set `OPS_PACK=/absolute/path/to/pack` to the directory containing `catalog.json`. Substitute its source name, ID and search terms in the queries below.

Start from X once. If you already have a profile such as X-A, skip `init` and use that name after `--from`. Check `./fault-rag profile show team` first. The new profile inherits the **desired** lock, which may differ from the active generation after a pending update or a rollback.

```bash
./fault-rag profile init --name team --lexical
./fault-rag profile add --from team --pack "$OPS_PACK" --out pilot
./fault-rag profile build --lock pilot --check
./fault-rag profile activate --name pilot
./fault-rag profile show pilot
./fault-rag --profile pilot stats
./fault-rag --profile pilot search "worker stalls" --repo ops --mode bm25
./fault-rag --profile pilot lookup ops/OPS-0001
```

For the single-ticket example, check that `active` equals `desired`, `stats` reports `by_repo.ops` equal to `1`, and both queries return the approved record. If the build fails, inspect the error before activation. The previous live profile remains usable. The separate `./fault-rag --profile public stats` command needs a public index built with `./fault-rag reindex --lexical` or `./fault-rag reindex`.

`--out pilot` derives a new desired lock and leaves `team` untouched. Omit `--out` to edit the desired lock in place. Repeat `--pack` for a batch. A name resolves to `profiles/<name>/profile.lock.json`. The lock arguments also accept explicit JSON paths outside the checkout. Use `profile activate --name pilot --lock /private/path/profile.lock.json` for such a lock.

Omit `--lexical` to use the installed embedding and reranking models. A lexical profile supports BM25, lookup, related, stats and taxonomy. The optional `--web` site uses local keyword retrieval and a lifecycle graph. It has no semantic model download. Find the active site directory in `profile show`. Anyone who can read that directory can read the entire combination.

### Move a combination to another private home

Use a single released directory to share Y. To transfer an existing X-A-B combination, export the desired lock and its exact snapshot, descriptors and selected packs. Choose a new directory on a private volume. The bundle excludes raw exports, drafts, other releases, credentials, generated indexes and model weights.

```bash
# Sender
./fault-rag profile export --lock team --out /private/transfer/team

# Recipient with the matching engine, models and audience
./fault-rag profile import --bundle /private/transfer/team --name team --expected "$GENERATION"
./fault-rag profile add --from team --out pilot --pack "$OPS_PACK"
./fault-rag profile build --lock pilot --check
./fault-rag profile activate --name pilot
```

Obtain the export's generation key through a trusted channel for `--expected`. The directory is plaintext. Import verifies input digests, dependencies, engine compatibility, local policy and the destination lock before installing bundle contents. Each recipient builds and activates locally.

### Update, remove, refresh and roll back

```bash
# Supply the current full sha256:... pin from profile show.
./fault-rag profile update --from pilot --expected "$OLD_PIN" --pack "$NEW_OPS_PACK"
./fault-rag profile build --lock pilot --check
./fault-rag profile activate --name pilot

# Derive a different combination, or refresh the public base and engine.
./fault-rag profile remove --from pilot --repo ops --out reduced
./fault-rag profile refresh --from pilot --neural --web
./fault-rag profile build --lock pilot --check
./fault-rag profile activate --name pilot

# Select a previously activated, still compatible and authorized generation.
./fault-rag profile rollback --name pilot --generation "$PREVIOUS_KEY"
```

An update checks the expected old pack pin and owner. Refresh replaces the base and engine pins with the current checkout and installed assets. It keeps the pack pins. Use `--lexical`, `--neural`, `--web` or `--no-web` to change build options on refresh. Rollback changes the live pointer and preserves the desired lock. Keep the corresponding code and model versions available for rollback. Use `profile show` to compare `active` and `desired`.

The [model manifest](../fault_rag/model_pins.json) pairs the tested fp32 revisions of [BGE-M3](https://huggingface.co/BAAI/bge-m3) and [the reranker](https://huggingface.co/BAAI/bge-reranker-v2-m3) with their [ONNX embedding](https://huggingface.co/onnx-community/bge-m3-ONNX) and [ONNX reranking](https://huggingface.co/onnx-community/bge-reranker-v2-m3-ONNX) exports. The downloader selects these revisions. Either format can reproduce the same profile and vector cache keys on a machine with just that runtime. An unrecognized model or tokenizer keeps its own exact file hashes. Installing another runtime alongside the selected one leaves the current pin unchanged.

Neural builds and activation verify the selected model files by SHA-256. Queries reuse a local record of verified hashes and recheck files whose device, inode, size or timestamps changed. This record lives outside exported bundles. Refresh and rebuild after changing the engine or switching to a different model revision. A retrieval gate failure leaves a private report in `reports/failed/`. Inspect the affected rankings before changing the data or configuration.

## Composition rules

The lock is compact, sorted UTF-8 JSON. This abbreviated example shows a profile with two packs.

```json
{
  "format": 1,
  "base": "sha256:…",
  "engine": "sha256:…",
  "policy": "sha256:…",
  "packs": {"lab": "sha256:…", "ops": "sha256:…"}
}
```

[Profile composition](../fault_rag/profiles.py) uses set union with one pin per source name. For fixed base, engine and policy, addition is commutative, associative and idempotent. Adding the same pin twice is harmless. A second version of the same source conflicts in either order. Paths, credentials, nicknames, timestamps and insertion order stay out of locks. A tree digest covers the map of relative paths to content digests. The generation key is the SHA-256 digest of the canonical lock.

1. **Resolve the inputs.** Verify the lock, policy, immutable snapshot, release digests, owners, vocabulary and dependencies. The frozen base covers actual vendored inputs including `catalogs/SOURCES.txt`. The engine pin covers the implementation, vocabulary, build options and model files when applicable.
2. **Build one corpus.** Preserve the public reader's row order and append additional rows sorted by source and ID. Collect visible identities, resolve links, mark name collisions and build corpus-wide BM25 statistics. Reuse validated public vectors and cache private vectors by policy, model and exact embedding text. Identical pins yield the same logical corpus, links and order. Timings and absolute citation paths are machine-local.
3. **Check before activation.** Stage and verify the artifact inventory. Validate row counts, citation files, links and vector alignment. Optional `eval/cases.jsonl` files follow the [public case format](../eval/README.md). Check source-local labels with and without their source filter, and cross-source labels in the combined corpus. Each probe requires a top-ten hit. Lexical builds use BM25. Neural builds also run both public retrieval gates on the mixed corpus using the existing baselines and exemptions. A failed build leaves the live pointer unchanged.
4. **Activate once.** A named build records its current parent. Activation verifies the generation, checks for concurrent changes and atomically replaces `CURRENT`. An optional `--expected` generation guards activation and rollback. A query binds a single generation, including its inactive records. A missing or damaged index causes an error. Matching locks share a generation.

## Identity and relationships

The key is **(repo, id)**. Reserve `inference` and `training` for the public catalogs. The negative ID prefixes `NEG-INF-`, `NEG-REJECTED-` and `NEG-BLINDSPOTS-` also belong to those catalogs. Source names start with a lowercase ASCII letter and can contain lowercase ASCII letters, digits, underscores and hyphens, up to 63 characters. Keep the source name stable. Two sources may both contain `OPS-0001`. Bare lookup returns both, while an ambiguous traversal needs `related lab/OPS-0001`. Use `--pattern lab/PAT-OPS-0001` for a shared pattern number. Preserve the source, local ID, slug, confidence and file in citations.

Use qualified targets for cross-source links. The two public ID prefixes retain their historical meaning. Other bare IDs resolve locally. A local reference must resolve. Add a list such as `requires: [lab]` to a recipe for mandatory dependencies. An optional absent endpoint leaves a dormant diagnostic and stays out of projected relations. A new combination can activate it without rewriting the source. `var` and `cross` links are navigable in both directions. Narrative mentions are directional. A link or shared family alone does not establish a verified common mechanism.

A third pack can hold reviewed assertions without owning either endpoint. Place `relations.jsonl` under its `approved/` directory and release it normally. Each line is an object like this example, with full file digests for both reviewed endpoints.

```json
{"source":{"repo":"ops","id":"OPS-0001"},"target":{"repo":"lab","id":"OPS-0001"},"kind":"cross","evidence":"Reviewed restart paths","source_digest":"sha256:…","target_digest":"sha256:…"}
```

A changed endpoint blocks the assertion until review. Reviewed detailed graphs use the [lifecycle contract](lifecycle-graph/README.md) and entry digests. A missing or outdated detailed graph falls back to the available structured fields.

## Access and publication

The default query profile is `public`. An explicit `--profile` takes precedence over `FAULT_RAG_PROFILE` and then the optional local default in `config.toml`. A minimal example restricts a machine to one audience and two sources.

```toml
audience = "research"
allow = ["lab", "ops"]
default_profile = "pilot"

[owners]
lab = "lab"
ops = "ops"
```

Configure the audience before creating a profile. `profile init --allow lab --allow ops` also pins a per-profile limit. Owner names are local consistency checks. The operator must establish trust in transferred packs. Use filesystem permissions and separate homes or volumes for separate audiences. A query filter cannot enforce access control. Review prose, evidence and attachments for sensitive information before release.

Public `reindex`, sync scripts, public evaluation and Pages use X only. The Pages gate checks the file inventory, projected rows, entry details, links, lexical index and vector dimensions against a public build. Keep private locks, releases, caches, sites and evaluation output outside the checkout. For a source distribution use `git archive` from a reviewed commit. Archiving a working directory also picks up ignored files, including any old locally built site.

## Verification

```bash
python3 -m unittest discover -s tests -p test_overlay.py
python3 -m unittest discover -s tests -p test_profiles.py
node --test tests/*.test.mjs
```

The tests use temporary synthetic sources. They cover all six orders of three packs, batched and repeated addition, conflicts, cross-machine paths, review history, dormant links, stale assertions, private sites, damaged indexes, update and rollback. Follow the [release gates](../README.md#评测门禁与网页版) for the public checkout.
