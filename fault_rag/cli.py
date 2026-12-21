"""fault-rag CLI — JSON-on-stdout interface for agents."""

import argparse
import json
import os
import sys
import time

# CPU-only tool. On the 8-GPU box, the first forward pass probes the CUDA driver
# (torch.cuda.is_available() alone measured 3.2 s); hiding the GPUs before torch is
# imported cuts that to 0.3 s. setdefault, so an explicit setting still wins.
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")


def _print(obj):
    json.dump(obj, sys.stdout, ensure_ascii=False, indent=1)
    sys.stdout.write("\n")


def main(argv=None):
    p = argparse.ArgumentParser(
        prog="fault-rag",
        description="Hybrid BM25+bge-m3 retrieval over the inference/training "
                    "fault catalogs. All output is JSON.",
    )
    p.add_argument("--profile", help="active private profile name, or public for the public index")
    sub = p.add_subparsers(dest="cmd", required=True)
    from . import profile_cli
    profile_cli.register(sub)

    s = sub.add_parser("search", help="hybrid retrieval over catalog entries")
    s.add_argument("query")
    s.add_argument("--repo", help="source name (inference, training or a selected private pack)")
    s.add_argument("--category", help="cause subsystem (e.g. KV缓存, see `stats`) or neg_rejected / neg_blindspot / neg_appendix")
    s.add_argument("--pattern", help="fault pattern id (PAT-0042): only entries in that family")
    s.add_argument("--confidence", choices=["verified", "documented", "speculative"])
    s.add_argument("--topk", type=int, default=8)
    s.add_argument("--mode", choices=["hybrid", "dense", "bm25"], default="hybrid")
    s.add_argument("--no-neg", action="store_true",
                   help="exclude negative-doc chunks (rejected/blindspots/appendix)")
    s.add_argument("--include-pointers", action="store_true",
                   help="include pointer/meta entries in full-text search")
    s.add_argument("--full", action="store_true",
                   help="include complete fields instead of summary")
    s.add_argument("--no-rerank", action="store_true",
                   help="skip the cross-encoder stage (hybrid order only; several seconds faster)")

    l = sub.add_parser("lookup", help="exact ID, repo/ID, snake_name or alias")
    l.add_argument("query")

    r = sub.add_parser("related", help="walk cross-reference links of an entry")
    r.add_argument("query")
    r.add_argument("--depth", type=int, default=1)

    ri = sub.add_parser("reindex", help="re-parse catalogs and re-embed changes")
    ri.add_argument("--full", action="store_true", help="re-embed everything")
    ri.add_argument("--lexical", action="store_true",
                    help="build entries.jsonl + bm25.pkl only (no models needed; "
                         "dense search stays unavailable until a later reindex)")

    sub.add_parser("stats", help="index counts by repo/category/confidence")
    sub.add_parser("taxonomy", help="list categories with entry counts")

    args = p.parse_args(argv)

    import yaml
    from . import index, store
    try:
        if args.cmd in ("source", "profile"):
            if args.profile:
                p.error("use --profile with query commands only")
            old_mask = os.umask(0o077)
            try:
                _print(profile_cli.run(args))
            finally:
                os.umask(old_mask)
            return 0
        if args.cmd == "reindex":
            if args.profile and args.profile != "public":
                p.error("use profile build --lock NAME for a private profile")
            _print(index.build(full=args.full, lexical=args.lexical))
            return 0
        profile = args.profile or os.environ.get("FAULT_RAG_PROFILE")
        if not profile and os.getenv("FAULT_RAG_NO_EXTRA", "").lower() not in ("1", "true", "yes"):
            profile = store.config().get("default_profile")
        if profile and profile != "public":
            from .generations import active
            with index.using_index(active(profile)):
                return _query(args)
        return _query(args)
    except (ValueError, KeyError, OSError, yaml.YAMLError) as exc:
        print(f"fault-rag: {exc}", file=sys.stderr)
        return 1


def _query(args):
    from . import search as search_mod

    if args.cmd == "search":
        t0 = time.time()
        res = search_mod.search(
            args.query, topk=args.topk, mode=args.mode, repo=args.repo,
            category=args.category, confidence=args.confidence,
            include_neg=not args.no_neg,
            include_pointers=args.include_pointers, pattern=args.pattern,
            rerank=not args.no_rerank,
        )
        if args.full:
            from .search import _full, get_index

            idx = get_index()
            by_key = {(e["repo"], e["id"]): e for e in idx.entries}
            for rec in res:
                rec["fields"] = _full(by_key[(rec["repo"], rec["id"])])["fields"]
        _print({"query": args.query, "elapsed_ms": int((time.time() - t0) * 1000),
                "reranked": any(r["rerank_rank"] is not None for r in res),
                "results": res})
    elif args.cmd == "lookup":
        _print(search_mod.lookup(args.query))
    elif args.cmd == "related":
        _print(search_mod.related(args.query, depth=args.depth))
    elif args.cmd == "stats":
        _print(search_mod.stats())
    elif args.cmd == "taxonomy":
        st = search_mod.stats()
        _print(st["by_category"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
