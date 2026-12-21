"""Argument definitions for source authors and private deployment owners."""
import argparse


def register(commands):
    source = commands.add_parser("source", help="prepare, review and release a private source")
    sub = source.add_subparsers(dest="action", required=True)
    sub.add_parser("inventory", help="report legacy mounts without indexing them")
    init = sub.add_parser("init", help="create a private source workspace")
    init.add_argument("name")
    init.add_argument("--adapter", choices=("csv", "csv-with-attachments/v1", "json", "jsonl", "documents"),
                      default="csv")
    init.add_argument("--prefix", default="CASE")
    init.add_argument("--owner")
    adopt = sub.add_parser("adopt", help="copy a reviewed catalog into a new workspace")
    adopt.add_argument("name")
    adopt.add_argument("directory")
    adopt.add_argument("--owner")
    prepare = sub.add_parser("prepare", help="freeze a raw snapshot and write drafts")
    prepare.add_argument("--recipe", required=True)
    prepare.add_argument("--snapshot", required=True, help="one input file or an export directory")
    sub.add_parser("status", help="show unreviewed drafts and missing evidence").add_argument("source")
    review = sub.add_parser("review", help="record a source owner's disposition")
    review.add_argument("source")
    review.add_argument("id")
    review.add_argument("--action", dest="decision", required=True,
                        choices=("approve", "negative", "exclude", "split", "merge", "retire"))
    review.add_argument("--reason", default="")
    review.add_argument("--into", help="merge destination ID")
    review.add_argument("--slot", help="stable issue key for a split")
    review.add_argument("--file", help="edited YAML for approval")
    check = sub.add_parser("check", help="validate the reviewed workspace")
    check.add_argument("source")
    check.add_argument("--decisions")
    release = sub.add_parser("release", help="freeze approved content and return a pack path")
    release.add_argument("source")

    profile = commands.add_parser("profile", help="compose, build and activate private profiles")
    sub = profile.add_subparsers(dest="action", required=True)
    init = sub.add_parser("init", help="pin the public base and the installed engine")
    init.add_argument("--name", "--out", required=True)
    init.add_argument("--allow", action="append", help="limit this audience to named sources")
    init.add_argument("--lexical", action="store_true", help="choose a model-free profile")
    init.add_argument("--web", action="store_true", help="include a private keyword search site")
    changes = {"add": "add one or more released packs to the desired lock",
               "update": "replace one release after checking its previous pin",
               "remove": "remove selected sources from the desired lock",
               "refresh": "repin the public snapshot, engine and build options"}
    for action, description in changes.items():
        change = sub.add_parser(action, help=description)
        change.add_argument("--from", "--lock", dest="src", required=True, help="name or path to lock")
        change.add_argument("--out", help="new name or lock path, default: update desired lock in place")
        if action == "add":
            change.add_argument("--pack", required=True, action="append")
        elif action == "update":
            change.add_argument("--pack", required=True)
            change.add_argument("--expected", required=True, help="current pack pin, including sha256:")
        elif action == "remove":
            change.add_argument("--repo", required=True, action="append")
        else:
            mode = change.add_mutually_exclusive_group()
            mode.add_argument("--lexical", action="store_true", default=None)
            mode.add_argument("--neural", dest="lexical", action="store_false", default=None)
            change.add_argument("--web", action=argparse.BooleanOptionalAction)
    build = sub.add_parser("build", help="verify, index and test without activating")
    build.add_argument("--lock", required=True, help="name or path to lock")
    build.add_argument("--check", action="store_true", help="also rerun gates for an existing generation")
    activate = sub.add_parser("activate", help="atomically select a verified generation")
    activate.add_argument("--name", required=True)
    activate.add_argument("--lock")
    activate.add_argument("--expected")
    rollback = sub.add_parser("rollback", help="reactivate a previous generation")
    rollback.add_argument("--name", required=True)
    rollback.add_argument("--generation", required=True)
    rollback.add_argument("--expected")
    sub.add_parser("show", help="compare desired and active inputs and locate the site").add_argument("name")
    export = sub.add_parser("export", help="copy a locked combination into a new private directory")
    export.add_argument("--lock", required=True)
    export.add_argument("--out", required=True)
    receive = sub.add_parser("import", help="validate a transferred combination into the local store")
    receive.add_argument("--bundle", required=True)
    receive.add_argument("--name", required=True)
    receive.add_argument("--expected", help="generation key from the sender")


def run(args):
    from . import parse, sources, profiles, generations
    action = args.action
    if args.cmd == "source":
        if action == "inventory":
            return parse.inventory_mounts()
        if action == "init":
            return sources.init(args.name, args.adapter, args.prefix, args.owner)
        if action == "adopt":
            return sources.adopt(args.name, args.directory, args.owner)
        if action == "prepare":
            return sources.prepare(args.recipe, args.snapshot)
        if action == "status":
            return sources.status(args.source)
        if action == "review":
            return sources.review(args.source, args.id, args.decision, args.reason,
                                  args.into, args.slot, args.file)
        if action == "check":
            return sources.check(args.source, args.decisions)
        if action == "release":
            return sources.release(args.source)
        raise ValueError(f"unknown source command {action}")
    if action == "init":
        return profiles.init(args.name, args.lexical, args.web, args.allow)
    if action == "add":
        return profiles.change(action, args.src, args.out, paths=args.pack)
    if action == "update":
        return profiles.change(action, args.src, args.out, paths=[args.pack], expected=args.expected)
    if action == "remove":
        return profiles.change(action, args.src, args.out, repo=args.repo)
    if action == "refresh":
        return profiles.change(action, args.src, args.out, lexical=args.lexical, web=args.web)
    if action == "build":
        return generations.build(args.lock, args.check)
    if action == "activate":
        return generations.activate(args.name, args.lock, expected=args.expected)
    if action == "rollback":
        return generations.activate(args.name, rollback=args.generation, expected=args.expected)
    if action in ("export", "import"):
        from . import transfer
        if action == "export":
            return transfer.export_profile(args.lock, args.out)
        return transfer.import_profile(args.bundle, args.name, args.expected)
    return generations.show(args.name)
