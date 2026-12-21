"""Local content-addressed storage. Paths and credentials never enter a lock."""
from __future__ import annotations

import contextlib
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import tempfile

import yaml

ROOT = Path(__file__).resolve().parent.parent
BUILTINS = frozenset({"inference", "training"})
NAME = re.compile(r"[a-z][a-z0-9_-]{0,62}")
PIN = re.compile(r"sha256:[a-f0-9]{64}")
ENTRY_ID = re.compile(r"[A-Z][A-Z0-9]{0,15}-[0-9]{4,}")
NEG_ID = re.compile(r"NEG-[A-Z0-9]+(?:-[A-Z0-9]+)*")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def name(value, *, source=False):
    require(isinstance(value, str) and NAME.fullmatch(value), f"invalid name {value!r}")
    require(value != "public" and (not source or value not in BUILTINS),
            f"reserved name {value!r}")
    return value


def hexkey(pin):
    require(isinstance(pin, str) and PIN.fullmatch(pin), f"invalid release pin {pin!r}")
    return pin[7:]


def resolve_arg(value):
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = Path(os.getenv("FAULT_RAG_CALLER_CWD", os.getcwd())) / path
    return path.absolute()


def outside_checkout(path):
    require(not path.resolve().is_relative_to(ROOT),
            "keep private files outside the public checkout (set FAULT_RAG_HOME)")
    return path


def home():
    return outside_checkout(resolve_arg(os.getenv("FAULT_RAG_HOME") or "~/.fault-rag").resolve())


def config():
    path = home() / "config.toml"
    if not path.exists():
        return {}
    try:
        import tomllib
    except ImportError:
        try:
            import tomli as tomllib
        except ModuleNotFoundError as exc:
            raise ValueError("reading config.toml on Python 3.10 requires tomli. "
                             "Install with python -m pip install tomli") from exc
    with path.open("rb") as f:
        return tomllib.load(f)


def private_dir(path):
    # A nested symlink (e.g. sources/<name>/approved -> the checkout) must
    # never redirect a private write into version-controlled files.
    outside_checkout(path)
    path.mkdir(mode=0o700, parents=True, exist_ok=True)
    require(not path.is_symlink() and path.is_dir(), f"invalid directory {path}")
    return path


@contextlib.contextmanager
def exclusive(path):
    private_dir(path.parent)
    require(not path.is_symlink(), f"invalid lock {path}")
    with path.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


def canonical(obj):
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, allow_nan=False,
                      separators=(",", ":")).encode("utf-8")


def digest(data):
    return "sha256:" + hashlib.sha256(data).hexdigest()


def file_digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return "sha256:" + h.hexdigest()


def _unique(pairs):
    out = {}
    for k, v in pairs:
        try:
            duplicate = k in out
        except TypeError as exc:
            raise ValueError("invalid mapping key, expected a scalar") from exc
        require(not duplicate, f"duplicate key {k!r}")
        out[k] = v
    return out


def load_json(path):
    return json.loads(path.read_bytes(), object_pairs_hook=_unique)


def load_lines(path):
    if not path.exists():
        return []
    return [json.loads(line, object_pairs_hook=_unique)
            for line in path.read_bytes().splitlines() if line.strip()]


def write_bytes(path, data):
    """Atomic within a filesystem. Refuse to publish through symlinks."""
    private_dir(path.parent)
    require(not path.is_symlink(), f"invalid output {path}")
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
        try:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
    try:
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def write_json(path, obj):
    write_bytes(path, canonical(obj))


def write_lines(path, rows):
    write_bytes(path, b"".join(canonical(row) + b"\n" for row in rows))


class StrictLoader(getattr(yaml, "CSafeLoader", yaml.SafeLoader)):
    def construct_mapping(self, node, deep=False):
        return _unique(self.construct_pairs(node, deep=deep))


def read_yaml(path):
    value = yaml.load(path.read_bytes(), Loader=StrictLoader)
    require(isinstance(value, dict), f"{path.name}: expected a YAML mapping")
    return value


def write_yaml(path, value):
    write_bytes(path, yaml.safe_dump(value, sort_keys=False, allow_unicode=True).encode())


def visible_input(rel):
    """Authoring exports can contain editor metadata at any depth."""
    return all(not part.startswith(".") for part in Path(rel).parts)


def files(root):
    """Regular files only. Reject links even when they would remain in the tree."""
    require(root.is_dir() and not root.is_symlink(), f"missing or linked directory {root}")
    for path in sorted(root.rglob("*")):
        require(not path.is_symlink(), f"symlink in input: {path}")
        if not path.is_dir():
            require(path.is_file(), f"unexpected input: {path}")
            yield path.relative_to(root).as_posix(), path


def inventory(root):
    return {rel: file_digest(path) for rel, path in files(root)}


def tree_pin(root):
    return digest(canonical(inventory(root)))


def install_tree(src, parent, *, pin=None, include=None, nested="."):
    """Copy once, verify the copy and atomically publish under the hash."""
    items = [(rel, p) for rel, p in files(src) if include is None or include(rel)]
    actual = digest(canonical({rel: file_digest(p) for rel, p in items}))
    require(pin is None or actual == pin, f"input digest mismatch for {src.name}")
    dest = private_dir(parent) / hexkey(actual)
    if not dest.exists():
        with tempfile.TemporaryDirectory(dir=parent) as tmp:
            stage = Path(tmp) / "stage"
            payload = private_dir(stage / nested)
            for rel, path in items:
                private_dir((payload / rel).parent)
                shutil.copyfile(path, payload / rel)
            require(tree_pin(payload) == actual, "source changed during copy")
            with exclusive(parent / ".install.lock"):
                if not dest.exists():
                    os.rename(stage, dest)
    require(tree_pin(dest / nested) == actual, f"corrupt immutable input: {dest}")
    return actual, dest


def put_descriptor(kind, obj):
    pin = digest(canonical(obj))
    path = home() / "store" / kind / (hexkey(pin) + ".json")
    if path.exists():
        require(file_digest(path) == pin and not path.is_symlink(), f"bad {kind} descriptor")
    else:
        write_json(path, obj)
    return pin


def descriptor(kind, pin):
    path = home() / "store" / kind / (hexkey(pin) + ".json")
    require(not path.is_symlink() and file_digest(path) == pin, f"bad {kind} descriptor")
    return load_json(path)
