#!/usr/bin/python3
"""Private resumable daily scan scratch, not a second consumption cursor."""
import argparse
import fcntl
import hashlib
import json
from pathlib import Path
import subprocess
import sys

from collect import atomic_write_text, load_state, moment


def encode(value):
    return json.dumps(value, ensure_ascii=False, separators=(',', ':'), sort_keys=True)


def digest(value):
    return hashlib.sha256(encode(value).encode()).hexdigest()


def directory(root, scope, cursor):
    return root / 'progress' / scope / digest(cursor)[:24]


def status(work, state):
    pending = [r for k, r in state['rows'].items() if k not in state['reviews']]
    atomic_write_text(work / 'pending.jsonl', ''.join(encode(r) + '\n' for r in pending))
    return dict(dir=str(work), pending=len(pending), reviewed=len(state['reviews']),
                drafts=len(list((work / 'drafts').glob('*.json'))), until=state['until'])


def prepare_progress(root, info):
    scope = info['scope']
    cursor = info['scope_window']['cursor']
    until = info['scope_window']['until']
    work = directory(root, scope, cursor)
    work.mkdir(parents=True, exist_ok=True, mode=0o700)
    path = work / 'progress.json'
    with (root / '.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if (load_state(root).get('scope_cursors') or {}).get(scope) != cursor:
            raise ValueError('cursor changed during preflight')
        marker = root / f'.progress-{scope}'
        if marker.exists() and marker.read_text() == work.name and not path.is_file():
            raise ValueError('missing active checkpoint; restore before retry')
        state = json.loads(path.read_text()) if path.exists() else dict(
            scope=scope, cursor=cursor, rows={}, reviews={}, until=until)
        if moment(until) < moment(state['until']):
            raise ValueError('stale batch')
        state.update(until=until, batch=info['batch'])
        seen = set()
        with Path(info['delta_candidates']).open() as stream:
            for line in stream:
                row = json.loads(line)
                key = row['key']
                if key in seen:
                    raise ValueError('duplicate delta key')
                seen.add(key)
                row['version'] = digest([scope, cursor, info['registry_hash'], key,
                                         row['content_digest'], row['updated_at'], row['state']])
                if state['rows'].get(key, {}).get('version') != row['version']:
                    state['reviews'].pop(key, None)
                state['rows'][key] = row
        if len(seen) != info['delta_count']:
            raise ValueError('delta count mismatch')
        # Keep disappeared keys, including first-window records after an interruption.
        atomic_write_text(path, encode(state))
        atomic_write_text(marker, work.name)
        return dict(status(work, state), carried=len(state['rows']) - len(seen))


def record(state, stream):
    for line in stream:
        item = json.loads(line)
        key = item['key']
        if item['version'] != state['rows'][key]['version']:
            raise ValueError(f'stale decision: {key}')
        if item['decision'] not in ('new', 'update', 'duplicate', 'blindspot', 'reject', 'watch'):
            raise ValueError('unknown decision')
        if not isinstance(item['reason'], str) or not item['reason'].strip():
            raise ValueError('missing reason')
        state['reviews'][key] = dict(decision=item['decision'], reason=item['reason'])


def stage(work, parts):
    # A single object, or disjoint top-level fragments for a long entry.
    data = {}
    for source in parts or [None]:
        raw = source.read_bytes() if source else sys.stdin.buffer.read(6145)
        if len(raw) > 6144:
            raise ValueError('split into top-level JSON parts <=6144 bytes each')
        item = json.loads(raw)
        if not isinstance(item, dict) or data.keys() & item.keys():
            raise ValueError('expected one object with non-overlapping fields')
        data.update(item)
    if not isinstance(data.get('slug'), str) or not isinstance(data.get('original'), dict):
        raise ValueError('one complete draft required')
    payload = encode(data)
    p = subprocess.run(['/usr/bin/python3', 'tools/catalog_tool.py', 'new', '--dry-run'],
                       input=payload, text=True, capture_output=True, timeout=120)
    if p.returncode:
        raise ValueError((p.stdout or p.stderr)[:1200])
    checked = json.loads(p.stdout)
    if not checked.get('ok') or not checked.get('dry_run'):
        raise ValueError('dry-run failed')
    target = work / 'drafts' / (digest(data) + '.json')
    atomic_write_text(target, payload)
    return dict(file=str(target), slug=data['slug'], warnings=checked.get('warnings', []))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('work', type=Path)
    parser.add_argument('action', choices=['status', 'record', 'check', 'stage'])
    parser.add_argument('parts', nargs='*', type=Path)
    args = parser.parse_args()
    if args.parts and args.action != 'stage':
        parser.error('only stage accepts file arguments; record reads JSONL on stdin')
    lines = sys.stdin.readlines() if args.action == 'record' else []
    if args.action == 'record' and not lines:
        parser.error('record requires nonempty stdin')
    work = args.work.resolve(strict=True)
    root = work.parents[2]
    path = work / 'progress.json'
    with (root / '.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        state = json.loads(path.read_text())
        cursor = (load_state(root).get('scope_cursors') or {}).get(state['scope'])
        if directory(root, state['scope'], cursor) != work or cursor != state['cursor']:
            raise ValueError('inactive checkpoint')
        if args.action == 'stage':
            if Path.cwd().name != state['scope'] + '_error_review':
                raise ValueError('wrong catalog cwd')
            # Validation is read-only, never hold the shared collection lock during it.
            fcntl.flock(lock, fcntl.LOCK_UN)
            print(encode(stage(work, args.parts)))
            return
        if args.action == 'record':
            record(state, lines)
            atomic_write_text(path, encode(state))
        result = status(work, state)
        if args.action == 'check' and result['pending']:
            raise ValueError(f"{result['pending']} decisions missing")
        print(encode(result))


if __name__ == '__main__':
    try:
        main()
    except (KeyError, ValueError, OSError, TypeError) as exc:
        sys.exit(f'BLOCKED: {exc}')
