#!/usr/bin/python3
"""NPU issue/PR 共享来源采集器；stdout 仅输出紧凑 JSON。"""
import argparse
from datetime import datetime, timedelta, timezone
import fcntl
import hashlib
from http.client import IncompleteRead
import json
import os
from pathlib import Path
import re
import tempfile
import urllib.error
import urllib.parse
import urllib.request

HERE = Path(__file__).resolve().parent
DEFAULT_OUTPUT = Path('/root/.hermes/profiles/third/cache/fault_scan_sources')
SCOPES = ('inference', 'training')
ERRORS = (urllib.error.HTTPError, urllib.error.URLError, TimeoutError, ConnectionError,
          IncompleteRead, json.JSONDecodeError, UnicodeDecodeError)
API = {'github': 'https://api.github.com/repos/',
       'gitcode': 'https://api.gitcode.com/api/v5/repos/',
       'gitee': 'https://gitee.com/api/v5/repos/'}


class FetchError(ValueError):
    """结构、时间窗口或分页不可信；不得视为零发现。"""


def moment(value):
    try:
        parsed = datetime.fromisoformat(value.replace('Z', '+00:00'))
    except (ValueError, AttributeError) as exc:
        raise FetchError('invalid timestamp: ' + str(value)) from exc
    if parsed.tzinfo is None:
        raise FetchError('timestamp missing timezone')
    return parsed.astimezone(timezone.utc)


def stamp(value):
    return value.astimezone(timezone.utc).isoformat(timespec='seconds').replace('+00:00', 'Z')


def cursor_stamp(value):
    # 仅批次与消费游标允许微秒，平台请求参数沿用原有秒级格式。
    return value.astimezone(timezone.utc).isoformat().replace('+00:00', 'Z')


def load_state(root):
    path = root / 'state.json'
    state = json.loads(path.read_text(encoding='utf-8')) if path.exists() else dict(watermarks={})
    if 'scope_watermarks' in state:
        raise FetchError(f'BLOCKED: incompatible scope_watermarks in {path}; use the matching collector or a separate --output-dir')
    return state


def dump(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, separators=(',', ':')), encoding='utf-8')


def atomic_write_text(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix='.tmp-' + path.name + '-', dir=path.parent)
    os.close(fd)
    tmp_path = Path(tmp)
    try:
        tmp_path.write_text(content, encoding='utf-8')
        os.replace(tmp_path, path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink()


def number_of(item):
    value = item.get('number')
    if type(value) not in (str, int) or not re.fullmatch(r'[A-Za-z0-9_-]+', str(value)):
        raise FetchError('invalid or missing original number')
    return str(value)


def github_next(headers):
    for url, rel in re.findall(r'<([^>]+)>;\s*rel="([^"]+)"', headers.get('link', '')):
        if rel == 'next':
            parsed = urllib.parse.urlsplit(url)
            if parsed.scheme != 'https' or parsed.netloc != 'api.github.com' or parsed.fragment:
                raise FetchError('unsafe GitHub pagination URL')
            return url
    return None


def page_links(headers):
    links = {}
    for url, rel in re.findall(r'<([^>]+)>;\s*rel="([^"]+)"', headers.get('link', '')):
        pages = urllib.parse.parse_qs(urllib.parse.urlsplit(url).query).get('page', [])
        if len(pages) != 1 or not pages[0].isdigit() or int(pages[0]) < 1:
            raise FetchError('invalid pagination Link')
        links[rel] = int(pages[0])
    if headers.get('link') and not links:
        raise FetchError('unparseable pagination Link')
    return links


def validate_page(data, headers, platform, page, seen, start, end):
    if not isinstance(data, list) or len(data) > 100:
        raise FetchError('expected JSON array of <=100 items')
    for item in data:
        if not isinstance(item, dict):
            raise FetchError('expected object in list')
        number = number_of(item)
        if number in seen:
            raise FetchError('duplicate original number across pages: ' + number)
        seen.add(number)
        if start is not None:
            updated = moment(item.get('updated_at'))
            if updated < moment(start) or (platform == 'gitcode' and updated > moment(end)):
                raise FetchError('server ignored requested updated window: ' + number)
    if platform == 'gitcode' or (platform == 'gitee' and 'total_count' in headers):
        if not all(str(headers.get(k, '')).isdigit() for k in ('total_count', 'total_page')):
            raise FetchError('missing/invalid pagination totals')
        total, pages = int(headers['total_count']), int(headers['total_page'])
        if pages != (total + 99) // 100 or (pages and page > pages):
            raise FetchError('inconsistent page count')
        expected = min(100, max(0, total - (page - 1) * 100))
        if len(data) != expected or (page >= pages and len(seen) != total):
            raise FetchError('pagination count/unique ID mismatch')
        return page < pages
    links = page_links(headers)
    if 'next' in links and (links['next'] != page + 1 or len(data) != 100):
        raise FetchError('invalid next page or truncated page')
    if 'last' in links and (links['last'] < page or (links['last'] > page and 'next' not in links)):
        raise FetchError('pagination ended before declared last page')
    return 'next' in links or (platform == 'gitee' and len(data) == 100)


def canonical_url(source, kind, number):
    segment = '/issues/' if kind == 'issue' else {'github': '/pull/', 'gitcode': '/merge_requests/', 'gitee': '/pulls/'}[source['platform']]
    return source['web_url'].rstrip('/') + segment + number


KEYWORDS = (
    'nan', 'precision', 'accuracy', 'mismatch', 'incorrect', 'overflow', 'crash',
    'hang', 'deadlock', 'oom', '精度', '溢出', '卡死', '静默', '错误',
    'golden', 'promote', 'compare_failure', 'dtypepromotionerror', '标杆', '比较器',
    '误报', '误判', '漏报', '假绿', '容差', '升型', '截断', '舍入', '超差', '误差',
    '清零', '归零', '错读', '越界', '屏障', '非确定',
)


def normalize(source, item, kind, batch):
    number = number_of(item)
    key = ':'.join([source['platform'], source['repo'], kind, number])
    if not all(isinstance(item.get(k), str) for k in ('title', 'state')):
        raise FetchError('missing title/state')
    body = '' if item.get('body') is None else item['body']
    if not isinstance(body, str):
        raise FetchError('non-string body')
    created, updated = stamp(moment(item.get('created_at'))), stamp(moment(item.get('updated_at')))
    content = item['title'] + '\n' + body
    lower = content.lower()
    return dict(key=key, platform=source['platform'], repo=source['repo'], number=number,
                type=kind, title=item['title'], url=canonical_url(source, kind, number),
                state=item['state'], created_at=created, updated_at=updated, scopes=source['scopes'],
                content_digest=hashlib.sha256(content.encode()).hexdigest(),
                keywords=[k for k in KEYWORDS if k in lower],
                body_path=str(batch / 'bodies' / (hashlib.sha256(key.encode()).hexdigest() + '.md')))


def auth_headers(url):
    headers = {'User-Agent': 'npu-fault-collector/1', 'Accept': 'application/json'}
    if urllib.parse.urlsplit(url).hostname == 'api.github.com':
        token = os.environ.get('GITHUB_TOKEN') or os.environ.get('TOKEN', '')
        if os.environ.get('GITHUB_TOKEN') or token.startswith(('ghp_', 'github_pat_')):
            headers['Authorization'] = 'Bearer ' + token
    return headers


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None  # 不向重定向目标泄露 Authorization，也不隐式换源。


def restricted_access(source, exc):
    if (exc.code != 403 or source.get('allow_partial_on_403') is not True
            or source['platform'] != 'gitcode' or source['repo'] != 'opencann/operator-artifacts'):
        return False
    headers = {k.lower(): v for k, v in (exc.headers or {}).items()}
    reason = str(exc.reason) + ' ' + getattr(exc, 'response_hint', '')
    return ('retry-after' not in headers and headers.get('x-ratelimit-remaining') != '0'
            and not re.search(r'rate[ _-]?limit|too many|quota|token|credential|authentication|限流|频繁|令牌|认证',
                              reason, re.I))


def request(url, raw):
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), NoRedirect())
    raw.parent.mkdir(parents=True, exist_ok=True)
    metadata = dict(url=url, fetched_at=stamp(datetime.now(timezone.utc)))
    try:
        with opener.open(urllib.request.Request(url, headers=auth_headers(url)), timeout=45) as response:
            headers = {k.lower(): v for k, v in response.headers.items() if k.lower() in
                       ('total_count', 'total_page', 'link', 'content-type', 'x-ratelimit-remaining', 'x-ratelimit-reset')}
            metadata.update(status=response.status, headers=headers)
            body = response.read()
    except urllib.error.HTTPError as exc:
        body = exc.read()
        raw.with_suffix('.body').write_bytes(body)
        setattr(exc, 'response_hint', body[:4096].decode('utf-8', errors='replace'))  # never log response text
        dump(raw.with_suffix('.json'), dict(metadata, status=exc.code, error='HTTPError'))
        raise
    except (urllib.error.URLError, TimeoutError, ConnectionError, IncompleteRead) as exc:
        raw.with_suffix('.body').write_bytes(exc.partial if isinstance(exc, IncompleteRead) else b'')
        dump(raw.with_suffix('.json'), dict(metadata, error=type(exc).__name__, message=str(exc)))
        raise
    raw.with_suffix('.body').write_bytes(body)
    dump(raw.with_suffix('.json'), metadata)
    return json.loads(body), headers


def fetch_list(source, endpoint, start, end, raw_dir, progress):
    platform = source['platform']
    params = dict(state='all', sort='updated', direction='asc', per_page=100)
    params.update(dict(since=start) if platform == 'github' else dict(updated_after=start, updated_before=end))
    seen, first_totals, page, following = set(), None, 1, None
    while True:
        progress.update(endpoint=endpoint, page=page)
        params['page'] = page
        url = following or API[platform] + source['repo'] + '/' + endpoint + '?' + urllib.parse.urlencode(params)
        data, headers = request(url, raw_dir / (endpoint + '-' + str(page)))
        if platform == 'gitcode':
            totals = (headers.get('total_count'), headers.get('total_page'))
            if first_totals is not None and totals != first_totals:
                raise FetchError('pagination totals changed during traversal')
            first_totals = totals
            progress.update(total_count=totals[0], total_page=totals[1])
        more = validate_page(data, headers, platform, page, seen, start, end)
        if platform == 'github':
            declared = page_links(headers).get('last')
            if declared and progress.get('total_page', declared) != declared:
                raise FetchError('last page changed during traversal')
            if declared:
                progress['total_page'] = declared
            if not more and page != progress.get('total_page', page):
                raise FetchError('missing pages before declared last page')
        progress['validated_pages'] = page
        for item in data:
            if moment(item['updated_at']) <= moment(end):  # GitHub 无 before；并发新更新留给下一次 overlap。
                yield item
        if not more:
            return
        if platform == 'github':
            following = github_next(headers)  # 保留官方 Link 的 after/before，不能只重建 page。
        page += 1


def _seed_legacy_cursor(old_manifest):
    """Derive a conservative initial cursor when upgrading an existing state.json without scope_cursors."""
    sinces = [c.get('since') for c in (old_manifest.get('coverage') or []) if c.get('since')]
    if sinces:
        return stamp(min(moment(s) for s in sinces))
    return stamp(moment(old_manifest['generated_at']))


def _write_scope_delta(batch, scope, since_ts, scope_cursor=None):
    scope_file = batch / (scope + '.jsonl')
    since_dt = moment(since_ts)
    cursor = moment(scope_cursor) if scope_cursor else since_dt
    delta_lines = []
    if scope_file.exists():
        for line in scope_file.read_text(encoding='utf-8').splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if (moment(row['updated_at']) >= since_dt or
                    (row.get('observed_at') and moment(row['observed_at']) > cursor)):
                delta_lines.append(line + '\n')
    delta_path = batch / (scope + '_delta.jsonl')
    atomic_write_text(delta_path, ''.join(delta_lines))
    return delta_path, len(delta_lines)


def summary(batch, scope, cached, scope_cursor=None, window_days=7):
    data = json.loads((batch / 'manifest.json').read_text(encoding='utf-8'))
    gen_dt = moment(data['generated_at'])
    if scope_cursor:
        since_ts = stamp(moment(scope_cursor) - timedelta(hours=1))
    else:
        since_ts = stamp((gen_dt - timedelta(days=window_days)).replace(hour=0, minute=0, second=0, microsecond=0))
    delta_path, delta_count = _write_scope_delta(batch, scope, since_ts, scope_cursor)
    return dict(
        batch=str(batch),
        candidates=str(batch / (scope + '.jsonl')),
        delta_candidates=str(delta_path),
        delta_count=delta_count,
        scope_window=dict(since=since_ts, until=data['generated_at'], cursor=scope_cursor),
        normalized=str(batch / 'normalized.jsonl'),
        scope=scope,
        cached=cached,
        candidate_count=data['counts'][scope],
        **{k: data[k] for k in (
            'complete', 'coverage', 'failures', 'registry_hash',
            'generated_at', 'registry_sources', 'selected_sources',
        )},
    )


def _save_state(root, state_obj):
    dump(root / 'state.next', state_obj)
    os.replace(root / 'state.next', root / 'state.json')


def mark_consumed(scope, until, output, force=False):
    """Advance a single scope's evaluation cursor after a scan run commits & pushes."""
    if scope not in SCOPES:
        raise FetchError('invalid scope: ' + str(scope))
    valid_until = cursor_stamp(moment(until))
    root = output.resolve()
    root.mkdir(parents=True, exist_ok=True)
    with (root / '.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        state = load_state(root)
        cursors = dict(state.get('scope_cursors') or {})
        prev = cursors.get(scope)
        guarded = (root == DEFAULT_OUTPUT or (root / f'.progress-{scope}').exists()
                   or (root / 'progress' / scope).exists())
        if guarded and valid_until != prev:
            from scan_progress import directory
            path = directory(root, scope, prev) / 'progress.json'
            if not path.is_file():
                raise FetchError('BLOCKED: missing active scan checkpoint')
            progress = json.loads(path.read_text())
            if (progress['scope'], progress['cursor'], progress['until']) != (scope, prev, until):
                raise FetchError('BLOCKED: wrong scope, cursor or until')
            if progress['rows'].keys() != progress['reviews'].keys():
                raise FetchError('BLOCKED: missing scan decisions')
        if prev and not force and moment(valid_until) < moment(prev):
            new_cursor = prev
        else:
            new_cursor = valid_until
        cursors[scope] = new_cursor
        state['scope_cursors'] = cursors
        _save_state(root, state)
    return dict(complete=True, scope=scope, previous_cursor=prev, cursor=new_cursor)


def run(scope, only, output, force=False, registry=HERE / 'sources.json', now=None):
    registry_bytes = registry.read_bytes()
    config = json.loads(registry_bytes)
    registry_hash = hashlib.sha256(registry_bytes).hexdigest()
    window_days = config.get('window_days', 7)
    sources = [s for s in config['sources'] if not only or s['repo'] == only]
    if not sources:
        raise FetchError('unknown repository: ' + str(only))
    if len({(s['platform'], s['repo']) for s in sources}) != len(sources):
        raise FetchError('duplicate registry source')
    root = output.resolve() / ('only-' + hashlib.sha256(only.encode()).hexdigest()[:12]) if only else output.resolve()
    root.mkdir(parents=True, exist_ok=True)
    # 单输出目录全局锁；所有仓共用一个 batch，按 scope_cursors 隔离两个扫描任务的消费水位。
    with (root / '.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        now = now or datetime.now(timezone.utc)
        state = load_state(root)
        previous = Path(state['batch']) if state.get('batch') else None
        scope_cursors = dict(state.get('scope_cursors') or {})
        old = json.loads((previous / 'manifest.json').read_text(encoding='utf-8')) if previous and (previous / 'manifest.json').exists() else None
        if old and not only:
            seed = _seed_legacy_cursor(old)
            seeded = False
            for sc in SCOPES:
                # A fresh interrupted scan owns a checkpoint keyed by the null cursor.
                if sc not in scope_cursors and not (root / f'.progress-{sc}').exists():
                    scope_cursors[sc] = seed
                    seeded = True
            if seeded:
                state['scope_cursors'] = scope_cursors
                _save_state(root, state)

        previous_time = moment(old['generated_at']) if old else None
        if old and not force:
            age = (now - previous_time.replace(microsecond=0)).total_seconds()
            if old['complete'] and old['registry_hash'] == registry_hash and 0 <= age < config['cache_hours'] * 3600:
                return summary(previous, scope, True, scope_cursor=scope_cursors.get(scope), window_days=window_days)

        # 同秒重跑可能补回迟到的旧记录；用锁内独立批次时间区分它和已确认的上一批。
        batch_time = now.replace(microsecond=0)
        if previous_time and batch_time < previous_time.replace(microsecond=0):
            raise FetchError('clock moved backwards since previous batch')
        if previous_time and batch_time <= previous_time:
            batch_time = previous_time + timedelta(microseconds=1)
        generated = cursor_stamp(batch_time)
        stage = Path(tempfile.mkdtemp(prefix='.building-', dir=root))
        final = root / ('batch-' + now.strftime('%Y%m%dT%H%M%S%f') + '-' + stage.name.removeprefix('.building-'))
        rows, coverage, failures = {}, [], []
        source_map = {(s['platform'], s['repo']): s for s in sources}
        if previous and (previous / 'normalized.jsonl').exists():
            for line in (previous / 'normalized.jsonl').read_text(encoding='utf-8').splitlines():
                row = json.loads(line)
                source = source_map.get((row['platform'], row['repo']))
                if source:
                    row['scopes'] = source['scopes']
                    row['url'] = canonical_url(source, row['type'], row['number'])
                    rows[row['key']] = row  # 不丢弃尚未由另一 scope 评估的历史候选；正文仍引用不可变旧 batch。
        watermarks = state['watermarks'].copy()
        # 新来源首次采集失败时还没有水位，重试沿用首次起点，避免连续 403 导致窗口滑走。
        pending = {c['platform'] + ':' + c['repo']: c['since']
                   for c in (old or {}).get('coverage', []) if not c['complete'] and c.get('since')}
        for source in sources:
            source_key = source['platform'] + ':' + source['repo']
            if source_key in watermarks:
                start = stamp(moment(watermarks[source_key]) - timedelta(hours=1))
            else:
                start = pending.get(source_key) or stamp((now.astimezone(timezone.utc) - timedelta(
                    days=window_days)).replace(hour=0, minute=0, second=0, microsecond=0))
            end, progress, pages, fetched = stamp(now), {}, [], 0
            raw_dir = stage / 'raw' / source['platform'] / source['repo']
            complete = False
            try:
                for endpoint in (['issues'] if source['platform'] == 'github' else ['issues', 'pulls']):
                    progress = dict(endpoint=endpoint, page=1, validated_pages=0)
                    for item in fetch_list(source, endpoint, start, end, raw_dir, progress):
                        kind = 'pr' if endpoint == 'pulls' or 'pull_request' in item else 'issue'
                        row = normalize(source, item, kind, final)
                        # 首次接入或恢复后发现的旧更新也必须交给两个 scope；重叠窗口重取不重置。
                        prior = rows.get(row['key'])
                        if prior and all(prior.get(k) == row[k] for k in ('updated_at', 'content_digest', 'state')):
                            row['observed_at'] = prior.get('observed_at', prior['updated_at'])
                        else:
                            row['observed_at'] = generated
                        body_path = stage / Path(row['body_path']).relative_to(final)
                        body_path.parent.mkdir(parents=True, exist_ok=True)
                        body_path.write_text(item.get('body') or '', encoding='utf-8')
                        rows[row['key']] = row
                        fetched += 1
                    pages.append(progress.copy())
                complete = True
                watermarks[source_key] = end
            except ERRORS + (FetchError,) as exc:
                if isinstance(exc, urllib.error.HTTPError):
                    progress['http_status'] = exc.code
                    if restricted_access(source, exc):
                        progress['access_restricted'] = True
                failures.append(dict(platform=source['platform'], repo=source['repo'],
                                     error=type(exc).__name__, message=str(exc), **progress))
            coverage.append(dict(platform=source['platform'], repo=source['repo'], complete=complete,
                                 fetched=fetched, since=start, until=end, pages=pages,
                                 incomplete=None if complete else progress.copy()))
        ordered = sorted(rows.values(), key=lambda r: (r['updated_at'], r['key']), reverse=True)
        counts = {}
        for view in ('normalized', 'inference', 'training'):
            selected = [r for r in ordered if view == 'normalized' or view in r['scopes']]
            (stage / (view + '.jsonl')).write_text(''.join(json.dumps(r, ensure_ascii=False, separators=(',', ':')) + '\n' for r in selected), encoding='utf-8')
            counts[view] = len(selected)
        manifest = dict(complete=not failures, generated_at=generated, registry_hash=registry_hash,
                        coverage=coverage, failures=failures, counts=counts,
                        registry_sources=len(config['sources']), selected_sources=len(sources))
        dump(stage / 'manifest.json', manifest)
        os.replace(stage, final)
        state.update(batch=str(final), watermarks=watermarks, scope_cursors=scope_cursors)
        _save_state(root, state)
        return summary(final, scope, False, scope_cursor=scope_cursors.get(scope), window_days=window_days)


def parse_url(value, sources):
    parsed = urllib.parse.urlsplit(value)
    hosts = {'github.com': 'github', 'gitcode.com': 'gitcode', 'atomgit.com': 'gitcode', 'gitee.com': 'gitee'}
    match = re.fullmatch(r'/([A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+)/(issues|pull|pulls|merge_requests)/([A-Za-z0-9_-]+)/?', parsed.path)
    if parsed.scheme != 'https' or parsed.netloc not in hosts or parsed.query or parsed.fragment or not match:
        raise FetchError('expected complete canonical issue/PR URL; bare IDs are forbidden')
    repo, segment, number = match.groups()
    platform = hosts[parsed.netloc]
    source = dict(platform=platform, repo=repo, web_url='https://' + parsed.netloc + '/' + repo, scopes=[])
    for known in sources:
        if known['platform'] == platform and known['repo'].casefold() == repo.casefold():
            source = known.copy()
            break
    return source, 'issue' if segment == 'issues' else 'pr', number


def detail(value, output, registry):
    source, kind, number = parse_url(value, json.loads(registry.read_text(encoding='utf-8'))['sources'])
    root = output.resolve() / 'details'
    root.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix='.building-', dir=root))
    final = root / ('detail-' + stage.name.removeprefix('.building-'))
    endpoint = ('issues/' if kind == 'issue' else 'pulls/') + number
    base = API[source['platform']] + source['repo'] + '/'
    result = dict(complete=False, url=canonical_url(source, kind, number), number=number,
                  detail=str(final), comments=str(final / 'comments.jsonl'), body_path=None,
                  comment_count=0, failures=[], pages=[])
    progress = dict(endpoint=endpoint, page=1)
    with (stage / 'comments.jsonl').open('w', encoding='utf-8') as comments:
        try:
            item, _ = request(base + endpoint, stage / 'raw' / 'detail')
            if not isinstance(item, dict) or number_of(item) != number:
                raise FetchError('detail original number mismatch or unexpected JSON object')
            if source['platform'] == 'github' and kind == 'issue' and 'pull_request' in item:
                raise FetchError('GitHub /issues URL returned a PR; use canonical /pull/' + number + ' URL')
            row = normalize(source, item, kind, final)
            body_path = stage / Path(row['body_path']).relative_to(final)
            body_path.parent.mkdir()
            body_path.write_text(item.get('body') or '', encoding='utf-8')
            dump(stage / 'detail.json', row)
            result['body_path'] = row['body_path']
            endpoints = [endpoint + '/comments']
            if source['platform'] == 'github' and kind == 'pr':
                endpoints = ['issues/' + number + '/comments', endpoint + '/comments', endpoint + '/reviews']
            for endpoint in endpoints:
                page, seen, first_totals, expected_pages, following = 1, set(), None, None, None
                while True:
                    progress = dict(endpoint=endpoint, page=page)
                    data, headers = request(following or base + endpoint + '?' + urllib.parse.urlencode(dict(per_page=100, page=page)),
                                            stage / 'raw' / (endpoint.replace('/', '-') + '-' + str(page)))
                    if not isinstance(data, list) or not all(isinstance(c, dict) for c in data):
                        raise FetchError('expected comment JSON array')
                    totals = (headers.get('total_count'), headers.get('total_page'))
                    if first_totals is not None and totals != first_totals:
                        raise FetchError('comment pagination totals changed')
                    first_totals = totals
                    identities = [dict(number=c.get('id')) for c in data]
                    more = validate_page(identities, headers, source['platform'], page, seen, None, None)
                    declared = page_links(headers).get('last')
                    if declared and expected_pages not in (None, declared):
                        raise FetchError('comment last page changed')
                    expected_pages = declared or expected_pages
                    if not more and expected_pages is not None and page != expected_pages:
                        raise FetchError('comment pages missing')
                    for comment in data:
                        comment['id'] = number_of(dict(number=comment.get('id')))
                        comment['endpoint'] = endpoint
                        comments.write(json.dumps(comment, ensure_ascii=False, separators=(',', ':')) + '\n')
                    result['comment_count'] += len(data)
                    if not more:
                        result['pages'].append(dict(endpoint=endpoint, pages=page, unique_ids=len(seen)))
                        break
                    if source['platform'] == 'github':
                        following = github_next(headers)
                    page += 1
            result['complete'] = True
        except ERRORS + (FetchError,) as exc:
            result['failures'].append(dict(error=type(exc).__name__, message=str(exc), **progress))
    dump(stage / 'manifest.json', result)
    os.replace(stage, final)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', nargs='?', choices=['detail', 'mark-consumed'])
    parser.add_argument('url', nargs='?')
    parser.add_argument('--scope', choices=['inference', 'training'])
    parser.add_argument('--until', help='mark-consumed 确认已评估完成的截止时间（ISO8601 UTC）')
    parser.add_argument('--only', help='隔离采集单仓，不修改正式全仓缓存/水位')
    parser.add_argument('--force', action='store_true')
    parser.add_argument('--progress', action='store_true', help='为日扫注入可恢复的评估进度')
    parser.add_argument('--allow-restricted-403', action='store_true',
                        help='仅供全仓前置任务在指定仓 403 时交付部分批次，保留完整失败记录')
    parser.add_argument('--registry', type=Path, default=HERE / 'sources.json')
    parser.add_argument('--output-dir', type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args(argv)
    if args.command == 'detail':
        if not args.url:
            parser.error('detail 需要 <完整URL>')
    elif args.command == 'mark-consumed':
        if not args.scope or not args.until:
            parser.error('mark-consumed 需要 --scope inference|training 与 --until <ISO8601>')
    elif not args.scope:
        parser.error('需要 --scope inference|training，或 detail <完整URL> / mark-consumed')
    try:
        if args.command == 'detail':
            result = detail(args.url, args.output_dir, args.registry)
        elif args.command == 'mark-consumed':
            result = mark_consumed(args.scope, args.until, args.output_dir, force=args.force)
        else:
            result = run(args.scope, args.only, args.output_dir, args.force, args.registry)
    except ERRORS + (FetchError,) as exc:
        result = dict(complete=False, error=type(exc).__name__, message=str(exc))
    failures = result.get('failures') or []
    if (args.allow_restricted_403 and not args.command and not args.only
            and isinstance(failures, list) and len(failures) == 1 and failures[0].get('access_restricted')
            and any(c['complete'] for c in result.get('coverage', []))):
        result['partial'] = True
    if args.progress and not args.command and not args.only and (result['complete'] or result.get('partial')):
        from scan_progress import prepare_progress
        try:
            progress = prepare_progress(args.output_dir.resolve(), result)
        except (KeyError, OSError, ValueError, TypeError) as exc:
            print(json.dumps(dict(complete=False, error=f'BLOCKED: checkpoint: {exc}')))
            return 2
        result = dict(progress=progress, **result)
    print(json.dumps(result, ensure_ascii=False, separators=(',', ':')))
    return 0 if result['complete'] or result.get('partial') else 2


if __name__ == '__main__':
    raise SystemExit(main())
