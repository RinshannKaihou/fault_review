// Historical review only. See README.md for an isolated build of 5c57fac.
// Usage: node docs/lifecycle-review/replay.mjs <old-site-directory> [--check]
// --check additionally exits 1 for broken interaction invariants (expected on 5c57fac).
import { createHash } from 'node:crypto';
import { readFileSync } from 'node:fs';
import { join } from 'node:path';

const site = process.argv[2];
function incompatible(reason) {
  console.error(reason + '. Use a site built from 5c57fac (see docs/lifecycle-review/README.md).');
  process.exit(2);
}
if (!site || site.startsWith('--')) incompatible('Pass the historical site directory');
// SHA-256 of web/src files from 5c57fac. Verify the exact bytes before importing
// either standalone ES module, even outside a Git checkout or a Node package.
function reviewedFile(name, sha256) {
  let bytes;
  try {
    bytes = readFileSync(join(site, name));
  } catch (error) {
    incompatible(error.message);
  }
  if (createHash('sha256').update(bytes).digest('hex') !== sha256) {
    incompatible(name + ' differs from the reviewed source');
  }
  return bytes;
}
const html = reviewedFile('index.html', 'd1501678fb8724e3ca4fd4b21be9fdf8c2e3f7cdcb30389cf4c8d1b8d9a5af78').toString('utf8');
const causal = reviewedFile('causal_map.js', '887f00b5b0cba0a97806c7835963f22ea090b94d3811c1329ad5b7b269ed8c26');
const search = reviewedFile('search.js', 'cf94f2bc47048929c32f36c7436deb8a96c94f46cc6e91d37dc2f83dc38f3412');
const read = path => JSON.parse(readFileSync(join(site, 'data', path), 'utf8'));
const meta = read('meta.json');
const snapshot = new Map(meta.sources?.map(s => [s.repo, s.commit]));
if (!meta.causal || snapshot.get('inference_error_review') !== '46ab481e8935c4af07fb8718ede8133c3245b9ac' ||
    snapshot.get('training_error_review') !== 'e244483e23560e6b053a18f3f50711f1582debc1') {
  incompatible('Different catalog snapshot or missing legacy causal data');
}
const loadModule = bytes => import('data:text/javascript;base64,' + bytes.toString('base64'));
const { createCausalMap, MODULES } = await loadModule(causal);
const { Index } = await loadModule(search);
const docs = read('docs.json');
const index = new Index(docs, read('bm25.json'));
const counts = values => {
  const result = new Map();
  for (const value of values) result.set(value, (result.get(value) ?? 0) + 1);
  return Object.fromEntries(result);
};

// Intercept the callbacks created by the real workbench. No rendering/layout is simulated.
let state;
function h(tag, attrs = {}, ...children) {
  return { tag, attrs, children,
    append(...nodes) { this.children.push(...nodes); },
    replaceChildren(...nodes) { this.children = nodes; },
  };
}
const map = createCausalMap({ h, docs, meta, index, readState: () => state,
  writeState: s => { state = s; }, stampFor: () => null, summaryLines: s => s });
const rows = s => [...map.getScopedRowSet(s)];
const raw = docs.map(d => read('entry/' + d.repo + '/' + d.id + '.json').yaml);
const faults = raw.flatMap((y,i) => y?.kind === '故障' ? [i] : []);
const c = i => docs[i].causal;
const count = (list, fn) => list.filter(fn).length;
const any = (list, options) => options.some(k => list.includes(k));
const byID = (list, id) => list.some(i => docs[i].id === id);
const initial = rows({}), kv = rows({cmod:'m_kv'}), loss = rows({cmod:'m_loss'});
const greedy = rows({cprn:'greedy_nospec'});
const groups = new Set(meta.causal.stack_groups.flatMap(g => g.members));
const kernels = rows({cmode:'fwd', cmod:'b_kern'});
const fixes = list => {
  const marked = list.filter(i => c(i).flags & 16);
  return { rows:list.length, marked:marked.length,
    startsPending:count(marked,i => raw[i].mitigation.fix.trim().startsWith('待定')) };
};
const stageAudit = {};
for (const stage of ['pretrain','sft','rl','ckpt_export','serving','eval_obs']) {
  const filtered = faults.filter(i => c(i).stages.includes(stage));
  stageAudit[stage] = counts(filtered.map(i => {
    const rawStage = raw[i].labels.stage;
    if (Array.isArray(rawStage) && rawStage.includes(stage)) return 'explicit';
    if (['pretrain','sft','rl'].includes(stage) && rawStage?.includes('shared')) return 'shared';
    return 'derived';
  }));
}
const moved = faults.filter(i => c(i).flags & 1);
const sameObject = (i, sub, stack) => raw[i].cause.objects.some(o =>
  o.subsystem === sub && o.stack.toLowerCase() === stack);
// Repeat the same location decision with carrier order as the only variable.
const originalDocs = structuredClone(docs);
for (const i of moved) {
  const objects = raw[i].effect.objects;
  originalDocs[i].causal.effs.sort((a,b) => objects.indexOf(a) - objects.indexOf(b));
}
const originalMap = createCausalMap({ docs:originalDocs, meta, index });
const relocated = count(moved,i => originalMap.locateEntryState(i).cmod !== map.locateEntryState(i).cmod);
const mixedPairs = faults.filter(i => c(i).subs.some(sub =>
  c(i).stacks.some(stack => !sameObject(i, sub, stack))));
const disagreeing = MODULES.flatMap(m => m.subs).filter(category => {
  const inMap = faults.filter(i => c(i).subs.includes(category));
  return index.filter({ category, allowed_rows:new Set(inMap) }).length !== inMap.length;
});

function buttons(el) {
  if (!el?.children) return [];
  return el.attrs.class === 'bar-row' ? [el] : el.children.flat().flatMap(buttons);
}
const byModule = new Map(MODULES.map(m => [m.name, m.id]));
const drill = [];
for (const m of MODULES) {
  const start = { view:'map', cmode:'fwd', cmod:m.id };
  const scopedRows = rows(start);
  const sheet = h('article');
  state = start;
  map.renderWorkbenchSheet(sheet, start, {sliceRows:faults, scopedRows});
  const bars = buttons(sheet);
  if (!bars.length && scopedRows.length) throw Error('Check the current bar DOM for ' + m.id);
  for (const button of bars) {
    const to = byModule.get(button.children[0].children[0]);
    const expected = scopedRows.filter(i => c(i)._symMods.includes(to));
    const displayed = parseInt(button.children[2].children[0], 10);
    if (!to || displayed !== expected.length) throw Error('Bar and underlying records differ');
    state = start;
    button.attrs.onclick();
    const actual = new Set(rows(state));
    const lost = count(expected, i => !actual.has(i));
    const added = actual.size - expected.length + lost;
    drill.push({from:m.id,to,displayed,after:actual.size,lost,added});
  }
}
// These two queries test the symptom shortcut, not a user-selected KV category.
const shortcut = html.match(/data-preset="([^"]+)">[^<]*长上下文/);
if (!shortcut) throw Error('Missing historical long-context shortcut');
const shortcutRows = rows({ cmod: shortcut[1] });
// Freeze the questions, repo filter and gold IDs from 5c57fac:eval/indy_cases.jsonl:28-29.
const longContext = [
  {test:'indy-029', id:'INF-1212', query:'长上下文大海捞针评测里，needle 放在段首或段尾都答得出来，挪到中段就找不到，而且上下文越长这种位置效应越明显，像是注意力被摊得越来越稀'},
  {test:'indy-030', id:'INF-1214', query:'往 prompt 前面塞一堆不带信息的填充 token 把输入撑长，推理题准确率跟着往下掉，可 perplexity 监控却是绿的甚至更好看，指标和真实推理能力反着走'},
].map(({test, id, query}) => {
  const repo = 'inference';
  const matches = d => d.repo === repo && d.id === id;
  const rank = allowed_rows => {
    const r = index.search(query, { repo, topk:10, mode:'bm25', allowed_rows }).findIndex(matches);
    return r < 0 ? null : r + 1;
  };
  const scope = new Set(shortcutRows);
  const candidates = index.filter({repo, allowed_rows:scope});
  return {test, eligible:candidates.length, kept:candidates.some(i => matches(docs[i])),
    globalBM25rank10:rank(null), scopedBM25rank10:rank(scope)};
});
const wrongDrills = drill.filter(d => d.lost || d.added);
const output = {
  commit:meta.site_commit, sources:meta.sources, site:meta.counts, normalization:meta.causal.normalization_stats,
  sourceKinds:counts(raw.map(y => y?.kind || 'negative')),
  confidence:counts(faults.map(i => docs[i].confidence)), stages:stageAudit,
  relocated, changedFirst:count(moved,i => raw[i].effect.objects[0] !== c(i).effs[0]),
  multiEffect:count(faults,i => c(i).effs.length>1),
  noKnownCause:count(faults,i => !c(i).subs.length), noKnownEffect:count(faults,i => !c(i).effs.length),
  noStackGroup:count(faults,i => !c(i).stacks.some(k => groups.has(k))),
  mixedPairs:mixedPairs.length, inconsistentCategoryCount:disagreeing.length,
  fixes:fixes(faults), kernelFixes:fixes(kernels),
  summaryContradictions:count(faults,i => (c(i).flags & 16) && docs[i].summary.includes('修复：未记录')),
  weight:{total:count(faults,i => c(i).effs.includes('模型权重')),
    quantized:rows({cmod:'m_quant'}).length, checkpoint:rows({cmod:'m_ckpt'}).length},
  signatureOnly:count(faults,i => (c(i).flags & 12) === 8),
  initial:{rows:initial.length, assignments:initial.flatMap(i => c(i).subs).length,
    unknown:count(initial,i => !c(i).subs.length), multi:count(initial,i => c(i).subs.length>1),
    withoutContent:count(initial,i => !c(i).effs.includes('输出内容'))},
  kv:{rows:kv.length, generic:count(kv,i =>
    !any(c(i).effs,['KV状态','跨请求/跨样本数据']) && !any(c(i).subs,['KV缓存','调度/服务']))},
  loss:{rows:loss.length, training:count(loss,i => docs[i].repo==='training'),
    trainingFirst40:count(loss.slice(0,40),i => docs[i].repo==='training')},
  greedy:{rows:greedy.length, before:byID(initial,'INF-1025'),after:byID(greedy,'INF-1025')},
  longContext, forwardBars:drill.length, broken:wrongDrills.length,
  expanded:count(drill,d=>d.after>d.displayed),
  example:drill.find(d => d.from==='m_kv' && d.to==='m_parse'),
};
console.log(JSON.stringify(output,null,2));
if (process.argv.includes('--check') && (wrongDrills.length || !drill.length ||
    longContext.length !== 2 || longContext.some(t => !t.kept) ||
    !output.greedy.before || !output.greedy.after)) process.exitCode = 1;
