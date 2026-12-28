import test from 'node:test';
import assert from 'node:assert/strict';
import { Index } from '../web/src/search.js';

test('an explicit acronym in a long policy beats a short generic bigram match', () => {
  const docs = ['policy', 'generic'].map(id => ({id, neg: true, links: []}));
  const common = [0, 1, 1, 1];
  const ix = new Index(docs, {
    n: 2, dl: [190, 10], avgdl: 100, k1: 1.5, b: 0.75,
    postings: {oom: [0, 1], kl: common, gpu: common, 静默: common, 默故: common, 故障: common, 编目: common},
  });
  for (const query of ['OOM 静默故障 编目', 'oom 静默故障 编目']) {
    assert.equal(ix.search(query)[0].id, 'policy');
  }
  assert.equal(ix.search('静默故障 编目')[0].id, 'generic');
  assert.equal(ix.search('XOOM 静默故障 编目')[0].id, 'generic');
  assert.equal(ix.search('OOM2 静默故障 编目')[0].id, 'generic');
  assert.equal(ix.search('OOM GPU 静默故障 编目')[0].id, 'generic');
  assert.equal(ix.search('OOM KL 静默故障 编目')[0].id, 'generic');
  assert.equal(ix.search('OOM oom XOOM 静默故障 编目')[0].id, 'policy');
});

test('prefer an acronym in the title to a passing mention of a sibling', () => {
  const docs = ['GDPO advantage', 'GRPO advantage'].map(title => ({title, links: []}));
  const ix = new Index(docs, {
    n: 2, dl: [100, 100], avgdl: 100, k1: 1.5, b: 0.75,
    postings: {grpo: [0, 3, 1, 2], gdpo: [0, 2, 1, 3], advantage: [0, 1, 1, 1]},
  });
  for (const name of ['GRPO', 'GDPO']) {
    assert.equal(ix.search(`${name} advantage`)[0].title, `${name} advantage`);
  }
});
