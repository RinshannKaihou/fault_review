import test from 'node:test';
import assert from 'node:assert/strict';
import { Index } from '../web/src/search.js';

// A clear lexical winner vs a runner-up with much better semantic rank.
const docs = Array.from({length: 66}, (_, id) => ({id, links: []}));
const index = new Index(docs, {postings: {}});
index.denseScores = () => docs.map(({id}) => 66 - id);
function run(scores, mode = 'hybrid') {
  index.bm25Scores = () => docs.map(({id}) => scores[id] ?? 0);
  return index.search('example', {mode}, [1])[0];
}
test('a large lexical lead survives fusion; near ties still defer to dense', () => {
  assert.equal(run({65: 100, 45: 60}).id, 65);
  assert.equal(run({10: 100, 0: 60}).id, 0); // both channels already agree on the shortlist
  assert.equal(run({65: 100, 45: 99}).id, 45);
  assert.equal(run({65: 100, 45: 100}).id, 45);
  assert.equal(run({}, 'hybrid').id, 0);
  assert.equal(run({65: 100}, 'bm25').id, 65);
  assert.equal(run({65: 100}, 'dense').id, 0);
});
