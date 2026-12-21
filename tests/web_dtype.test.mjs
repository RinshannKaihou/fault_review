import test from 'node:test';
import assert from 'node:assert/strict';
import { Index } from '../web/src/search.js';

// Same full-text evidence for both formats; the operator mentions them in passing.
const docs = ['MatMul overflow', 'FP32 转 FP16', 'FP16 转 FP32'].map((title, id) => ({title, id, links: []}));
const both = [0, 2, 1, 1, 2, 1];
const index = new Index(docs, {
  n: 3, dl: [10, 10, 10], avgdl: 10, k1: 1.5, b: 0.75,
  postings: {fp32: both, fp16: both, matmul: [0, 1]},
});
const first = query => index.search(query)[0].title;

test('prefer the stated precision transition, respecting direction', () => {
  assert.equal(first('权重 fp32 转为 fp16'), 'FP32 转 FP16');
  assert.equal(first('fp16 to fp32'), 'FP16 转 FP32');
});

test('keep operator evidence and do not infer a pair from a repeated precision', () => {
  assert.equal(first('MatMul fp32 fp16 overflow'), 'MatMul overflow');
  assert.equal(first('fp16 fp16'), 'MatMul overflow');
});

function winner(title, query) {
  const rows = ['neutral', title].map((title, id) => ({title, id, links: []}));
  const shared = [0, 2, 1, 1];
  const ix = new Index(rows, {
    n: 2, dl: [10, 10], avgdl: 10, k1: 1.5, b: 0.75,
    postings: {fp32: shared, fp16: shared, bf16: shared, int8: shared},
  });
  return ix.search(query)[0].title;
}

for (const [title, forward, reverse] of [
  ['FP16：FP32 转 FP16', 'fp32 to fp16', 'fp16 to fp32'],
  ['FP32：FP16→FP32', 'fp16 转为 fp32', 'fp32 转 fp16'],
  ['FP32 对比 BF16：INT8 -> BF16', 'int8 转 bf16', 'bf16 转 int8'],
]) {
  test(`only the explicit conversion counts: ${title}`, () => {
    assert.equal(winner(title, forward), title);
    assert.equal(winner(title, reverse), 'neutral');
    assert.equal(winner(title, 'fp32 转 bf16'), 'neutral');
  });
}

test('Chinese conversions require an affirmative connector within one clause', () => {
  for (const text of ['FP16 与 FP32 对比：不转 FP16', 'FP32 对比结果；转 FP16', 'FP32 不转 FP16', 'FP32 未改为 FP16']) {
    assert.equal(winner(text, 'fp32 转 fp16'), 'neutral', text);
    assert.equal(first(text), 'MatMul overflow', text);
  }
  const title = 'bf16 权重加载时被强转 fp16 溢出为 inf';
  assert.equal(winner(title, 'bf16 的权重被硬塞进 fp16 里'), title);
});

test('repetition and comparison are not conversions in either title or query', () => {
  for (const text of ['fp32 vs fp16', 'fp32/fp16', 'fp32 与 fp16 对比', 'fp32 fp16 fp32']) {
    assert.equal(winner(text, 'fp32 转 fp16'), 'neutral', text);
    assert.equal(first(text), 'MatMul overflow', text);
  }
});
