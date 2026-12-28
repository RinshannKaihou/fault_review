// Retrieval core shared by the browser (app.js) and the Node eval (web/eval/rank.mjs), so the
// gated code is the shipped code. Ports fault_rag/search.py — filters, BM25, RRF, lookup,
// related — with one deliberate change: the tokenizer is bigram-only (see web/build_site.py).
// Option names stay snake_case to match the Python signature and the eval case filters.

export const RRF_K = 60;
const LATIN_RE = /[a-z0-9][a-z0-9_.\-\/#]*/g;
const SUB_RE = /[a-z0-9]+/g;
const SPLIT_ALNUM_RE = /[a-z]+|[0-9]+/g;
const CJK_RUN_RE = /[一-鿿]+/g;
const EN_STOPWORDS = new Set([
  "the", "a", "an", "of", "to", "in", "on", "for", "with", "by", "from", "as", "at",
  "into", "over", "while", "every", "that", "this", "is", "are", "be", "or", "and", "when", "after", "makes",
]);
const ID_SHAPED = /^(?:[a-z][a-z0-9_-]{0,62}\/)?(?:[A-Z][A-Z0-9]*-\d+|NEG-[A-Z0-9-]+)$/;
// Old Markdown ids (inference 1.44 / K9.3, training HW.01 / RL-RO.01), retired 2026-10-26.
const LEGACY_ID_SHAPED = /^(?:\d+|[A-Z][A-Z0-9-]*)\.\d+$/;

function expandLatinTokens(rawTokens) {
  const toks = [];
  for (const raw of rawTokens) {
    const t = raw.replace(/\.+$/, "");
    if (!t || EN_STOPWORDS.has(t)) continue;
    toks.push(t);
    const subs = t.match(SUB_RE) || [];
    if (subs.length > 1) {
      for (const s of subs) {
        if (s.length >= 2 && !EN_STOPWORDS.has(s)) {
          toks.push(s);
          for (const p of s.match(SPLIT_ALNUM_RE) || []) {
            if (p.length >= 2 && p !== s && !EN_STOPWORDS.has(p)) toks.push(p);
          }
        }
      }
    } else {
      for (const p of t.match(SPLIT_ALNUM_RE) || []) {
        if (p.length >= 2 && p !== t && !EN_STOPWORDS.has(p)) toks.push(p);
      }
    }
  }
  return toks;
}

// Byte-identical to build_site.tokenize (checked by web/eval/check_web.py).
export function tokenize(text) {
  text = text.toLowerCase();
  const toks = expandLatinTokens(text.match(LATIN_RE) || []);
  for (const run of text.match(CJK_RUN_RE) || []) {
    if (run.length === 1) toks.push(run);
    else for (let i = 0; i < run.length - 1; i++) toks.push(run.slice(i, i + 2));
  }
  return toks;
}

// The cause subsystem (e.g. KV缓存) or a negative kind (neg_rejected).
const categoryMatches = (e, category) => e.category.toLowerCase() === category.toLowerCase();

function passes(e, f) {
  if (e.entry_type === "pointer" && !f.include_pointers) return false;
  if (f.repo && e.repo !== f.repo) return false;
  if (f.category && !categoryMatches(e, f.category)) return false;
  if (f.confidence && (e.confidence || "") !== f.confidence) return false;
  if (f.pattern && e.pattern !== f.pattern && (!e.pattern || e.repo + "/" + e.pattern !== f.pattern)) return false;
  if (f.neg != null && !!e.neg !== f.neg) return false;
  return true;
}

// {row: rank} over eligible rows, best score = rank 0; ties keep row order (stable sort).
function ranks(scores, eligible) {
  const order = [...eligible].sort((a, b) => scores[b] - scores[a]);
  return new Map(order.map((i, r) => [i, r]));
}

const positiveRanks = (scores, eligible) => ranks(scores, eligible.filter((i) => scores[i] > 0));

// Fuse rank maps; Map insertion order reproduces the Python dict order that breaks score ties.
function rrfScores(...rankings) {
  const fused = new Map();
  for (const ranking of rankings) {
    for (const [i, r] of ranking) fused.set(i, (fused.get(i) ?? 0) + 1 / (RRF_K + r));
  }
  return fused;
}

// Read adjacent mentions before tokenization drops arrows, “to” and repetitions.
function conversions(text) {
  const pairs = new Set();
  let prev;
  for (const match of text.toLowerCase().matchAll(/\b(?:bf|fp|float|bfloat|u?int)\d+\b/g)) {
    if (prev && prev[0] !== match[0]) {
      const gap = text.slice(prev.index + prev[0].length, match.index).trim();
      if (/^(?:->|=>|→|⇒|to|into|cast to)$/i.test(gap) ||
          /^(?:的?权重)?(?:加载时)?被?(?:(?:强制?)?转换?[为成到至]?|改为|降至|升至|硬?[塞装存写放压]进)$/.test(gap)) {
        pairs.add(`${prev[0]}:${match[0]}`);
      }
    }
    prev = match;
  }
  return pairs;
}

export class Index {
  // docs: data/docs.json rows; bm25: data/bm25.json; vectors: Float32Array (n * dim) or null.
  constructor(docs, bm25, vectors = null, dim = 0) {
    this.docs = docs;
    this.bm25 = { ...bm25, postings: new Map(Object.entries(bm25.postings)) };
    this.vectors = vectors;
    this.dim = dim;
    this.byId = new Map();
    this.byName = new Map();
    this.byKey = new Map();
    const add = (m, k, i) => (m.has(k) ? m.get(k).push(i) : m.set(k, [i]));
    docs.forEach((e, i) => {
      add(this.byId, e.id, i);
      for (const alias of new Set([e.name, ...(e.aliases || [])])) add(this.byName, alias, i);
      this.byKey.set(`${e.repo}\u0000${e.id}`, i);
    });
  }

  bm25Scores(tokens, query = "") {
    const { k1, b, n, avgdl, dl, postings } = this.bm25;
    const N = Math.max(1, n);
    const out = new Float64Array(n);
    const idf = df => Math.log(1 + (N - df + 0.5) / (df + 0.5));
    for (const t of new Set(tokens)) {
      const p = postings.get(t);
      if (!p) continue;
      const weight = idf(p.length / 2);
      for (let j = 0; j < p.length; j += 2) {
        const i = p[j], f = p[j + 1];
        const denom = f + k1 * (1 - b + b * dl[i] / avgdl);
        out[i] += weight * f * (k1 + 1) / denom;
      }
    }
    // A Chinese question often names its subject with a single Latin term.
    // Keep generic negative sections searchable, but discount boilerplate
    // matches that miss that term. Only use an existing, unsplit posting.
    const latin = [...new Set(query.toLowerCase().match(LATIN_RE) || [])]
      .filter(t => postings.has(t) && tokens.includes(t));
    // Short subjects (e.g. KL) still disambiguate a longer context word (batch).
    if (latin.length === 1 && /^[a-z]{3,}$/.test(latin[0]) && /[一-鿿]/.test(query)) {
      const rows = postings.get(latin[0]);
      const hits = new Set();
      for (let j = 0; j < rows.length; j += 2) hits.add(rows[j]);
      for (let i = 0; i < n; i++) {
        if (out[i] && this.docs[i].neg && !hits.has(i)) out[i] *= 0.5;
      }
    }
    // For Latin-only queries the acronym may be the only subject term
    // shared with a Chinese title. Count one IDF vote per distinct acronym.
    const acronyms = /[一-鿿]/.test(query) ? [] : query.match(/\b[A-Z]{3,}\b/g) || [];
    for (const t of new Set(acronyms)) {
      const key = t.toLowerCase();
      const rows = postings.get(key);
      if (!rows || !tokens.includes(key)) continue;
      const weight = idf(rows.length / 2);
      for (let j = 0; j < rows.length; j += 2) {
        const i = rows[j];
        if (tokenize(this.docs[i].title || "").includes(key)) out[i] += weight;
      }
    }
    // Count each matching title once per distinct directed conversion.
    for (const pair of conversions(query)) {
      const pairRows = [];
      const [from] = pair.split(":");
      const rows = postings.get(from) || [];
      for (let j = 0; j < rows.length; j += 2) {
        const i = rows[j];
        if (conversions(this.docs[i].title || "").has(pair)) pairRows.push(i);
      }
      const weight = idf(pairRows.length);
      for (const i of pairRows) out[i] += weight;
    }
    return out;
  }

  denseScores(qv, eligible) {
    const { vectors: V, dim } = this;
    const out = new Float64Array(this.docs.length);
    for (const i of eligible) {
      let s = 0;
      for (let d = 0, o = i * dim; d < dim; d++) s += V[o + d] * qv[d];
      out[i] = s;
    }
    return out;
  }

  // Rows passing the filters, in catalog order: the browse view, and search's candidate set.
  filter({ repo, category, confidence, include_neg = true, include_pointers = false,
           pattern, allowed_rows = null } = {}) {
    if (pattern && !repo && !pattern.includes("/") &&
        new Set(this.docs.filter(e => e.pattern === pattern).map(e => e.repo)).size > 1) {
      throw new Error("Ambiguous pattern. Use repo/pattern or select a source");
    }
    const f = { repo, category, confidence, pattern, include_pointers,
                neg: include_neg ? null : false };
    const rows = [];
    this.docs.forEach((e, i) => {
      if (allowed_rows && !allowed_rows.has(i)) return;
      if (passes(e, f)) rows.push(i);
    });
    return rows;
  }

  // mode: "bm25" | "dense" | "hybrid"; dense and hybrid need the query vector qv.
  search(query, { topk = 8, mode = "bm25", ...filters } = {}, qv = null) {
    if (mode !== "bm25" && !qv) throw new Error(`mode ${mode} needs a query vector`);
    const eligible = this.filter(filters);
    if (!eligible.length) return [];

    let denseR = new Map(), bm25R = new Map();
    if (mode === "hybrid" || mode === "dense") denseR = ranks(this.denseScores(qv, eligible), eligible);
    const lexical = mode === "hybrid" || mode === "bm25" ? this.bm25Scores(tokenize(query), query) : null;
    if (lexical) bm25R = positiveRanks(lexical, eligible);
    const fused = rrfScores(denseR, bm25R);
    // RRF loses the magnitude of a lexical lead. Restore half the relative
    // gap, capped at a quarter of one channel's top vote. No boost for ties.
    if (mode === "hybrid" && bm25R.size >= 2) {
      const [first, second] = bm25R.keys();
      const lead = 1 - lexical[second] / lexical[first];
      // Never promote past the score of a lexical winner already supported
      // by a dense rank of K/2, or change that strong consensus itself.
      const ceiling = 1 / RRF_K + 1 / (RRF_K + RRF_K / 2);
      const score = fused.get(first);
      if (score < ceiling) fused.set(first, Math.min(ceiling, score + Math.min(0.25, lead / 2) / RRF_K));
    }
    const order = [...fused.keys()].sort((a, b) => fused.get(b) - fused.get(a));

    return order.slice(0, topk).map((i, n) => {
      const e = this.docs[i];
      return {
        rank: n + 1,
        score: Math.round(fused.get(i) * 1e6) / 1e6,
        dense_rank: denseR.get(i) ?? null,
        bm25_rank: bm25R.get(i) ?? null,
        rerank_rank: null,          // the cross-encoder only runs in the CLI
        row: i,
        id: e.id, name: e.name, title: e.title, summary: e.summary,
        repo: e.repo, category: e.category, confidence: e.confidence, status: e.status,
        pattern: e.pattern, neg: e.neg, entry_type: e.entry_type,
        name_ambiguous: e.name_ambiguous, same_name_ids: e.same_name_ids,
        file: e.file, line: e.line, links: e.links.slice(0, 6),
      };
    });
  }

  // Exact id, name / alias, then name substring for non-ID queries. Returns row numbers. Old
  // Markdown ids are not resolved (the UI explains, see LEGACY_ID_SHAPED).
  lookup(q) {
    if (q.includes("/") && ID_SHAPED.test(q)) return this.exactLookup(q);
    if (this.byId.has(q)) return this.byId.get(q);
    // an unknown catalog ID must not partially match another
    if (ID_SHAPED.test(q) || LEGACY_ID_SHAPED.test(q)) return [];
    if (this.byName.has(q)) return this.byName.get(q);
    const ql = q.toLowerCase();
    const rows = [];
    for (let i = 0; i < this.docs.length && rows.length < 10; i++) {
      const e = this.docs[i];
      if (e.name.toLowerCase().includes(ql) || e.id.toLowerCase().includes(ql)) rows.push(i);
    }
    return rows;
  }

  // Only the exact tiers of lookup (id, name/alias): the page shows these as an
  // "ID match" above the search results, where a name-substring hit would be noise.
  exactLookup(q) {
    if (q.includes("/") && ID_SHAPED.test(q)) {
      const row = this.byKey.get(q.replace("/", "\u0000"));
      return row === undefined ? [] : [row];
    }
    if (this.byId.has(q)) return this.byId.get(q);
    return ID_SHAPED.test(q) || LEGACY_ID_SHAPED.test(q) ? [] : (this.byName.get(q) || []);
  }

  isIdShaped(q) {
    return ID_SHAPED.test(q);
  }

  isLegacyIdShaped(q) {
    return LEGACY_ID_SHAPED.test(q);
  }

  // Walk cross-reference links from the lookup hits: [{row, link_kind}], seeds excluded.
  related(q, depth = 1) {
    const seeds = this.lookup(q);
    if (seeds.length > 1 && seeds.some(i => !["inference", "training"].includes(this.docs[i].repo))) {
      throw new Error("Ambiguous entry. Use repo/id");
    }
    return this.relatedFrom(seeds, depth);
  }

  relatedFrom(seeds, depth = 1) {
    const seen = new Set(seeds);
    let frontier = [...seeds];
    const out = [];
    for (let d = 0; d < Math.max(1, depth); d++) {
      const next = [];
      for (const s of frontier) {
        for (const link of this.docs[s].links) {
          const i = this.byKey.get(`${link.repo}\u0000${link.id}`);
          if (i === undefined || seen.has(i)) continue;
          seen.add(i);
          out.push({ row: i, link_kind: link.kind });
          next.push(i);
        }
      }
      frontier = next;
    }
    return out;
  }
}
