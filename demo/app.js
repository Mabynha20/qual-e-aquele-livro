import { AutoModel, AutoModelForSeq2SeqLM, AutoModelForSequenceClassification, AutoTokenizer, env, Tensor } from "https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.3.2";
import { SentencePieceUnigram } from "./sentencepiece.js";
import { TONES, hunt, spine, tone } from "./shelf.js";

const DIM = { minilm: 384, bge: 768 };
const SHARD = 100;
const TOP = 10;
const MT = {
  "pt-en": { repo: "Xenova/opus-mt-ROMANCE-en", prefix: "" },
  "en-pt": { repo: "Xenova/opus-mt-en-ROMANCE", prefix: ">>pt_br<< " },
};
const MT_DTYPE = new URLSearchParams(location.search).get("mt") ?? "q8";

env.allowLocalModels = true;
env.localModelPath = "./models/";

const STOPWORDS = new Set(`a about after again against all also an and any are as at be because been before being between both but by
can could did do does doing down during each few for from further had has have having he her here hers herself
him himself his how i if in into is it its itself just me more most my no nor not of off on once only or other
our out over own same she should so some such than that the their them then there these they this those through
to too under until up very was we were what when where which while who whom why will with would you your`.split(/\s+/));

const PT_WORDS = new Set(`que não uma um uns umas para com por pelo pela como mas seu sua seus suas dela dele ele ela eles elas são
está estão foi era muito também numa num nos nas no na os das dos do da ao aos à às é se quando onde depois
porque garota menina mulher homem livro história
o e de em pra pro pras pros mais sem sobre entre até ou mesmo cada quem tem vai fica outro outra todos tudo esse essa este ainda já nem pai mãe filho filha garoto menino amigo amiga mundo cidade vida guerra`.split(/\s+/));
const EN_WORDS = new Set(`the and of to in is that with for his her she he who on by an at from they their it its was were has have
into after when where about girl woman man book story`.split(/\s+/));
const PT_CHARS = /[ãõçáéíóúâêôà]/;
const WORD = /[\p{L}\p{N}_]+/gu;

const words = (text) => text.toLowerCase().match(WORD) ?? [];
const tokenize = (text) => words(text).filter((w) => !STOPWORDS.has(w));

export function detectLanguage(text) {
  const ws = words(text);
  const pt = ws.filter((w) => PT_WORDS.has(w)).length + ws.filter((w) => PT_CHARS.test(w)).length;
  const en = ws.filter((w) => EN_WORDS.has(w)).length;
  return pt > en ? "pt" : "en";
}

const GLOSSARY = [
  [/(?<![\p{L}\p{N}_])bruxo(s?)(?![\p{L}\p{N}_])/giu, "feiticeiro$1"],
  [/(?<![\p{L}\p{N}_])hospício(s?)(?![\p{L}\p{N}_])/giu, "manicômio$1"],
];
const applyGlossary = (text) => GLOSSARY.reduce((t, [re, to]) => t.replace(re, to), text);

const POST_GLOSSARY = [
  [/(?<![\p{L}\p{N}_])assassin[oa]s?(?![\p{L}\p{N}_])/iu, /\b(?<!serial )(?:killer|murderer)(s?)\b/gi, "assassin$1"],
];
const fixTranslation = (original, translated) =>
  POST_GLOSSARY.reduce((t, [pt, en, to]) => (pt.test(original) ? t.replace(en, to) : t), translated);

const ABBREVIATIONS = ["Mr.", "Mrs.", "Ms.", "Dr.", "Sr.", "Jr.", "St.", "Prof.", "Lt.", "Capt.", "Gen."];
function sentencesForTranslation(text) {
  const out = [];
  for (const piece of text.trim().split(/(?<=[.!?])\s+/)) {
    if (out.length && ABBREVIATIONS.some((a) => out[out.length - 1].endsWith(a))) out[out.length - 1] += " " + piece;
    else if (piece) out.push(piece);
  }
  return out;
}

const ui = {};
let index = null;
let models = null;
const translators = {};
const excerptShards = new Map();
const rerankShards = new Map();

async function fetchCached(url, version, onBytes) {
  const cache = "caches" in self ? await caches.open(`livros-${version}`) : null;
  let response = cache && (await cache.match(url));
  if (!response) {
    response = await fetch(url, { cache: "no-cache" });
    if (!response.ok) throw new Error(`${url}: ${response.status}`);
    if (cache) await cache.put(url, response.clone());
  }
  const reader = response.body.getReader();
  const parts = [];
  let size = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    parts.push(value);
    size += value.length;
    onBytes(value.length);
  }
  const bytes = new Uint8Array(size);
  let offset = 0;
  for (const p of parts) { bytes.set(p, offset); offset += p.length; }
  return bytes.buffer;
}

async function dropOldCaches(version) {
  if (!("caches" in self)) return;
  for (const name of await caches.keys()) {
    if (name.startsWith("livros-") && name !== `livros-${version}`) await caches.delete(name);
  }
}

async function loadIndex() {
  const manifest = await (await fetch("data/manifest.json", { cache: "no-cache" })).json();
  dropOldCaches(manifest.version);
  const needed = ["books.json", "chunks.bin", "emb_i8.bin", "emb_scale.bin", "emb_bge_i8.bin", "emb_bge_scale.bin",
    "bm25_vocab.json", "bm25_offsets.bin", "bm25_docs.bin", "bm25_weights.bin"];
  const total = needed.reduce((s, f) => s + manifest.files[f], 0);
  let loaded = 0;
  const progress = (n) => { loaded += n; setLoading("data", loaded / total); };
  const buffers = await Promise.all(needed.map((f) => fetchCached(`data/${f}`, manifest.version, progress)));
  const [books, chunks, emb, scale, embBge, scaleBge, vocab, offsets, docs, weights] = buffers;
  const text = (b) => JSON.parse(new TextDecoder().decode(b));
  const meta = text(books);
  const vocabList = text(vocab);
  return {
    meta,
    n: meta.title.length,
    logSitelinks: Float64Array.from(meta.log_sitelinks),
    starts: new Uint32Array(chunks),
    emb: { minilm: new Int8Array(emb), bge: new Int8Array(embBge) },
    scale: { minilm: new Float32Array(scale), bge: new Float32Array(scaleBge) },
    termId: new Map(vocabList.map((t, i) => [t, i])),
    offsets: new Uint32Array(offsets),
    docs: new Uint16Array(docs),
    weights: new Float32Array(weights),
  };
}

async function hasGpu() {
  try {
    return !!(await navigator.gpu?.requestAdapter());
  } catch {
    return false;
  }
}

async function loadModels() {
  const manifest = await (await fetch("data/manifest.json", { cache: "no-cache" })).json();
  const gpu = await hasGpu();
  const sizes = { ...manifest.models, ...(gpu && { "reranker-livros": manifest.reranker_fp16 }) };
  const total = Object.values(sizes).reduce((a, b) => a + b, 0);
  const loaded = new Map();
  const progress_callback = (p) => {
    if (p.status !== "progress" || !p.file?.endsWith(".onnx")) return;
    loaded.set(p.name, p.loaded);
    setLoading("model", Math.min(1, [...loaded.values()].reduce((a, b) => a + b, 0) / total));
  };
  const load = async (name, Model, options = { dtype: "q8" }) => ({
    tokenizer: await AutoTokenizer.from_pretrained(name, { local_files_only: true }),
    model: await Model.from_pretrained(name, { ...options, local_files_only: true, progress_callback }),
  });
  const loadReranker = () => load("reranker-livros", AutoModelForSequenceClassification);
  const [minilm, bge, reranker] = await Promise.all([
    load("minilm-livros", AutoModel), load("bge-base", AutoModel),
    gpu ? load("reranker-livros", AutoModelForSequenceClassification, { dtype: "fp16", device: "webgpu" }).catch(loadReranker)
      : loadReranker(),
  ]);
  return { minilm, bge, reranker };
}

function translator(key) {
  translators[key] ??= (async () => {
    const { repo, prefix } = MT[key];
    const progress_callback = (p) => {
      if (p.status === "progress" && p.total) setStatus(`Baixando o tradutor, só na primeira vez (${Math.round(p.progress)}%)…`);
    };
    const [spm, tokenizer, model] = await Promise.all([
      fetch(`data/spm_${key}.json`).then((r) => r.json()).then((j) => new SentencePieceUnigram(j)),
      AutoTokenizer.from_pretrained(repo),
      AutoModelForSeq2SeqLM.from_pretrained(repo, { dtype: MT_DTYPE, progress_callback }),
    ]);
    return async (text) => {
      const ids = spm.encode(prefix + text).slice(0, 512);
      const input_ids = new Tensor("int64", BigInt64Array.from(ids, BigInt), [1, ids.length]);
      const attention_mask = new Tensor("int64", new BigInt64Array(ids.length).fill(1n), [1, ids.length]);
      const output = await model.generate({ input_ids, attention_mask });
      return tokenizer.batch_decode(output, { skip_special_tokens: true })[0].trim();
    };
  })();
  return translators[key];
}

async function embed(name, text) {
  const { tokenizer, model } = models[name];
  const inputs = await tokenizer([text], { padding: true, truncation: true, max_length: 256 });
  const out = await model(inputs);
  const v = Float32Array.from(out.sentence_embedding.data);
  let norm = 0;
  for (const x of v) norm += x * x;
  norm = Math.sqrt(norm);
  return v.map((x) => x / norm);
}

function bm25Scores(query) {
  const scores = new Float64Array(index.n);
  for (const token of tokenize(query)) {
    const t = index.termId.get(token);
    if (t === undefined) continue;
    for (let i = index.offsets[t]; i < index.offsets[t + 1]; i++) scores[index.docs[i]] += index.weights[i];
  }
  return scores;
}

function chunkSimilarity(name, c, q) {
  const emb = index.emb[name];
  const dim = DIM[name];
  let dot = 0;
  const base = c * dim;
  for (let d = 0; d < dim; d++) dot += emb[base + d] * q[d];
  return dot * index.scale[name][c];
}

function semanticScores(name, q) {
  const scores = new Float64Array(index.n).fill(-Infinity);
  for (let b = 0; b < index.n; b++) {
    for (let c = index.starts[b]; c < index.starts[b + 1]; c++) {
      const s = chunkSimilarity(name, c, q);
      if (s > scores[b]) scores[b] = s;
    }
  }
  return scores;
}

function ranks(scores) {
  const order = Array.from({ length: scores.length }, (_, i) => i);
  order.sort((a, b) => scores[b] - scores[a] || a - b);
  const r = new Float64Array(scores.length);
  order.forEach((book, position) => { r[book] = position + 1; });
  return r;
}

function bestChunk(book, q) {
  let best = index.starts[book];
  let bestScore = -Infinity;
  for (let c = index.starts[book]; c < index.starts[book + 1]; c++) {
    const s = chunkSimilarity("minilm", c, q);
    if (s > bestScore) { bestScore = s; best = c; }
  }
  return best - index.starts[book];
}

function rerankChunks(book) {
  const size = index.meta.rerank.shard;
  const shard = Math.floor(book / size);
  if (!rerankShards.has(shard)) {
    rerankShards.set(shard, fetch(`data/rerank/${String(shard).padStart(3, "0")}.json`, { cache: "no-cache" }).then((r) => r.json()));
  }
  return rerankShards.get(shard).then((s) => s[book % size]);
}

const byScore = (scores) => Array.from({ length: scores.length }, (_, i) => i).sort((a, b) => scores[b] - scores[a] || a - b);

async function rerankerScores(english, candidates) {
  const texts = await Promise.all(candidates.map(rerankChunks));
  const owner = texts.flatMap((chunks, i) => chunks.map(() => i));
  const pairs = texts.flat();
  const { tokenizer, model } = models.reranker;
  const best = new Float64Array(candidates.length).fill(-Infinity);
  for (let s = 0; s < pairs.length; s += 32) {
    const batch = pairs.slice(s, s + 32);
    const inputs = await tokenizer(batch.map(() => english), { text_pair: batch, padding: true, truncation: true, max_length: 256 });
    const logits = (await model(inputs)).logits.data;
    batch.forEach((_, j) => { best[owner[s + j]] = Math.max(best[owner[s + j]], logits[j]); });
  }
  return best;
}

export async function search(query, k = TOP) {
  let english = query;
  if (detectLanguage(query) === "pt") {
    const translate = await translator("pt-en");
    english = fixTranslation(query, await translate(applyGlossary(query)));
  }
  const q = await embed("minilm", english);
  const qBge = await embed("bge", index.meta.bge_prefix + english);
  const all = [ranks(bm25Scores(english)), ranks(semanticScores("minilm", q)), ranks(semanticScores("bge", qBge))];
  const { rrf_k: k0, rerank } = index.meta;
  const fused = new Float64Array(index.n);
  const pool = new Float64Array(index.n);
  const final = new Float64Array(index.n);
  for (let b = 0; b < index.n; b++) {
    fused[b] = all.reduce((s, r) => s + 1 / (k0 + r[b]), 0);
    pool[b] = fused[b] + rerank.pool_popularity * index.logSitelinks[b];
    final[b] = fused[b] + rerank.popularity * index.logSitelinks[b];
  }
  const candidates = byScore(pool).slice(0, rerank.top);
  const ce = await rerankerScores(english, candidates);
  const reordered = candidates.map((b, i) => [b, ce[i], i]).sort((x, y) => y[1] - x[1] || x[2] - y[2]);
  reordered.forEach(([b], i) => { final[b] += 10 + rerank.weight / (k0 + i + 1); });
  const books = byScore(final).slice(0, k);
  return { english, books, scores: final, excerpts: books.map((b) => bestChunk(b, q)) };
}

async function excerpt(book, chunk) {
  const shard = Math.floor(book / SHARD);
  if (!excerptShards.has(shard)) {
    excerptShards.set(shard, fetch(`data/excerpts/${String(shard).padStart(3, "0")}.json`, { cache: "no-cache" }).then((r) => r.json()));
  }
  return (await excerptShards.get(shard))[book % SHARD][chunk];
}

const loading = { data: 0, model: 0 };
function setLoading(part, fraction) {
  loading[part] = fraction;
  const pct = Math.round(((loading.data * 130 + loading.model * 160) / 290) * 100);
  ui.meter.value = pct;
  ui.status.textContent = pct < 100 ? `Acendendo as velas da biblioteca (${pct}%)…` : "";
}

function setStatus(text) {
  ui.status.textContent = text;
}

const el = (tag, attrs = {}, ...children) => {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k === "class") node.className = v;
    else if (k.startsWith("on")) node.addEventListener(k.slice(2), v);
    else node.setAttribute(k, v);
  }
  for (const c of children) if (c != null) node.append(c);
  return node;
};

const bookTitle = (book) => index.meta.title_br[book] ?? index.meta.title_auto?.[book] ?? index.meta.title[book];

function why(book, chunk) {
  const m = index.meta;
  const details = el("details", { class: "why" }, el("summary", {}, "Por que esse livro?"));
  const body = el("div", { class: "why-body" }, el("p", { class: "muted" }, "Carregando o trecho…"));
  details.append(body);
  details.addEventListener("toggle", async () => {
    if (!details.open || body.dataset.ready) return;
    body.dataset.ready = "1";
    const text = await excerpt(book, chunk);
    const quote = el("blockquote", { lang: "en" }, text);
    const translate = el("button", { class: "link", type: "button" }, "Traduzir para o português");
    translate.addEventListener("click", async () => {
      translate.disabled = true;
      translate.textContent = "Traduzindo…";
      const toPortuguese = await translator("en-pt");
      const parts = [];
      for (const s of sentencesForTranslation(text)) parts.push(await toPortuguese(s));
      setStatus("");
      quote.textContent = parts.join(" ");
      quote.lang = "pt-BR";
      translate.replaceWith(el("p", { class: "muted small" }, "Tradução automática. ",
        el("button", { class: "link", type: "button", onclick: () => { quote.textContent = text; quote.lang = "en"; } }, "Ver original")));
    });
    body.replaceChildren(
      el("p", { class: "muted" }, "Trecho do resumo do enredo que mais combina com o que você descreveu:"),
      quote, translate,
      m.url[book]
        ? el("p", {}, el("a", { href: m.url[book], target: "_blank", rel: "noopener" }, "Ler o resumo completo na Wikipédia"))
        : el("p", { class: "muted small" }, "Este livro não tem resumo de enredo na Wikipédia; o resumo foi escrito para este projeto."),
    );
  });
  return details;
}

function openBook(rank, book, chunk) {
  const m = index.meta;
  const titleBr = m.title_br[book];
  const titleAuto = titleBr ? null : m.title_auto?.[book];
  const author = m.author[book] ?? "Autor desconhecido";
  ui.book.style.setProperty("--tone", TONES[tone(book)]);
  ui.book.setAttribute("aria-labelledby", "book-title");
  ui.book.replaceChildren(...[
    el("p", { class: "book__rank" }, rank === 1 ? "1º lugar, o mais provável" : `${rank}º lugar`),
    el("h3", { id: "book-title" }, titleBr ?? titleAuto ?? m.title[book]),
    titleBr ? el("p", { class: "original" }, `Título original: ${m.title[book]}`) : null,
    titleAuto ? el("p", { class: "original" }, el("span", { class: "auto-tag" }, "Tradução livre do título"),
      `Título original: ${m.title[book]}`) : null,
    el("p", { class: "meta" }, m.year[book] ? `${author}, ${m.year[book]}` : author),
    m.genres[book].length ? el("ul", { class: "genres", "aria-label": "Gêneros" }, ...m.genres[book].map((g) => el("li", {}, g))) : null,
    why(book, chunk),
  ].filter(Boolean));
}

function shelfOfResults(books, excerpts) {
  const m = index.meta;
  const buttons = books.map((book, i) => {
    const button = spine(bookTitle(book), book, "button");
    button.classList.add("spine--btn");
    button.type = "button";
    button.setAttribute("aria-label", `${i + 1}º lugar: ${bookTitle(book)}, ${m.author[book] ?? "autor desconhecido"}`);
    button.setAttribute("aria-controls", "book");
    button.append(el("span", { class: "spine__rank", "aria-hidden": "true" }, String(i + 1)));
    button.addEventListener("click", () => pick(i));
    button.addEventListener("keydown", (e) => {
      const next = { ArrowRight: i + 1, ArrowLeft: i - 1, Home: 0, End: books.length - 1 }[e.key];
      if (next === undefined || next < 0 || next >= books.length) return;
      e.preventDefault();
      pick(next);
      buttons[next].focus();
    });
    return button;
  });
  function pick(i) {
    buttons.forEach((b, j) => b.setAttribute("aria-current", String(i === j)));
    buttons[i].scrollIntoView({ block: "nearest", inline: "nearest" });
    openBook(i + 1, books[i], excerpts[i]);
  }
  ui.results.replaceChildren(...buttons.map((b) => el("li", {}, b)));
  pick(0);
}

function randomBooks(n) {
  return Array.from({ length: n }, () => {
    const book = Math.floor(Math.random() * index.n);
    return { book, title: bookTitle(book) };
  });
}

async function runSearch(event) {
  event?.preventDefault();
  const query = ui.query.value.trim();
  if (!query) {
    ui.query.focus();
    setStatus("Escreva o que você lembra da história: personagens, cenário, o que acontece.");
    return;
  }
  ui.button.disabled = true;
  ui.button.firstChild.nodeValue = "Procurando…";
  let shelf = null;
  try {
    await ready;
    if (detectLanguage(query) === "pt" && !translators["pt-en"]) setStatus("Preparando o tradutor…");
    else setStatus("Procurando entre 9.761 livros…");
    shelf = hunt(ui.stage, randomBooks(48));
    if (shelf) ui.stage.scrollIntoView({ behavior: "smooth", block: "nearest" });
    const t0 = performance.now();
    const { english, books, excerpts } = await search(query);
    const ms = Math.round(performance.now() - t0);
    await shelf?.land({ book: books[0], title: bookTitle(books[0]) });
    setStatus("");
    ui.translated.textContent = english !== query ? `Busquei em inglês por: ${english}` : "";
    shelfOfResults(books, excerpts);
    ui.resultsSection.hidden = false;
    ui.resultsSection.dataset.ms = String(ms);
    ui.resultsHeading.focus({ preventScroll: true });
    ui.resultsSection.scrollIntoView({ behavior: matchMedia("(prefers-reduced-motion: reduce)").matches ? "auto" : "smooth", block: "start" });
  } catch (err) {
    shelf?.stop();
    console.error(err);
    setStatus(`A busca falhou: ${err.message}. Recarregue a página e tente de novo.`);
  } finally {
    ui.button.disabled = false;
    ui.button.firstChild.nodeValue = "Procurar na estante";
  }
}

for (const id of ["form", "query", "button", "status", "meter", "results", "resultsSection", "resultsHeading", "translated", "stage", "book"]) {
  ui[id] = document.getElementById(id);
}
ui.form.addEventListener("submit", runSearch);
ui.query.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey) runSearch(e);
});
for (const example of document.querySelectorAll("[data-example]")) {
  example.addEventListener("click", () => {
    ui.query.value = example.dataset.example;
    runSearch();
  });
}

const ready = Promise.all([
  loadIndex().then((i) => { index = i; }),
  loadModels().then((m) => { models = m; setLoading("model", 1); }),
]).then(() => {
  setLoading("data", 1);
  env.allowLocalModels = false;
  document.body.dataset.ready = "1";
  setStatus("Pronto: 9.761 livros na estante.");
}).catch((err) => {
  console.error(err);
  setStatus(`Não consegui abrir o catálogo (${err.message}). Recarregue a página.`);
  throw err;
});

window.livros = { search, detectLanguage, translator, ready, meta: () => index.meta };
