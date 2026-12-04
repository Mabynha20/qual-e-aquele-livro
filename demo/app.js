// "Qual é aquele livro?": busca inteira no navegador, sem servidor.
// Mesma conta do src/search.py: BM25 + MiniLM ajustado, fundidos por RRF, + bônus de popularidade.
// Consultas em português são traduzidas para o inglês antes (MarianMT, via transformers.js).
// Os arquivos de data/ e models/ são gerados por src/export_demo.py.

import { AutoModel, AutoModelForSeq2SeqLM, AutoTokenizer, env, Tensor } from "https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.3.2";
import { SentencePieceUnigram } from "./sentencepiece.js";

const DIM = 384;
const SHARD = 100;
const TOP = 10;
// Tradutores MarianMT em ONNX (Xenova). A entrada é tokenizada pelo sentencepiece.js, igual ao Python.
const MT = {
  "pt-en": { repo: "Xenova/opus-mt-ROMANCE-en", prefix: "" },
  "en-pt": { repo: "Xenova/opus-mt-en-ROMANCE", prefix: ">>pt_br<< " },
};
const MT_DTYPE = new URLSearchParams(location.search).get("mt") ?? "q8"; // ?mt=fp16 para testar outra precisão

env.allowLocalModels = true; // o MiniLM ajustado vem da própria página (models/); os tradutores, do Hugging Face
env.localModelPath = "./models/"; // caminho relativo: com URL completa (http://...) a biblioteca ignora

// ---------------------------------------------------------------------------
// Texto: mesmas regras do src/search.py e do src/translate.py
// ---------------------------------------------------------------------------

const STOPWORDS = new Set(`a about after again against all also an and any are as at be because been before being between both but by
can could did do does doing down during each few for from further had has have having he her here hers herself
him himself his how i if in into is it its itself just me more most my no nor not of off on once only or other
our out over own same she should so some such than that the their them then there these they this those through
to too under until up very was we were what when where which while who whom why will with would you your`.split(/\s+/));

const PT_WORDS = new Set(`que não uma um uns umas para com por pelo pela como mas seu sua seus suas dela dele ele ela eles elas são
está estão foi era muito também numa num nos nas no na os das dos do da ao aos à às é se quando onde depois
porque garota menina mulher homem livro história`.split(/\s+/));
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

// Palavras que o tradutor erra ("bruxo" sai "witch"): troca por um sinônimo antes de traduzir.
const GLOSSARY = [
  [/(?<![\p{L}\p{N}_])bruxo(s?)(?![\p{L}\p{N}_])/giu, "feiticeiro$1"],
  [/(?<![\p{L}\p{N}_])hospício(s?)(?![\p{L}\p{N}_])/giu, "manicômio$1"],
];
const applyGlossary = (text) => GLOSSARY.reduce((t, [re, to]) => t.replace(re, to), text);

const ABBREVIATIONS = ["Mr.", "Mrs.", "Ms.", "Dr.", "Sr.", "Jr.", "St.", "Prof.", "Lt.", "Capt.", "Gen."];
function sentencesForTranslation(text) {
  const out = [];
  for (const piece of text.trim().split(/(?<=[.!?])\s+/)) {
    if (out.length && ABBREVIATIONS.some((a) => out[out.length - 1].endsWith(a))) out[out.length - 1] += " " + piece;
    else if (piece) out.push(piece);
  }
  return out;
}

// ---------------------------------------------------------------------------
// Carregamento (com cache no navegador: a base só é baixada na primeira visita)
// ---------------------------------------------------------------------------

const ui = {};
let index = null;
let encoder = null;
const translators = {};
const excerptShards = new Map();

async function fetchCached(url, version, onBytes) {
  const cache = "caches" in self ? await caches.open(`livros-${version}`) : null;
  let response = cache && (await cache.match(url));
  if (!response) {
    response = await fetch(url, { cache: "no-cache" }); // revalida: nunca grava um arquivo velho do cache HTTP com a versão nova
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
  const needed = ["books.json", "chunks.bin", "emb_i8.bin", "emb_scale.bin",
    "bm25_vocab.json", "bm25_offsets.bin", "bm25_docs.bin", "bm25_weights.bin"];
  const total = needed.reduce((s, f) => s + manifest.files[f], 0);
  let loaded = 0;
  const progress = (n) => { loaded += n; setLoading("data", loaded / total); };
  const buffers = await Promise.all(needed.map((f) => fetchCached(`data/${f}`, manifest.version, progress)));
  const [books, chunks, emb, scale, vocab, offsets, docs, weights] = buffers;
  const text = (b) => JSON.parse(new TextDecoder().decode(b));
  const meta = text(books);
  const vocabList = text(vocab);
  return {
    meta,
    n: meta.title.length,
    bonus: Float64Array.from(meta.bonus),
    starts: new Uint32Array(chunks),
    emb: new Int8Array(emb),
    scale: new Float32Array(scale),
    termId: new Map(vocabList.map((t, i) => [t, i])),
    offsets: new Uint32Array(offsets),
    docs: new Uint16Array(docs),
    weights: new Float32Array(weights),
  };
}

async function loadEncoder() {
  const tokenizer = await AutoTokenizer.from_pretrained("minilm-livros", { local_files_only: true });
  const model = await AutoModel.from_pretrained("minilm-livros", { dtype: "q8", local_files_only: true });
  return { tokenizer, model };
}

// Devolve uma função texto -> tradução (decodificação gulosa, como num_beams=1 no Python).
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

// ---------------------------------------------------------------------------
// Busca
// ---------------------------------------------------------------------------

async function embed(text) {
  const inputs = await encoder.tokenizer([text], { padding: true, truncation: true, max_length: 256 });
  const out = await encoder.model(inputs);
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

function chunkSimilarity(c, q) {
  let dot = 0;
  const base = c * DIM;
  for (let d = 0; d < DIM; d++) dot += index.emb[base + d] * q[d];
  return dot * index.scale[c];
}

function semanticScores(q) {
  const scores = new Float64Array(index.n).fill(-Infinity);
  for (let b = 0; b < index.n; b++) {
    for (let c = index.starts[b]; c < index.starts[b + 1]; c++) {
      const s = chunkSimilarity(c, q);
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
    const s = chunkSimilarity(c, q);
    if (s > bestScore) { bestScore = s; best = c; }
  }
  return best - index.starts[book];
}

// Exposta para os testes (scripts que medem o Recall@k da página).
export async function search(query, k = TOP) {
  let english = query;
  if (detectLanguage(query) === "pt") {
    const translate = await translator("pt-en");
    english = await translate(applyGlossary(query));
  }
  const q = await embed(english);
  const bm = ranks(bm25Scores(english));
  const se = ranks(semanticScores(q));
  const k0 = index.meta.rrf_k;
  const fused = new Float64Array(index.n);
  for (let b = 0; b < index.n; b++) fused[b] = 1 / (k0 + bm[b]) + 1 / (k0 + se[b]) + index.bonus[b];
  const order = Array.from({ length: index.n }, (_, i) => i).sort((a, b) => fused[b] - fused[a] || a - b);
  const books = order.slice(0, k);
  return { english, books, scores: fused, excerpts: books.map((b) => bestChunk(b, q)) };
}

async function excerpt(book, chunk) {
  const shard = Math.floor(book / SHARD);
  if (!excerptShards.has(shard)) {
    excerptShards.set(shard, fetch(`data/excerpts/${String(shard).padStart(3, "0")}.json`, { cache: "no-cache" }).then((r) => r.json()));
  }
  return (await excerptShards.get(shard))[book % SHARD][chunk];
}

// ---------------------------------------------------------------------------
// Interface
// ---------------------------------------------------------------------------

const loading = { data: 0, model: 0 };
function setLoading(part, fraction) {
  loading[part] = fraction;
  const pct = Math.round(((loading.data * 50 + loading.model * 23) / 73) * 100);
  ui.meter.value = pct;
  ui.status.textContent = pct < 100 ? `Abrindo o catálogo de 9.761 livros (${pct}%)…` : "";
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

function card(rank, book, chunk) {
  const m = index.meta;
  const titleBr = m.title_br[book];
  const titleAuto = titleBr ? null : m.title_auto?.[book];
  const why = el("details", { class: "why" }, el("summary", {}, "Por que esse livro?"));
  const body = el("div", { class: "why-body" }, el("p", { class: "muted" }, "Carregando o trecho…"));
  why.append(body);
  why.addEventListener("toggle", async () => {
    if (!why.open || body.dataset.ready) return;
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
  const author = m.author[book] ?? "Autor desconhecido";
  return el("li", { class: "card result m-nolift" },
    el("span", { class: "rank", "aria-label": `${rank}º lugar` }, String(rank).padStart(2, "0")),
    el("div", { class: "result__body" },
      el("h3", { class: "title" }, titleBr ?? titleAuto ?? m.title[book]),
      titleBr ? el("p", { class: "original" }, `Título original: ${m.title[book]}`) : null,
      titleAuto ? el("p", { class: "original" }, el("span", { class: "auto-tag" }, "Tradução livre do título"),
        `Título original: ${m.title[book]}`) : null,
      el("p", { class: "meta" }, m.year[book] ? `${author}, ${m.year[book]}` : author),
      m.genres[book].length ? el("ul", { class: "genres", "aria-label": "Gêneros" }, ...m.genres[book].map((g) => el("li", {}, g))) : null,
      why),
  );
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
  try {
    await ready;
    if (detectLanguage(query) === "pt" && !translators["pt-en"]) setStatus("Preparando o tradutor…");
    const t0 = performance.now();
    const { english, books, excerpts } = await search(query);
    setStatus("");
    ui.translated.textContent = english !== query ? `Busquei em inglês por: ${english}` : "";
    ui.results.replaceChildren(...books.map((b, i) => card(i + 1, b, excerpts[i])));
    ui.resultsSection.hidden = false;
    ui.resultsSection.dataset.ms = String(Math.round(performance.now() - t0));
    ui.resultsHeading.focus({ preventScroll: true });
    ui.resultsSection.scrollIntoView({ behavior: matchMedia("(prefers-reduced-motion: reduce)").matches ? "auto" : "smooth", block: "start" });
  } catch (err) {
    console.error(err);
    setStatus(`A busca falhou: ${err.message}. Recarregue a página e tente de novo.`);
  } finally {
    ui.button.disabled = false;
    ui.button.firstChild.nodeValue = "Descobrir o livro";
  }
}

for (const id of ["form", "query", "button", "status", "meter", "results", "resultsSection", "resultsHeading", "translated"]) {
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
  loadEncoder().then((e) => { encoder = e; setLoading("model", 1); }),
]).then(() => {
  setLoading("data", 1);
  env.allowLocalModels = false; // daqui em diante, só modelos do Hugging Face (os tradutores)
  document.body.dataset.ready = "1";
  setStatus("Pronto: 9.761 livros no catálogo.");
}).catch((err) => {
  console.error(err);
  setStatus(`Não consegui abrir o catálogo (${err.message}). Recarregue a página.`);
  throw err;
});

window.livros = { search, detectLanguage, translator, ready, meta: () => index.meta };
