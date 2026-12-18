import argparse
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from search import (BGE_MODEL, BGE_PREFIX, FINETUNED, PROCESSED, RERANK_CHUNK_TOKENS, RERANK_MAX_CHUNKS,
                    RERANK_POOL_POPULARITY, RERANK_POPULARITY, RERANK_TOP, RERANK_WEIGHT, RERANKER, BM25Searcher,
                    EmbeddingSearcher, chunk_text, load_books, log_sitelinks, tokenize)

ROOT = Path(__file__).resolve().parents[1]
DEMO = ROOT / "demo"
DATA = DEMO / "data"
MODELS = DEMO / "models"
EXPORTS = [(str(FINETUNED), "minilm-livros", "feature-extraction"),
           (BGE_MODEL, "bge-base", "feature-extraction"),
           (str(RERANKER), "reranker-livros", "text-classification")]
SPACE_NAME = "qual-e-aquele-livro"
SHARD = 100
RERANK_SHARD = 20
RRF_K = 60
UPLOAD_IGNORE = [".*", "*/.*", "_onnx_tmp/*", "*.py", "__pycache__/*"]


def export_models():
    import onnx
    from onnxruntime.quantization import QuantType, quantize_dynamic
    from onnxruntime.transformers.float16 import convert_float_to_float16
    from optimum.exporters.onnx import main_export

    for source, name, task in EXPORTS:
        out = MODELS / name
        tmp = DEMO / "_onnx_tmp"
        shutil.rmtree(tmp, ignore_errors=True)
        main_export(source, output=tmp, task=task)
        shutil.rmtree(out, ignore_errors=True)
        (out / "onnx").mkdir(parents=True)
        quantize_dynamic(tmp / "model.onnx", out / "onnx" / "model_quantized.onnx",
                         per_channel=True, weight_type=QuantType.QUInt8)
        if task == "text-classification":
            fp16 = convert_float_to_float16(onnx.load(tmp / "model.onnx"), keep_io_types=True)
            onnx.save(fp16, out / "onnx" / "model_fp16.onnx")
        for f in ("config.json", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "vocab.txt"):
            shutil.copy2(tmp / f, out / f)
        shutil.rmtree(tmp)


TRANSLATORS = {"pt-en": "Helsinki-NLP/opus-mt-ROMANCE-en", "en-pt": "Helsinki-NLP/opus-mt-en-ROMANCE"}


def export_tokenizers():
    from transformers import MarianTokenizer

    for key, name in TRANSLATORS.items():
        tok = MarianTokenizer.from_pretrained(name)
        sp = tok.spm_source
        pieces = [i for i in range(sp.GetPieceSize()) if not (sp.IsUnknown(i) or sp.IsControl(i) or sp.IsUnused(i))]
        out = {
            "pieces": [sp.IdToPiece(i) for i in pieces],
            "scores": [round(sp.GetScore(i), 5) for i in pieces],
            "ids": [tok.encoder.get(sp.IdToPiece(i), tok.unk_token_id) for i in pieces],
            "min_score": min(sp.GetScore(i) for i in pieces),
            "unk_id": tok.unk_token_id,
            "eos_id": tok.eos_token_id,
            "lang_ids": {t: tok.encoder[t] for t in tok.encoder if t.startswith(">>") and t.endswith("<<")},
        }
        (DATA / f"spm_{key}.json").write_text(json.dumps(out, ensure_ascii=False, separators=(",", ":")),
                                              encoding="utf-8")


def export_data():
    shutil.rmtree(DATA, ignore_errors=True)
    (DATA / "excerpts").mkdir(parents=True)

    books = load_books()
    titles_br = PROCESSED / "titles_br.parquet"
    books = books.merge(pd.read_parquet(titles_br)[["book_id", "title_br"]], on="book_id", how="left")
    auto = {}
    titles_auto = PROCESSED / "titles_auto.parquet"
    if titles_auto.exists():
        t = pd.read_parquet(titles_auto)
        auto = dict(zip(t.loc[t["ok"], "title"], t.loc[t["ok"], "title_auto"]))
    lang = books["lang"] if "lang" in books.columns else pd.Series("en", index=books.index)
    title_auto = [auto.get(title) if pd.isna(br) and lg != "pt" else None
                  for title, br, lg in zip(books["title"], books["title_br"], lang)]

    def clean(value):
        return None if value is None or (isinstance(value, float) and np.isnan(value)) else value

    meta = {
        "title": books["title"].tolist(),
        "title_br": [clean(t) for t in books["title_br"]],
        "title_auto": title_auto,
        "author": [clean(a) or None for a in books["author"]],
        "year": [int(y) if pd.notna(y) else None for y in books["year"]],
        "genres": [list(g) if g is not None else [] for g in books["genres"]],
        "url": books["url"].tolist(),
        "log_sitelinks": [round(float(x), 6) for x in log_sitelinks(books)],
        "rrf_k": RRF_K,
        "bge_prefix": BGE_PREFIX,
        "rerank": {"top": RERANK_TOP, "weight": RERANK_WEIGHT, "pool_popularity": RERANK_POOL_POPULARITY,
                   "popularity": RERANK_POPULARITY, "shard": RERANK_SHARD},
    }
    (DATA / "books.json").write_text(json.dumps(meta, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")

    emb = EmbeddingSearcher(books, str(FINETUNED))
    assert (np.diff(emb.chunk_book) >= 0).all(), "os pedaços precisam estar em ordem de livro"
    starts = np.searchsorted(emb.chunk_book, np.arange(len(books) + 1)).astype(np.uint32)
    starts.tofile(DATA / "chunks.bin")
    bge = EmbeddingSearcher(books, BGE_MODEL)
    assert bge.chunk_texts == emb.chunk_texts, "os dois modelos precisam dos mesmos pedaços"
    for suffix, e in (("", emb), ("_bge", bge)):
        scale = np.abs(e.chunk_embeddings).max(axis=1) / 127
        q8 = np.round(e.chunk_embeddings / scale[:, None]).astype(np.int8)
        q8.tofile(DATA / f"emb{suffix}_i8.bin")
        scale.astype(np.float32).tofile(DATA / f"emb{suffix}_scale.bin")

    from transformers import AutoTokenizer

    (DATA / "rerank").mkdir()
    rerank_tok = AutoTokenizer.from_pretrained(RERANKER)
    rerank_chunks = [chunk_text(summary, rerank_tok, RERANK_CHUNK_TOKENS)[:RERANK_MAX_CHUNKS]
                     for summary in books["summary"]]
    for s in range(0, len(books), RERANK_SHARD):
        (DATA / "rerank" / f"{s // RERANK_SHARD:03d}.json").write_text(
            json.dumps(rerank_chunks[s:s + RERANK_SHARD], ensure_ascii=False, separators=(",", ":")),
            encoding="utf-8")

    for s in range(0, len(books), SHARD):
        shard = [emb.chunk_texts[starts[b]:starts[b + 1]] for b in range(s, min(s + SHARD, len(books)))]
        (DATA / "excerpts" / f"{s // SHARD:03d}.json").write_text(
            json.dumps(shard, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")

    bm25 = BM25Searcher(books).bm25
    postings = {}
    for doc, (freqs, length) in enumerate(zip(bm25.doc_freqs, bm25.doc_len)):
        norm = bm25.k1 * (1 - bm25.b + bm25.b * length / bm25.avgdl)
        for term, tf in freqs.items():
            postings.setdefault(term, []).append((doc, bm25.idf[term] * tf * (bm25.k1 + 1) / (tf + norm)))
    vocab = sorted(postings)
    offsets, docs, weights = [0], [], []
    for term in vocab:
        for doc, w in postings[term]:
            docs.append(doc)
            weights.append(w)
        offsets.append(len(docs))
    (DATA / "bm25_vocab.json").write_text(json.dumps(vocab, ensure_ascii=False, separators=(",", ":")),
                                          encoding="utf-8")
    np.array(offsets, dtype=np.uint32).tofile(DATA / "bm25_offsets.bin")
    np.array(docs, dtype=np.uint16).tofile(DATA / "bm25_docs.bin")
    np.array(weights, dtype=np.float32).tofile(DATA / "bm25_weights.bin")

    export_tokenizers()

    files = sorted(f for f in DATA.iterdir() if f.is_file())
    digest = hashlib.sha1(b"".join(hashlib.sha1(f.read_bytes()).digest() for f in files)).hexdigest()[:10]
    (DATA / "manifest.json").write_text(json.dumps(
        {"version": digest, "files": {f.name: f.stat().st_size for f in files},
         "models": {name: (MODELS / name / "onnx" / "model_quantized.onnx").stat().st_size for _, name, _ in EXPORTS},
         "reranker_fp16": (MODELS / "reranker-livros" / "onnx" / "model_fp16.onnx").stat().st_size}),
        encoding="utf-8")

    print(f"{len(books)} livros, {int(starts[-1])} pedaços, {len(vocab)} palavras no BM25, "
          f"{len(docs)} entradas.")
    print("Arquivos (MB): " + ", ".join(f"{f.name} {f.stat().st_size / 1e6:.1f}" for f in files))


class StaticIndex:
    def __init__(self):
        import onnxruntime as ort
        from transformers import AutoTokenizer

        meta = json.loads((DATA / "books.json").read_text(encoding="utf-8"))
        self.meta = meta
        self.n = len(meta["title"])
        self.log_sitelinks = np.array(meta["log_sitelinks"], dtype=np.float64)
        starts = np.fromfile(DATA / "chunks.bin", dtype=np.uint32)
        self.chunk_book = np.repeat(np.arange(self.n), np.diff(starts))
        self.emb = {}
        for suffix, dim in (("", 384), ("_bge", 768)):
            e = np.fromfile(DATA / f"emb{suffix}_i8.bin", dtype=np.int8).reshape(-1, dim).astype(np.float32)
            self.emb[suffix] = e * np.fromfile(DATA / f"emb{suffix}_scale.bin", dtype=np.float32)[:, None]
        vocab = json.loads((DATA / "bm25_vocab.json").read_text(encoding="utf-8"))
        self.term_id = {t: i for i, t in enumerate(vocab)}
        self.offsets = np.fromfile(DATA / "bm25_offsets.bin", dtype=np.uint32)
        self.docs = np.fromfile(DATA / "bm25_docs.bin", dtype=np.uint16)
        self.weights = np.fromfile(DATA / "bm25_weights.bin", dtype=np.float32)
        self.models = {name: (AutoTokenizer.from_pretrained(MODELS / name),
                              ort.InferenceSession(str(MODELS / name / "onnx" / "model_quantized.onnx")))
                       for _, name, _ in EXPORTS}
        self.shards = {}

    def run(self, name, *texts):
        tokenizer, session = self.models[name]
        enc = tokenizer(*texts, padding=True, truncation=True, max_length=256, return_tensors="np")
        out = session.run(None, {i.name: enc[i.name] for i in session.get_inputs()})
        names = [o.name for o in session.get_outputs()]
        return out[names.index("sentence_embedding" if "sentence_embedding" in names else "logits")]

    def embed(self, name, texts):
        q = self.run(name, texts)
        return q / np.linalg.norm(q, axis=1, keepdims=True)

    def bm25(self, query):
        scores = np.zeros(self.n)
        for token in tokenize(query):
            t = self.term_id.get(token)
            if t is not None:
                sl = slice(self.offsets[t], self.offsets[t + 1])
                np.add.at(scores, self.docs[sl], self.weights[sl])
        return scores

    def semantic(self, suffix, q):
        scores = np.full(self.n, -np.inf)
        np.maximum.at(scores, self.chunk_book, self.emb[suffix] @ q)
        return scores

    @staticmethod
    def ranks(scores):
        order = np.argsort(-scores, kind="stable")
        r = np.empty(len(scores))
        r[order] = np.arange(1, len(scores) + 1)
        return r

    def rerank_chunks(self, book):
        shard = book // RERANK_SHARD
        if shard not in self.shards:
            self.shards[shard] = json.loads((DATA / "rerank" / f"{shard:03d}.json").read_text(encoding="utf-8"))
        return self.shards[shard][book % RERANK_SHARD]

    def score(self, query, q_minilm, q_bge):
        fused = sum(1 / (RRF_K + self.ranks(s)) for s in
                    (self.bm25(query), self.semantic("", q_minilm), self.semantic("_bge", q_bge)))
        pool = fused + RERANK_POOL_POPULARITY * self.log_sitelinks
        candidates = np.argsort(-pool, kind="stable")[:RERANK_TOP]
        pairs = [(b, c) for b in candidates for c in self.rerank_chunks(b)]
        logits = self.run("reranker-livros", [query] * len(pairs), [c for _, c in pairs])[:, 0]
        best = dict.fromkeys(candidates.tolist(), -np.inf)
        for (b, _), v in zip(pairs, logits):
            best[b] = max(best[b], v)
        final = fused + RERANK_POPULARITY * self.log_sitelinks
        for rank, b in enumerate(sorted(best, key=lambda b: -best[b]), start=1):
            final[b] += 10 + RERANK_WEIGHT / (RRF_K + rank)
        return final


def check():
    from evaluate import metrics
    from translate import Translator, apply_glossary, detect_language, fix_translation

    index = StaticIndex()
    queries = pd.read_parquet(PROCESSED / "queries.parquet")
    manual = queries[queries["kind"] == "manual"].reset_index(drop=True)
    texts = manual["query"].tolist()
    pt = [i for i, q in enumerate(texts) if detect_language(q) == "pt"]
    for i, t in zip(pt, Translator().translate([apply_glossary(texts[i]) for i in pt])):
        texts[i] = fix_translation(texts[i], t)
    q_minilm = index.embed("minilm-livros", texts)
    q_bge = index.embed("bge-base", [BGE_PREFIX + t for t in texts])
    ranks = []
    for text, a, b, target in zip(texts, q_minilm, q_bge, manual["book_id"]):
        scores = index.score(text, a, b)
        ranks.append(1 + (scores > scores[target]).sum())
    ranks = np.array(ranks)
    for lang in ("en", "pt"):
        m = metrics(ranks[(manual["lang"] == lang).to_numpy()])
        print(f"Demo estática (numpy) · manual {lang.upper()}: R@1 {m['Recall@1']:.1%}  "
              f"R@5 {m['Recall@5']:.1%}  R@10 {m['Recall@10']:.1%}  MRR {m['MRR']:.3f}")


def upload():
    from huggingface_hub import HfApi

    api = HfApi()
    repo_id = f"{api.whoami()['name']}/{SPACE_NAME}"
    api.create_repo(repo_id, repo_type="space", space_sdk="static", exist_ok=True)
    api.upload_folder(folder_path=DEMO, repo_id=repo_id, repo_type="space",
                      ignore_patterns=UPLOAD_IGNORE, commit_message="Atualiza a demo")
    print(f"Enviado! https://huggingface.co/spaces/{repo_id}")


def main():
    parser = argparse.ArgumentParser(description="Prepara (e envia) a demo estática.")
    parser.add_argument("--check", action="store_true", help="avalia as consultas manuais com os arquivos gerados")
    parser.add_argument("--upload", action="store_true", help="envia a pasta demo/ para o Hugging Face")
    parser.add_argument("--skip-model", action="store_true", help="não reexporta os modelos ONNX")
    args = parser.parse_args()
    if not args.skip_model:
        export_models()
    export_data()
    if args.check:
        check()
    if args.upload:
        upload()


if __name__ == "__main__":
    main()
