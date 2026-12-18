import argparse
import hashlib
import re
from pathlib import Path

import numpy as np
import pandas as pd
from rank_bm25 import BM25Okapi

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"
EMBEDDINGS_DIR = PROCESSED / "embeddings"
FINETUNED = ROOT / "models" / "minilm-livros"
RERANKER = ROOT / "models" / "reranker-livros"
BGE_MODEL = "BAAI/bge-base-en-v1.5"
BGE_PREFIX = "Represent this sentence for searching relevant passages: "

DEFAULT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
CHUNK_TOKENS = 64
POPULARITY_WEIGHT = 0.002
RERANK_TOP = 30
RERANK_WEIGHT = 4
RERANK_POOL_POPULARITY = 0.004
RERANK_POPULARITY = 0.006
RERANK_CHUNK_TOKENS = 200
RERANK_MAX_CHUNKS = 2

STOPWORDS = set("""
a about after again against all also an and any are as at be because been before being between both but by
can could did do does doing down during each few for from further had has have having he her here hers herself
him himself his how i if in into is it its itself just me more most my no nor not of off on once only or other
our out over own same she should so some such than that the their them then there these they this those through
to too under until up very was we were what when where which while who whom why will with would you your
""".split())


def load_books():
    books = pd.read_parquet(PROCESSED / "books.parquet")
    assert (books["book_id"].to_numpy() == np.arange(len(books))).all()
    popularity = PROCESSED / "popularity.parquet"
    if popularity.exists():
        books = books.merge(pd.read_parquet(popularity), on="book_id", how="left")
    return books


def top_k(scores, k):
    best = np.argpartition(-scores, k)[:k]
    return best[np.argsort(-scores[best])]


class Searcher:
    def search(self, query, k=5):
        scores = self.score([query])[0]
        best = top_k(scores, k)
        return self.books.iloc[best].assign(score=scores[best])


def tokenize(text):
    return [t for t in re.findall(r"\w+", text.lower()) if t not in STOPWORDS]


class BM25Searcher(Searcher):
    name = "BM25"

    def __init__(self, books):
        self.books = books
        self.bm25 = BM25Okapi([tokenize(s) for s in books["summary"]])

    def score(self, queries):
        return np.vstack([self.bm25.get_scores(tokenize(q)) for q in queries])


def split_sentences(text):
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", text) if s.strip()]


def chunk_text(text, tokenizer, max_tokens):
    budget = max_tokens - 2
    chunks, current, size = [], [], 0
    for sentence in split_sentences(text):
        n = len(tokenizer.tokenize(sentence))
        if current and size + n > budget:
            chunks.append(" ".join(current))
            current, size = [], 0
        current.append(sentence)
        size += n
    if current:
        chunks.append(" ".join(current))
    return chunks


def cache_path(model_name, chunks):
    version = model_name
    model_dir = Path(model_name)
    if model_dir.is_dir():
        try:
            version = model_dir.resolve().relative_to(ROOT).as_posix()
        except ValueError:
            version = model_dir.resolve().as_posix()
        version += str(max(f.stat().st_mtime for f in model_dir.rglob("*") if f.is_file()))
    digest = hashlib.sha1((version + "\x00" + "\x00".join(chunks)).encode()).hexdigest()[:12]
    return EMBEDDINGS_DIR / f"{Path(model_name).name}_{digest}.npy"


class EmbeddingSearcher(Searcher):
    def __init__(self, books, model_name=DEFAULT_MODEL, chunk_tokens=CHUNK_TOKENS, batch_size=32,
                 model=None, use_cache=True, query_prefix=""):
        self.query_prefix = query_prefix
        from sentence_transformers import SentenceTransformer

        self.books = books
        self.model_name = model_name
        self.name = f"Embeddings ({Path(model_name).name})"
        self.model = model if model is not None else SentenceTransformer(model_name, device="cpu")
        self.batch_size = batch_size
        self.use_cache = use_cache

        max_tokens = min(chunk_tokens, self.model.max_seq_length)
        chunk_book, texts = [], []
        for book_id, summary in zip(books["book_id"], books["summary"]):
            for chunk in chunk_text(summary, self.model.tokenizer, max_tokens):
                chunk_book.append(book_id)
                texts.append(chunk)
        self.chunk_book = np.array(chunk_book)
        self.chunk_texts = texts
        self.chunk_embeddings = self._encode_chunks(texts)

    @classmethod
    def from_precomputed(cls, books, model, chunk_book, chunk_texts, chunk_embeddings, model_name):
        self = cls.__new__(cls)
        self.books, self.model, self.model_name = books, model, model_name
        self.name = f"Embeddings ({Path(model_name).name})"
        self.batch_size, self.use_cache, self.query_prefix = 32, False, ""
        self.chunk_book = np.asarray(chunk_book)
        self.chunk_texts = list(chunk_texts)
        self.chunk_embeddings = np.asarray(chunk_embeddings, dtype=np.float32)
        return self

    def best_chunks(self, query, book_ids):
        q = self.model.encode([self.query_prefix + query], normalize_embeddings=True, convert_to_numpy=True)[0]
        out = []
        for book_id in book_ids:
            idx = np.flatnonzero(self.chunk_book == book_id)
            out.append(self.chunk_texts[idx[np.argmax(self.chunk_embeddings[idx] @ q)]])
        return out

    def _encode_chunks(self, chunks):
        if not self.use_cache:
            return self.model.encode(chunks, batch_size=self.batch_size, normalize_embeddings=True,
                                     convert_to_numpy=True).astype(np.float32)
        cache = cache_path(self.model_name, chunks)
        if cache.exists():
            print(f"Embeddings carregados do cache: {cache.name}")
            return np.load(cache)
        print(f"Calculando embeddings de {len(chunks)} pedaços ({len(self.books)} livros). Na CPU, leva alguns minutos...")
        embeddings = self.model.encode(chunks, batch_size=self.batch_size, normalize_embeddings=True,
                                       convert_to_numpy=True, show_progress_bar=True).astype(np.float32)
        EMBEDDINGS_DIR.mkdir(parents=True, exist_ok=True)
        np.save(cache, embeddings)
        return embeddings

    def score(self, queries, batch=256):
        query_embeddings = self.model.encode([self.query_prefix + q for q in queries], batch_size=self.batch_size,
                                             normalize_embeddings=True, convert_to_numpy=True)
        scores = np.full((len(queries), len(self.books)), -np.inf, dtype=np.float32)
        for start in range(0, len(queries), batch):
            sims = query_embeddings[start:start + batch] @ self.chunk_embeddings.T
            block = scores[start:start + batch]
            for j in range(block.shape[0]):
                np.maximum.at(block[j], self.chunk_book, sims[j])
        return scores


def to_ranks(scores):
    order = np.argsort(-scores, axis=1)
    ranks = np.empty_like(order)
    np.put_along_axis(ranks, order, np.arange(1, scores.shape[1] + 1), axis=1)
    return ranks


class HybridSearcher(Searcher):
    def __init__(self, books, model_name=DEFAULT_MODEL, rrf_k=60, bm25=None, embeddings=None, extra=()):
        self.books = books
        self.rrf_k = rrf_k
        self.bm25 = bm25 if bm25 is not None else BM25Searcher(books)
        self.embeddings = embeddings if embeddings is not None else EmbeddingSearcher(books, model_name)
        self.extra = list(extra)
        names = [Path(e.model_name).name for e in [self.embeddings, *self.extra]]
        self.name = f"Híbrido (BM25 + {' + '.join(names)})"

    def score(self, queries, batch=256):
        queries = list(queries)
        scores = np.empty((len(queries), len(self.books)), dtype=np.float32)
        for start in range(0, len(queries), batch):
            block = queries[start:start + batch]
            fused = 1 / (self.rrf_k + to_ranks(self.bm25.score(block)))
            for searcher in [self.embeddings, *self.extra]:
                fused += 1 / (self.rrf_k + to_ranks(searcher.score(block)))
            scores[start:start + batch] = fused
        return scores


class PopularityBoost(Searcher):
    def __init__(self, searcher, weight=POPULARITY_WEIGHT):
        self.searcher = searcher
        self.books = searcher.books
        self.weight = weight
        sitelinks = self.books["sitelinks"].fillna(1).clip(lower=1).to_numpy()
        self.bonus = (weight * np.log(sitelinks)).astype(np.float32)
        self.name = f"{searcher.name} + popularidade"

    def score(self, queries):
        return self.searcher.score(queries) + self.bonus


def log_sitelinks(books):
    return np.log(books["sitelinks"].fillna(1).clip(lower=1).to_numpy()).astype(np.float32)


class Reranker(Searcher):
    def __init__(self, searcher, model_name=str(RERANKER), top=RERANK_TOP, weight=RERANK_WEIGHT):
        from sentence_transformers import CrossEncoder

        self.searcher = searcher
        self.books = searcher.books
        self.top, self.weight = top, weight
        self.model = CrossEncoder(model_name, device="cpu", max_length=256)
        self.log_sitelinks = log_sitelinks(self.books)
        self.chunks = {}
        self.name = f"{searcher.name} + reranker + popularidade"

    def book_chunks(self, book_id):
        if book_id not in self.chunks:
            summary = self.books.at[book_id, "summary"]
            self.chunks[book_id] = chunk_text(summary, self.model.tokenizer, RERANK_CHUNK_TOKENS)[:RERANK_MAX_CHUNKS]
        return self.chunks[book_id]

    def score(self, queries):
        queries = list(queries)
        fused = self.searcher.score(queries)
        out = fused.astype(np.float64) + RERANK_POPULARITY * self.log_sitelinks
        for i, query in enumerate(queries):
            candidates = top_k(fused[i] + RERANK_POOL_POPULARITY * self.log_sitelinks, self.top)
            pairs, owner = [], []
            for b in candidates:
                pairs += [(query, c) for c in self.book_chunks(b)]
                owner += [b] * len(self.book_chunks(b))
            best = dict.fromkeys(candidates, -np.inf)
            for b, v in zip(owner, self.model.predict(pairs, batch_size=64, show_progress_bar=False)):
                best[b] = max(best[b], v)
            order = sorted(candidates, key=lambda b: -best[b])
            for rank, b in enumerate(order, start=1):
                out[i, b] += 10 + self.weight / (60 + rank)
        return out


def final_searcher(books, bm25=None, embeddings=None):
    bge = EmbeddingSearcher(books, BGE_MODEL, query_prefix=BGE_PREFIX)
    hybrid = HybridSearcher(books, bm25=bm25, embeddings=embeddings or EmbeddingSearcher(books, str(FINETUNED)),
                            extra=[bge])
    return Reranker(hybrid)


def main():
    parser = argparse.ArgumentParser(description="Busca livros por uma descrição vaga.")
    parser.add_argument("query", help="descrição do livro, em inglês ou português")
    parser.add_argument("--method", choices=["final", "hybrid", "embeddings", "bm25"], default="final")
    parser.add_argument("--model", default=None,
                        help="modelo de embeddings (padrão: models/minilm-livros se existir, senão o original)")
    parser.add_argument("-k", type=int, default=5, help="quantos livros mostrar")
    parser.add_argument("--no-translate", action="store_true", help="não traduzir consultas em português")
    args = parser.parse_args()

    model = args.model or (str(FINETUNED) if FINETUNED.is_dir() else DEFAULT_MODEL)
    books = load_books()
    if args.method == "bm25":
        searcher = BM25Searcher(books)
    elif args.method == "final" and RERANKER.is_dir() and not args.model:
        searcher = final_searcher(books)
    elif args.method == "embeddings":
        searcher = EmbeddingSearcher(books, model)
    else:
        searcher = HybridSearcher(books, model)
        if "sitelinks" in books.columns:
            searcher = PopularityBoost(searcher)

    query = args.query
    if not args.no_translate:
        from translate import TranslatingSearcher

        query = TranslatingSearcher(searcher).prepare([args.query])[0]
        if query != args.query:
            print(f"\nConsulta traduzida: {query}")
    results = searcher.search(query, args.k)
    print(f"\n{searcher.name} — \"{args.query}\"\n")
    for rank, row in enumerate(results.itertuples(), start=1):
        print(f"{rank}. {row.title} — {row.author or 'autor desconhecido'} ({row.year})  [nota {row.score:.3f}]")


if __name__ == "__main__":
    main()
