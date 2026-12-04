"""
Prepara a demo estática (roda inteira no navegador) e, opcionalmente, envia ao Hugging Face.

O Hugging Face passou a cobrar pelos Spaces em Gradio, mas os Spaces estáticos
(HTML + JavaScript) continuam gratuitos. Nesta versão não há servidor: o navegador
baixa a base e o modelo e faz a busca inteira (BM25 + MiniLM ajustado + RRF +
popularidade + tradução) com transformers.js.

O que este script gera em demo/ (fora do Git, vai só para o Hugging Face):
    demo/models/minilm-livros/   o MiniLM ajustado em ONNX, quantizado (uint8 por canal, ~23 MB)
    demo/data/books.json         título, título brasileiro (ou tradução livre), autor, ano, gêneros, link e bônus de popularidade
    demo/data/chunks.bin         início de cada livro na lista de pedaços (Uint32)
    demo/data/emb_i8.bin         embeddings dos pedaços em int8 (uma escala por pedaço em emb_scale.bin)
    demo/data/bm25_*.{json,bin}  índice BM25 pré-calculado: vocabulário e, por palavra, os livros e o peso BM25
    demo/data/excerpts/NNN.json  textos dos pedaços, 100 livros por arquivo (baixados só quando necessários)

Uso (na raiz do projeto, com a .venv ativa):
    python src/export_demo.py            # gera demo/data/ e demo/models/
    python src/export_demo.py --check    # + refaz em numpy a conta do navegador e avalia as consultas manuais
    python -m http.server 8000 -d demo   # testa localmente em http://localhost:8000
    python src/export_demo.py --upload   # + envia para huggingface.co/spaces/<seu usuário>/qual-e-aquele-livro
"""

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from search import FINETUNED, PROCESSED, BM25Searcher, EmbeddingSearcher, POPULARITY_WEIGHT, load_books, tokenize

ROOT = Path(__file__).resolve().parents[1]
DEMO = ROOT / "demo"
DATA = DEMO / "data"
MODEL_OUT = DEMO / "models" / "minilm-livros"
SPACE_NAME = "qual-e-aquele-livro"
SHARD = 100  # livros por arquivo de trechos
RRF_K = 60


# ---------------------------------------------------------------------------
# Modelo: ONNX quantizado
# ---------------------------------------------------------------------------

def export_model():
    """MiniLM ajustado -> ONNX (fp32) -> quantizado (uint8 por canal), no formato do transformers.js."""
    from onnxruntime.quantization import QuantType, quantize_dynamic
    from optimum.exporters.onnx import main_export

    tmp = DEMO / "_onnx_tmp"
    shutil.rmtree(tmp, ignore_errors=True)
    main_export(str(FINETUNED), output=tmp, task="feature-extraction")
    shutil.rmtree(MODEL_OUT, ignore_errors=True)
    (MODEL_OUT / "onnx").mkdir(parents=True)
    # Quantização por canal: cosseno médio de 0,993 com o modelo original (a simples dava 0,96)
    quantize_dynamic(tmp / "model.onnx", MODEL_OUT / "onnx" / "model_quantized.onnx",
                     per_channel=True, weight_type=QuantType.QUInt8)
    for name in ("config.json", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "vocab.txt"):
        shutil.copy2(tmp / name, MODEL_OUT / name)
    shutil.rmtree(tmp)


# Tradutores (rodam no navegador a partir das versões ONNX do Xenova). O tokenizador do MarianMT
# no transformers.js é aproximado: corta algumas palavras de outro jeito ("oxford" virava "bloford"
# na tradução). Por isso a demo usa o próprio vocabulário SentencePiece do modelo, exportado aqui,
# com o mesmo algoritmo (Unigram/Viterbi) em demo/sentencepiece.js.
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


# ---------------------------------------------------------------------------
# Dados
# ---------------------------------------------------------------------------

def export_data():
    shutil.rmtree(DATA, ignore_errors=True)
    (DATA / "excerpts").mkdir(parents=True)

    books = load_books()
    titles_br = PROCESSED / "titles_br.parquet"  # gerado por src/titles_br.py
    books = books.merge(pd.read_parquet(titles_br)[["book_id", "title_br"]], on="book_id", how="left")
    # Tradução livre do título (src/titles_auto.py), só para quem não tem título brasileiro
    # e só as aprovadas no filtro de ida e volta
    auto = {}
    titles_auto = PROCESSED / "titles_auto.parquet"
    if titles_auto.exists():
        t = pd.read_parquet(titles_auto)
        auto = dict(zip(t.loc[t["ok"], "title"], t.loc[t["ok"], "title_auto"]))
    lang = books["lang"] if "lang" in books.columns else pd.Series("en", index=books.index)
    title_auto = [auto.get(title) if pd.isna(br) and lg != "pt" else None
                  for title, br, lg in zip(books["title"], books["title_br"], lang)]
    sitelinks = books["sitelinks"].fillna(1).clip(lower=1).to_numpy()
    bonus = POPULARITY_WEIGHT * np.log(sitelinks)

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
        "bonus": [round(float(b), 7) for b in bonus],
        "rrf_k": RRF_K,
    }
    (DATA / "books.json").write_text(json.dumps(meta, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")

    # Embeddings dos pedaços (do cache) -> int8 com uma escala por pedaço
    emb = EmbeddingSearcher(books, str(FINETUNED))
    assert (np.diff(emb.chunk_book) >= 0).all(), "os pedaços precisam estar em ordem de livro"
    starts = np.searchsorted(emb.chunk_book, np.arange(len(books) + 1)).astype(np.uint32)
    scale = np.abs(emb.chunk_embeddings).max(axis=1) / 127
    q8 = np.round(emb.chunk_embeddings / scale[:, None]).astype(np.int8)
    starts.tofile(DATA / "chunks.bin")
    q8.tofile(DATA / "emb_i8.bin")
    scale.astype(np.float32).tofile(DATA / "emb_scale.bin")

    for s in range(0, len(books), SHARD):
        shard = [emb.chunk_texts[starts[b]:starts[b + 1]] for b in range(s, min(s + SHARD, len(books)))]
        (DATA / "excerpts" / f"{s // SHARD:03d}.json").write_text(
            json.dumps(shard, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")

    # BM25: o peso de cada (palavra, livro) já calculado, igual ao rank_bm25.BM25Okapi.get_scores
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
    (DATA / "bm25_vocab.json").write_text(json.dumps(vocab, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    np.array(offsets, dtype=np.uint32).tofile(DATA / "bm25_offsets.bin")
    np.array(docs, dtype=np.uint16).tofile(DATA / "bm25_docs.bin")
    np.array(weights, dtype=np.float32).tofile(DATA / "bm25_weights.bin")

    export_tokenizers()

    # Manifesto: tamanho de cada arquivo (barra de progresso) e versão (cache do navegador)
    files = sorted(f for f in DATA.iterdir() if f.is_file())
    digest = hashlib.sha1(b"".join(hashlib.sha1(f.read_bytes()).digest() for f in files)).hexdigest()[:10]
    (DATA / "manifest.json").write_text(json.dumps(
        {"version": digest, "files": {f.name: f.stat().st_size for f in files}}), encoding="utf-8")

    print(f"{len(books)} livros, {len(q8)} pedaços, {len(vocab)} palavras no BM25, {len(docs)} entradas.")
    print("Arquivos (MB): " + ", ".join(f"{f.name} {f.stat().st_size / 1e6:.1f}" for f in files))


# ---------------------------------------------------------------------------
# Conferência: a mesma conta do navegador, em numpy
# ---------------------------------------------------------------------------

class StaticIndex:
    """Lê os arquivos de demo/data/ e busca exatamente como o app.js."""

    def __init__(self):
        meta = json.loads((DATA / "books.json").read_text(encoding="utf-8"))
        self.n = len(meta["title"])
        self.bonus = np.array(meta["bonus"], dtype=np.float64)
        starts = np.fromfile(DATA / "chunks.bin", dtype=np.uint32)
        self.chunk_book = np.repeat(np.arange(self.n), np.diff(starts))
        self.emb = np.fromfile(DATA / "emb_i8.bin", dtype=np.int8).reshape(-1, 384).astype(np.float32)
        self.emb *= np.fromfile(DATA / "emb_scale.bin", dtype=np.float32)[:, None]
        vocab = json.loads((DATA / "bm25_vocab.json").read_text(encoding="utf-8"))
        self.term_id = {t: i for i, t in enumerate(vocab)}
        self.offsets = np.fromfile(DATA / "bm25_offsets.bin", dtype=np.uint32)
        self.docs = np.fromfile(DATA / "bm25_docs.bin", dtype=np.uint16)
        self.weights = np.fromfile(DATA / "bm25_weights.bin", dtype=np.float32)

    def bm25(self, query):
        scores = np.zeros(self.n)
        for token in tokenize(query):
            t = self.term_id.get(token)
            if t is not None:
                sl = slice(self.offsets[t], self.offsets[t + 1])
                np.add.at(scores, self.docs[sl], self.weights[sl])
        return scores

    def semantic(self, q):
        scores = np.full(self.n, -np.inf)
        np.maximum.at(scores, self.chunk_book, self.emb @ q)
        return scores

    @staticmethod
    def ranks(scores):
        """Posição de cada livro; empates desempatados pelo índice (como o sort estável do JavaScript)."""
        order = np.argsort(-scores, kind="stable")
        r = np.empty(len(scores))
        r[order] = np.arange(1, len(scores) + 1)
        return r

    def score(self, query, q_emb):
        fused = 1 / (RRF_K + self.ranks(self.bm25(query))) + 1 / (RRF_K + self.ranks(self.semantic(q_emb)))
        return fused + self.bonus


def check():
    import onnxruntime as ort
    from transformers import AutoTokenizer

    from evaluate import metrics
    from translate import Translator, apply_glossary, detect_language

    index = StaticIndex()
    tokenizer = AutoTokenizer.from_pretrained(MODEL_OUT)
    session = ort.InferenceSession(str(MODEL_OUT / "onnx" / "model_quantized.onnx"))
    queries = pd.read_parquet(PROCESSED / "queries.parquet")
    manual = queries[queries["kind"] == "manual"].reset_index(drop=True)
    texts = manual["query"].tolist()
    pt = [i for i, q in enumerate(texts) if detect_language(q) == "pt"]
    for i, t in zip(pt, Translator().translate([apply_glossary(texts[i]) for i in pt])):
        texts[i] = t
    enc = tokenizer(texts, padding=True, truncation=True, max_length=256, return_tensors="np")
    q = session.run(["sentence_embedding"], {i.name: enc[i.name] for i in session.get_inputs()})[0]
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    ranks = []
    for text, emb_q, target in zip(texts, q, manual["book_id"]):
        scores = index.score(text, emb_q)
        ranks.append(1 + (scores > scores[target]).sum())
    ranks = np.array(ranks)
    for lang in ("en", "pt"):
        m = metrics(ranks[(manual["lang"] == lang).to_numpy()])
        print(f"Demo estática (numpy) · manual {lang.upper()}: R@1 {m['Recall@1']:.1%}  "
              f"R@5 {m['Recall@5']:.1%}  R@10 {m['Recall@10']:.1%}  MRR {m['MRR']:.3f}")


# ---------------------------------------------------------------------------

def upload():
    from huggingface_hub import HfApi

    api = HfApi()
    repo_id = f"{api.whoami()['name']}/{SPACE_NAME}"
    api.create_repo(repo_id, repo_type="space", space_sdk="static", exist_ok=True)
    api.upload_folder(folder_path=DEMO, repo_id=repo_id, repo_type="space",
                      ignore_patterns=["_onnx_tmp/*", "*.py", "__pycache__/*"], commit_message="Atualiza a demo")
    print(f"Enviado! https://huggingface.co/spaces/{repo_id}")


def main():
    parser = argparse.ArgumentParser(description="Prepara (e envia) a demo estática.")
    parser.add_argument("--check", action="store_true", help="avalia as consultas manuais com os arquivos gerados")
    parser.add_argument("--upload", action="store_true", help="envia a pasta demo/ para o Hugging Face")
    parser.add_argument("--skip-model", action="store_true", help="não reexporta o modelo ONNX")
    args = parser.parse_args()
    if not args.skip_model:
        export_model()
    export_data()
    if args.check:
        check()
    if args.upload:
        upload()


if __name__ == "__main__":
    main()
