"""
Acrescenta à base livros que a coleta principal não trouxe:
  - livros populares sem resumo de enredo na Wikipédia, com resumos escritos para este
    projeto (data/manual/resumos_*.jsonl, source "resumo_proprio");
  - clássicos (brasileiros e mundiais lidos no Brasil) de antes de 2000, com o enredo da
    Wikipédia baixado por src/collect_classics.py (data/raw/classicos_wikipedia.jsonl,
    source "wikipedia_classico").

Por que existe: a base vem da Wikipédia em inglês, que não tem página para muitos
romances do BookTok (The Deal, Icebreaker, Ugly Love, Haunting Adeline...). O modelo
não acha um livro que não conhece, então esses livros entram aqui.

O que faz (pode rodar quantas vezes quiser; refaz tudo a cada vez):
  - tira da base os livros que este script acrescentou antes (as duas sources acima);
  - pula os que já estão na base (mesmo título e sobrenome do autor);
  - acrescenta os novos no fim de books.parquet (os book_id antigos não mudam);
  - splits.parquet: os novos ficam no split "extra" (fora do treino, da validação e do teste);
  - popularity.parquet: os clássicos da Wikipédia recebem o número real de Wikipédias
    (Wikidata), limitado a CLASSIC_CAP; os resumos próprios recebem o valor típico
    (mediana) dos livros da lista do BookTok que já estão na base;
  - coluna lang: "pt" para livros brasileiros (título já em português), "en" para o resto;
  - titles_br.parquet: título brasileiro, quando conferido (senão fica o original);
  - cache de embeddings: reaproveita os pedaços já calculados e calcula só os novos.

Rodar depois do notebook 01_eda.ipynb (que gera books.parquet) e de src/popularity.py
e src/titles_br.py:
    python src/add_manual_books.py
"""

import glob
import hashlib
import json
import re
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd

from search import DEFAULT_MODEL, EMBEDDINGS_DIR, FINETUNED, PROCESSED, ROOT, CHUNK_TOKENS, chunk_text

SOURCE = "resumo_proprio"
CLASSIC_SOURCE = "wikipedia_classico"
SOURCES = (SOURCE, CLASSIC_SOURCE)
MANUAL = sorted(glob.glob(str(ROOT / "data" / "manual" / "resumos_*.jsonl")))
CLASSICS = ROOT / "data" / "raw" / "classicos_wikipedia.jsonl"
CLASSIC_SITELINKS = ROOT / "data" / "raw" / "classicos_sitelinks.json"
# Clássicos têm página em dezenas de idiomas por serem antigos e muito traduzidos (Lolita: 77),
# não por serem o que o leitor tem em mente hoje. Sem limite, passavam na frente de romances
# atuais em consultas sem relação com eles. Limite escolhido olhando as consultas manuais de
# teste (não há consultas vagas de validação), então essas métricas ficam um pouco otimistas.
CLASSIC_CAP = 15
BOOKTOK_LIST = ROOT / "lists" / "booktok_titles.txt"


def norm(text):
    text = unicodedata.normalize("NFKD", str(text)).encode("ascii", "ignore").decode().lower()
    return re.sub(r"[^a-z0-9]+", " ", text).strip()


def same_book(title, author, other_title, other_author):
    return norm(title) == norm(other_title) and norm(author).split()[-1] in norm(other_author)


def read_jsonl(paths, source):
    rows = [json.loads(line) for path in paths for line in open(path, encoding="utf-8") if line.strip()]
    for r in rows:
        assert r["summary"] and r["title"] and r["author"], r
        r.setdefault("lang", "en")
        r.setdefault("url", "")
        r["source"] = source
    return rows


def read_new_rows():
    return read_jsonl(MANUAL, SOURCE) + read_jsonl([CLASSICS] if CLASSICS.exists() else [], CLASSIC_SOURCE)


def classic_sitelinks(urls):
    """Nº de Wikipédias de cada clássico (Wikidata), com cache em data/raw/."""
    from popularity import fetch_sitelinks
    from titles_br import article_url

    cache = json.loads(CLASSIC_SITELINKS.read_text(encoding="utf-8")) if CLASSIC_SITELINKS.exists() else {}
    missing = [u for u in urls if u not in cache]
    if missing:
        wd = {article_url(u): u for u in missing}
        found = fetch_sitelinks(list(wd))
        for u in missing:
            cache[u] = 1
        for w, n in zip(found["wd_url"], found["sitelinks"]):
            cache[wd[w]] = int(n)
        CLASSIC_SITELINKS.write_text(json.dumps(cache, ensure_ascii=False, indent=0), encoding="utf-8")
    return [cache[u] for u in urls]


def booktok_sitelinks(books):
    """Mediana de Wikipédias dos livros da lista do BookTok que já estão na base."""
    wanted = []
    for line in BOOKTOK_LIST.read_text(encoding="utf-8").splitlines():
        if line.strip() and not line.startswith("#"):
            title, _, author = (p.strip() for p in line.partition("|"))
            wanted.append((title, author))
    found = [s for t, a, s in zip(books["title"], books["author"].fillna(""), books["sitelinks"])
             if any(norm(t) == norm(wt) and (not wa or norm(wa).split()[-1] in norm(a)) for wt, wa in wanted)]
    return float(np.median(found)), len(found)


def cache_path(model_name, chunks):
    """Mesmo nome de arquivo que EmbeddingSearcher._encode_chunks usa."""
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


def all_chunks(books, tokenizer, max_tokens):
    return [c for s in books["summary"] for c in chunk_text(s, tokenizer, max_tokens)]


def extend_cache(model_name, old_books, new_books):
    """Gera o cache da base nova juntando o cache da base antiga com os pedaços novos."""
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(str(model_name), device="cpu")
    max_tokens = min(CHUNK_TOKENS, model.max_seq_length)
    old_chunks = all_chunks(old_books, model.tokenizer, max_tokens)
    new_chunks = all_chunks(new_books, model.tokenizer, max_tokens)
    target = cache_path(str(model_name), old_chunks + new_chunks)
    if target.exists():
        print(f"  {Path(model_name).name}: cache já existe ({target.name})")
        return
    source = cache_path(str(model_name), old_chunks)
    if not source.exists():
        print(f"  {Path(model_name).name}: sem cache da base antiga; será calculado inteiro na próxima busca")
        return
    new_emb = model.encode(new_chunks, batch_size=32, normalize_embeddings=True, convert_to_numpy=True)
    np.save(target, np.concatenate([np.load(source), new_emb.astype(np.float32)]))
    print(f"  {Path(model_name).name}: +{len(new_chunks)} pedaços -> {target.name}")


def main():
    books = pd.read_parquet(PROCESSED / "books.parquet")
    splits = pd.read_parquet(PROCESSED / "splits.parquet")
    popularity = pd.read_parquet(PROCESSED / "popularity.parquet")
    titles_br = pd.read_parquet(PROCESSED / "titles_br.parquet")

    if "lang" not in books.columns:
        books["lang"] = "en"
    # volta à base sem os livros deste script
    keep = ~books["source"].isin(SOURCES)
    old_ids = set(books.loc[~keep, "book_id"])
    books = books[keep].reset_index(drop=True)
    assert (books["book_id"].to_numpy() == np.arange(len(books))).all()
    splits = splits[~splits["book_id"].isin(old_ids)]
    popularity = popularity[~popularity["book_id"].isin(old_ids)]
    titles_br = titles_br[~titles_br["book_id"].isin(old_ids)]

    rows, skipped = [], []
    for r in read_new_rows():
        if any(same_book(r["title"], r["author"], t, a) for t, a in zip(books["title"], books["author"].fillna(""))):
            skipped.append(r["title"])
        elif not any(same_book(r["title"], r["author"], x["title"], x["author"]) for x in rows):
            rows.append(r)
    if skipped:
        print("Já estavam na base (pulados):", ", ".join(skipped))

    start = len(books)
    new = pd.DataFrame({
        "book_id": np.arange(start, start + len(rows)),
        "title": [r["title"] for r in rows],
        "author": [r["author"] for r in rows],
        "year": [int(r["year"]) for r in rows],
        "genres": [list(r["genres"]) for r in rows],
        "genre_raw": [None] * len(rows),
        "series": [r.get("series") for r in rows],
        "summary": [r["summary"] for r in rows],
        "n_words": [len(r["summary"].split()) for r in rows],
        "n_tokens": [None] * len(rows),
        "url": [r["url"] for r in rows],
        "source": [r["source"] for r in rows],
        "lang": [r["lang"] for r in rows],
    })
    new["n_tokens"] = new["n_tokens"].astype("float").fillna(-1).astype("int64")
    for col in books.columns:
        new[col] = new[col].astype(books[col].dtype) if col not in ("genres",) else new[col]
    old_books = books
    books = pd.concat([books, new[books.columns]], ignore_index=True)

    sitelinks, n_ref = booktok_sitelinks(old_books.merge(popularity, on="book_id", how="left"))
    print(f"Popularidade dos resumos próprios: {sitelinks:g} Wikipédias (mediana de {n_ref} livros da lista do BookTok)")
    cap = CLASSIC_CAP
    has_url = new["url"] != ""
    new_sitelinks = np.full(len(new), sitelinks)
    if has_url.any():
        real = np.minimum(classic_sitelinks(new.loc[has_url, "url"].tolist()), cap)
        new_sitelinks[has_url.to_numpy()] = real
        print(f"Popularidade dos clássicos da Wikipédia: mediana {np.median(real):g}, limite {cap}")

    splits = pd.concat([splits, pd.DataFrame({
        "book_id": new["book_id"], "group": ["autor:" + a.lower() for a in new["author"]], "split": "extra"})],
        ignore_index=True)
    pop_cols = [c for c in popularity.columns if c not in ("book_id", "sitelinks")]
    extra_pop = pd.DataFrame({"book_id": new["book_id"], "sitelinks": new_sitelinks})
    for c in pop_cols:
        extra_pop[c] = None
    popularity = pd.concat([popularity, extra_pop[popularity.columns]], ignore_index=True)
    br = [(b, r["title_br"]) for b, r in zip(new["book_id"], rows) if r.get("title_br")]
    titles_br = pd.concat([titles_br, pd.DataFrame(br, columns=["book_id", "title_br"]).assign(source="lista")],
                          ignore_index=True)

    print("Atualizando os caches de embeddings...")
    for model_name in (FINETUNED, DEFAULT_MODEL):
        if Path(str(model_name)).is_dir() or model_name == DEFAULT_MODEL:
            extend_cache(model_name, old_books, new)

    books.to_parquet(PROCESSED / "books.parquet", index=False)
    splits.to_parquet(PROCESSED / "splits.parquet", index=False)
    popularity.to_parquet(PROCESSED / "popularity.parquet", index=False)
    titles_br.to_parquet(PROCESSED / "titles_br.parquet", index=False)
    print(f"{len(new)} livros acrescentados ({len(br)} com título brasileiro). Base: {len(books)} livros.")


if __name__ == "__main__":
    main()
