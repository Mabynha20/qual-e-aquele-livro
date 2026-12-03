"""
Títulos brasileiros dos livros (como foram publicados no Brasil, não traduzidos à máquina).

Três fontes, nesta ordem de prioridade:
  1. lists/titulos_br.csv: lista curada à mão (título original; autor; título no Brasil).
     Um "-" no título brasileiro quer dizer "não mostrar título em português" e serve
     para corrigir um título automático errado.
  2. Wikidata: o rótulo em português do Brasil (pt-br) do livro, só quando ele é
     diferente do título original (muitos rótulos são só cópias do inglês). O rótulo
     "pt" genérico NÃO é usado, porque mistura títulos de Portugal (ex.: Gone Girl é
     "Em Parte Incerta" em Portugal e "Garota Exemplar" no Brasil).
  3. Nome da página do livro na Wikipédia em português.

Livros sem título brasileiro conhecido aparecem com o título original.

Uso (na raiz do projeto, com a .venv ativa):
    python src/titles_br.py      # gera data/processed/titles_br.parquet
"""

import re
import time
import unicodedata
import urllib.parse
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
BOOKS = ROOT / "data" / "processed" / "books.parquet"
CURATED = ROOT / "lists" / "titulos_br.csv"
CACHE = ROOT / "data" / "raw" / "wikidata_ptbr.parquet"
OUT = ROOT / "data" / "processed" / "titles_br.parquet"

USER_AGENT = "qual-e-aquele-livro/0.1 (https://github.com/Mabynha20/qual-e-aquele-livro)"
SPARQL = "https://query.wikidata.org/sparql"
BATCH = 200


def normalize(text):
    """Minúsculas, sem acentos, sem pontuação, sem artigo inicial e sem '(novel)' etc."""
    text = re.sub(r"\s*\(.*?\)\s*", " ", str(text))
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode().lower()
    text = re.sub(r"[^a-z0-9 ]+", " ", text.replace("&", " and "))
    return re.sub(r"^(the|a|an) ", "", " ".join(text.split()))


def looks_portuguese(text):
    """Descarta rótulos em outro alfabeto ou idioma (ex.: 'Män som hatar kvinnor')."""
    return not re.search(r"[äöåøæßñ]|[^\x00-ɏ]", text.lower())


def surname(author):
    parts = normalize(author).split()
    return parts[-1] if parts else ""


def article_url(url):
    """Normaliza a URL da Wikipédia como o Wikidata guarda (espaços viram _, acentos codificados)."""
    title = urllib.parse.unquote(url.rsplit("/wiki/", 1)[1])
    return "https://en.wikipedia.org/wiki/" + urllib.parse.quote(title.replace(" ", "_"), safe="_()',!-.:&*+$;=@")


def fetch_wikidata(urls):
    """Rótulo pt-br de cada artigo da Wikipédia em inglês (com cache em data/raw/)."""
    if CACHE.exists():
        return pd.read_parquet(CACHE)
    session = requests.Session()
    session.headers["User-Agent"] = USER_AGENT
    rows = []
    for start in range(0, len(urls), BATCH):
        values = " ".join(f"<{u}>" for u in urls[start:start + BATCH])
        query = f"""SELECT ?art ?label ?ptwiki WHERE {{
          VALUES ?art {{ {values} }}
          ?art schema:about ?item .
          OPTIONAL {{ ?item rdfs:label ?label FILTER(lang(?label) = "pt-br") }}
          OPTIONAL {{ ?pt schema:about ?item ; schema:isPartOf <https://pt.wikipedia.org/> ; schema:name ?ptwiki }}
        }}"""
        for attempt in range(4):
            r = session.post(SPARQL, data={"query": query, "format": "json"})
            if r.ok:
                break
            time.sleep(5 * (attempt + 1))
        r.raise_for_status()
        rows += [(b["art"]["value"], b.get("label", {}).get("value"), b.get("ptwiki", {}).get("value"))
                 for b in r.json()["results"]["bindings"]]
        print(f"  Wikidata: {min(start + BATCH, len(urls))}/{len(urls)} artigos", end="\r")
        time.sleep(1)
    print()
    found = pd.DataFrame(rows, columns=["wd_url", "label", "ptwiki"]).drop_duplicates("wd_url")
    found.to_parquet(CACHE, index=False)
    return found


def load_curated():
    curated = pd.read_csv(CURATED, sep=";", comment="#", dtype=str, skipinitialspace=True).fillna("")
    curated.columns = [c.strip() for c in curated.columns]
    return curated.apply(lambda col: col.str.strip())


def main():
    books = pd.read_parquet(BOOKS)
    books["wd_url"] = books["url"].map(article_url)

    # 1) automático: Wikidata pt-br, só se diferente do título original
    auto = books[["book_id", "title", "wd_url"]].merge(fetch_wikidata(books["wd_url"].tolist()), on="wd_url")
    titles = {}
    for column, source in (("ptwiki", "wikipedia-pt"), ("label", "wikidata")):  # o pt-br sobrescreve
        found = auto.dropna(subset=[column])
        names = found[column].str.replace(r"\s*\([^)]*\)$", "", regex=True)  # tira "(livro)", "(romance)"...
        keep = (names.map(normalize) != found["title"].map(normalize)) & names.map(looks_portuguese)
        titles.update({b: (n, source) for b, n in zip(found["book_id"][keep], names[keep])})
    # Regras de segurança: (a) o mesmo título em vários livros costuma ser a página da série
    # (todos os volumes de Throne of Glass apontavam para "Trono de Vidro"); (b) livros sem autor
    # na base são quase todos light novels/animes, cujo "título" em PT é só a romanização japonesa.
    counts = pd.Series([t for t, _ in titles.values()]).value_counts()
    no_author = set(books.loc[books["author"].isna() | (books["author"] == ""), "book_id"])
    titles = {b: v for b, v in titles.items() if counts[v[0]] == 1 and b not in no_author}
    n_auto = len(titles)

    # 2) lista curada: tem prioridade; casa por título normalizado + sobrenome do autor
    key = books["title"].map(normalize) + "|" + books["author"].fillna("").map(surname)
    by_key = dict(zip(key, books["book_id"]))
    missing = []
    for row in load_curated().itertuples():
        book_id = by_key.get(normalize(row.titulo_original) + "|" + surname(row.autor))
        if book_id is None:
            missing.append(f"{row.titulo_original} ({row.autor})")
        elif row.titulo_br == "-":
            titles.pop(book_id, None)
        else:
            titles[book_id] = (row.titulo_br, "lista")

    out = pd.DataFrame([(b, t, s) for b, (t, s) in titles.items()], columns=["book_id", "title_br", "source"])
    out.to_parquet(OUT, index=False)
    print(f"Automáticos (Wikipédia em português + Wikidata pt-br, depois dos filtros): {n_auto} livros")
    print(f"Total com título brasileiro: {len(out)} de {len(books)} livros "
          f"({(out.source == 'lista').sum()} da lista, {(out.source == 'wikidata').sum()} do Wikidata)")
    if missing:
        print(f"Da lista, não encontrados na base ({len(missing)}): " + "; ".join(missing))
    print(f"Salvo em {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
